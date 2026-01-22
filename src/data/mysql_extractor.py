"""
MySQL増分データ抽出モジュール

連携サービスのMySQLデータベースから
イベントデータを増分抽出する。

各イベントタイプ（いいね、コメント、購入等）に対応するテーブルから
watermark以降の新しいレコードのみを取得し、統一されたフォーマットに変換する。

対応テーブル:
    - post_browsing_histories: 投稿閲覧履歴
    - likes: いいね
    - comments: コメント
    - orders: 購入・投げ銭（orders_type=1: 投稿投げ銭, orders_type=10: 単品購入, orders_type=11: バックナンバー, orders_type=13: コメントブースト）

データフロー:
    MySQL -> MySQLExtractor -> EventNormalizer -> events.parquet
"""
import logging
from collections.abc import Iterator
from datetime import datetime

import pandas as pd
import pymysql
from pymysql.cursors import DictCursor

from config.settings import MySQLSettings
from src.data.watermark import WatermarkManager

logger = logging.getLogger(__name__)


# ==============================================================================
# テーブルマッピング定義
# ==============================================================================
# 各イベントタイプに対応するテーブル名、カラム名、フィルタ条件を定義
# これにより、異なるテーブル構造を統一されたフォーマットで扱える
TABLE_MAPPINGS: dict[str, dict] = {
    # 投稿閲覧: post_browsing_historiesテーブルから取得
    "post_browsing": {
        "table": "post_browsing_histories",
        "columns": {
            "user_id": "user_id",      # ユーザーID
            "post_id": "post_id",      # 投稿ID
            "timestamp": "created_at", # 閲覧日時
        },
        "amount_column": None,          # 金額なし
    },
    # いいね: likesテーブルから取得
    "like": {
        "table": "likes",
        "columns": {
            "user_id": "user_id",
            "post_id": "post_id",
            "timestamp": "reg_dt",
        },
        "amount_column": None,
    },
    # コメント: commentsテーブルから取得（チップなしのコメント）
    "comment": {
        "table": "comments",
        "columns": {
            "user_id": "user_id",
            "post_id": "post_id",
            "timestamp": "reg_dt",
        },
        "amount_column": None,
    },
    # コメントブースト: orders + orders_comments + comments をJOIN
    "comment_boost": {
        "custom_query": """
            SELECT
                o.user_id AS user_id,
                c.post_id AS post_id,
                o.reg_dt AS timestamp,
                o.amount AS amount
            FROM orders o
            INNER JOIN orders_comments oc ON o.orders_id = oc.orders_id
            INNER JOIN comments c ON oc.comments_id = c.comments_id
            WHERE o.orders_type = 13 AND o.result = 1
            {watermark_condition}
            ORDER BY o.reg_dt ASC
        """,
        "timestamp_column": "o.reg_dt",
    },
    # 投稿投げ銭: orders + orders_post をJOIN
    "chip_post": {
        "custom_query": """
            SELECT
                o.user_id AS user_id,
                op.post_id AS post_id,
                o.reg_dt AS timestamp,
                o.amount AS amount
            FROM orders o
            INNER JOIN orders_post op ON o.orders_id = op.orders_id
            WHERE o.orders_type = 1 AND o.result = 1
            {watermark_condition}
            ORDER BY o.reg_dt ASC
        """,
        "timestamp_column": "o.reg_dt",
    },
    # 単品購入: orders + orders_purchase_post をJOIN（purchase_postはpost_idを持つ）
    "purchase_post": {
        "custom_query": """
            SELECT
                o.user_id AS user_id,
                opp.purchase_id AS post_id,
                o.reg_dt AS timestamp,
                o.amount AS amount
            FROM orders o
            INNER JOIN orders_purchase_post opp ON o.orders_id = opp.orders_id
            WHERE o.orders_type = 10 AND o.result = 1
            {watermark_condition}
            ORDER BY o.reg_dt ASC
        """,
        "timestamp_column": "o.reg_dt",
    },
    # バックナンバー購入: orders -> orders_backnumber -> backnumber_post
    # 1注文に複数post_idが紐づくため、金額を投稿数で割る
    "back_number": {
        "custom_query": """
            SELECT
                o.user_id AS user_id,
                bp.post_id AS post_id,
                o.reg_dt AS timestamp,
                o.amount / post_count.cnt AS amount
            FROM orders o
            INNER JOIN orders_backnumber ob ON o.orders_id = ob.orders_id
            INNER JOIN backnumber_post bp ON ob.backnumber_id = bp.backnumber_id
            INNER JOIN (
                SELECT ob2.orders_id, COUNT(bp2.post_id) AS cnt
                FROM orders_backnumber ob2
                INNER JOIN backnumber_post bp2 ON ob2.backnumber_id = bp2.backnumber_id
                GROUP BY ob2.orders_id
            ) post_count ON o.orders_id = post_count.orders_id
            WHERE o.orders_type = 11 AND o.result = 1 AND bp.is_del = 0
            {watermark_condition}
            ORDER BY o.reg_dt ASC
        """,
        "timestamp_column": "o.reg_dt",
    },
}


class MySQLExtractor:
    """
    MySQLからイベントデータを増分抽出するクラス

    watermarkを使用して前回抽出以降の新しいデータのみを取得。
    メモリ効率のためにバッチ単位でデータを取得する。

    Attributes:
        settings: MySQL接続設定
        watermark: Watermark管理インスタンス
        BATCH_SIZE: 一度に取得するレコード数

    使用例:
        with MySQLExtractor(mysql_settings, watermark_manager) as extractor:
            for batch_df in extractor.extract_events("like"):
                process(batch_df)
    """

    # 一度に取得するレコード数（メモリ効率のため分割取得）
    BATCH_SIZE = 10000

    def __init__(
        self,
        settings: MySQLSettings,
        watermark_manager: WatermarkManager,
    ) -> None:
        """
        MySQLExtractorを初期化

        Args:
            settings: MySQL接続設定（ホスト、ポート、ユーザー等）
            watermark_manager: 増分抽出用のwatermark管理インスタンス
        """
        self.settings = settings
        self.watermark = watermark_manager
        self._connection: pymysql.Connection | None = None

    def connect(self) -> pymysql.Connection:
        """
        MySQLに接続

        接続が既に確立されている場合は既存の接続を返す。
        接続が切れている場合は再接続を行う。

        Returns:
            アクティブなMySQL接続オブジェクト
        """
        # 接続がない、または切れている場合は新規接続
        if self._connection is None or not self._connection.open:
            self._connection = pymysql.connect(
                host=self.settings.host,
                port=self.settings.port,
                user=self.settings.user,
                password=self.settings.password,
                database=self.settings.database,
                cursorclass=DictCursor,  # 結果を辞書形式で取得
                charset="utf8mb4",
            )
            logger.info(f"Connected to MySQL: {self.settings.host}:{self.settings.port}")
        return self._connection

    def extract_events(self, event_type: str) -> Iterator[pd.DataFrame]:
        """
        指定イベントタイプのデータを増分抽出

        watermark以降の新しいレコードのみを取得し、
        バッチ単位でDataFrameとして返す（ジェネレータ）。

        Args:
            event_type: 抽出するイベントタイプ
                       （"like", "comment", "purchase_post"等）

        Yields:
            抽出したデータのDataFrame（バッチ単位）
            columns: [user_id, post_id, timestamp, amount]

        Raises:
            ValueError: 未知のイベントタイプが指定された場合
        """
        # イベントタイプの妥当性チェック
        if event_type not in TABLE_MAPPINGS:
            raise ValueError(f"Unknown event type: {event_type}")

        mapping = TABLE_MAPPINGS[event_type]
        # 前回の抽出日時を取得
        last_watermark = self.watermark.get(event_type)

        # SQLクエリを構築
        query = self._build_query(event_type, mapping, last_watermark)
        logger.info(f"Extracting {event_type} since {last_watermark}")

        # データベースからバッチ単位で取得
        conn = self.connect()
        with conn.cursor() as cursor:
            cursor.execute(query)

            while True:
                # BATCH_SIZE件ずつ取得
                rows = cursor.fetchmany(self.BATCH_SIZE)
                if not rows:
                    break  # データがなくなったら終了

                df = pd.DataFrame(rows)
                if not df.empty:
                    # 最大タイムスタンプでwatermarkを更新
                    max_ts = pd.to_datetime(df["timestamp"]).max()
                    if pd.notna(max_ts):
                        self.watermark.update(event_type, max_ts.to_pydatetime())

                    yield df

    def _build_query(
        self,
        event_type: str,
        mapping: dict,
        watermark: datetime | None,
    ) -> str:
        """
        SQLクエリを構築

        テーブルマッピング情報を元に、統一されたフォーマットで
        データを取得するSELECT文を生成する。
        custom_queryが定義されている場合はそれを使用する。

        Args:
            event_type: イベントタイプ
            mapping: テーブルマッピング情報
            watermark: 前回の抽出日時（Noneなら全件取得）

        Returns:
            構築されたSQLクエリ文字列
        """
        # カスタムクエリが定義されている場合（JOINが必要なケース）
        if "custom_query" in mapping:
            timestamp_col = mapping.get("timestamp_column", "reg_dt")
            if watermark:
                watermark_condition = f"AND {timestamp_col} > '{watermark.strftime('%Y-%m-%d %H:%M:%S')}'"
            else:
                watermark_condition = ""
            return mapping["custom_query"].format(watermark_condition=watermark_condition)

        # 通常のシンプルなテーブルマッピング
        table = mapping["table"]
        columns = mapping["columns"]
        amount_col = mapping.get("amount_column")
        extra_filter = mapping.get("filter")

        # SELECT句を構築（カラム名を統一）
        select_parts = [
            f"{columns['user_id']} AS user_id",
            f"{columns['post_id']} AS post_id",
            f"{columns['timestamp']} AS timestamp",
        ]

        # 金額カラムがある場合は追加、なければ0
        if amount_col:
            select_parts.append(f"{amount_col} AS amount")
        else:
            select_parts.append("0 AS amount")

        select_clause = ", ".join(select_parts)

        # WHERE句を構築
        where_parts = []
        # watermarkが設定されている場合は増分抽出
        if watermark:
            where_parts.append(f"{columns['timestamp']} > '{watermark.strftime('%Y-%m-%d %H:%M:%S')}'")
        # 追加フィルタ（orders_type=10等）がある場合は追加
        if extra_filter:
            where_parts.append(f"({extra_filter})")

        where_clause = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""

        # 最終的なクエリを組み立て
        query = f"""
            SELECT {select_clause}
            FROM {table}
            {where_clause}
            ORDER BY {columns['timestamp']} ASC
        """

        return query

    def extract_all_events(self) -> pd.DataFrame:
        """
        全イベントタイプを抽出して結合

        定義されている全てのイベントタイプを順次抽出し、
        1つのDataFrameにまとめて返す。

        Returns:
            全イベントを含むDataFrame
            columns: [user_id, post_id, timestamp, amount, event_type]
        """
        all_events = []

        # 全イベントタイプを順次処理
        for event_type in TABLE_MAPPINGS:
            logger.info(f"Extracting {event_type}...")
            for batch_df in self.extract_events(event_type):
                # イベントタイプをカラムとして追加
                batch_df["event_type"] = event_type
                all_events.append(batch_df)

        # 全てのバッチを結合
        if all_events:
            return pd.concat(all_events, ignore_index=True)
        # データがない場合は空のDataFrame
        return pd.DataFrame(columns=["user_id", "post_id", "timestamp", "amount", "event_type"])

    def close(self) -> None:
        """
        MySQL接続を閉じる

        リソースを解放するために使用後は必ず呼び出すこと。
        with文を使用すれば自動的に呼ばれる。
        """
        if self._connection:
            self._connection.close()
            self._connection = None
            logger.info("MySQL connection closed")

    def __enter__(self) -> "MySQLExtractor":
        """コンテキストマネージャ: 開始時"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """コンテキストマネージャ: 終了時に接続を閉じる"""
        self.close()
