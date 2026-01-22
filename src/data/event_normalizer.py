"""
イベントデータ正規化モジュール

MySQLから抽出した生のイベントデータを統一されたスキーマに変換する。
各テーブルからのデータは異なる形式で取得されるため、
このモジュールで正規化してから以降の処理に渡す。

=== 入力データ形式（テーブルごとに異なる） ===
- likes: user_id, post_id, reg_dt
- comments: user_id, post_id, reg_dt, tip_amount
- orders: user_id, post_id, reg_dt, amount, type

=== 出力データ形式（統一スキーマ） ===
columns: [user_id, post_id, amount, timestamp, event_type]
types:
    - user_id: int
    - post_id: int
    - amount: float
    - timestamp: datetime
    - event_type: str

データフロー:
    MySQL各テーブル -> EventNormalizer -> events.parquet
"""
import logging
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)


class EventNormalizer:
    """
    イベントデータ正規化クラス

    様々な形式のイベントデータを統一されたスキーマに変換。
    型変換、欠損値処理、不正データの除去を行う。

    Attributes:
        REQUIRED_COLUMNS: 必須カラム
        OUTPUT_COLUMNS: 出力カラム

    使用例:
        normalizer = EventNormalizer()
        normalized_df = normalizer.normalize(raw_df, "like")
    """

    # 入力データに必須のカラム
    REQUIRED_COLUMNS = ["user_id", "post_id", "timestamp"]

    # 出力データのカラム（統一スキーマ）
    OUTPUT_COLUMNS = ["user_id", "post_id", "amount", "timestamp", "event_type"]

    def normalize(self, df: pd.DataFrame, event_type: str) -> pd.DataFrame:
        """
        イベントDataFrameを正規化

        処理フロー:
            1. 必須カラムの検証
            2. 型変換（user_id, post_id → int, amount → float, timestamp → datetime）
            3. 欠損値・不正値のある行を除去
            4. event_typeカラムを追加

        Args:
            df: 正規化前のイベントDataFrame
            event_type: イベントタイプ（"like", "comment", "purchase_post"等）

        Returns:
            正規化済みDataFrame（OUTPUT_COLUMNSの形式）

        Raises:
            ValueError: 必須カラムが不足している場合
        """
        # 空のDataFrameの場合は即座に空の結果を返す
        if df.empty:
            return pd.DataFrame(columns=self.OUTPUT_COLUMNS)

        # ========================================
        # Step 1: 必須カラムの検証
        # ========================================
        missing_cols = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # ========================================
        # Step 2: 型変換
        # ========================================
        normalized = pd.DataFrame()

        # user_id: 数値に変換（変換不可は NaN）
        # Int64は nullable integer型（NaNを許容）
        normalized["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").astype("Int64")

        # post_id: 同様に数値に変換
        normalized["post_id"] = pd.to_numeric(df["post_id"], errors="coerce").astype("Int64")

        # amount: 金額（存在しない場合は0、変換不可もNaN→0）
        # 金額がないイベント（いいね等）ではamountカラム自体がないため
        # df.get()でデフォルト値0を使用
        normalized["amount"] = (
            pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0).astype(float)
        )

        # timestamp: datetime型に変換
        normalized["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # event_type: イベントタイプを追加
        normalized["event_type"] = event_type

        # ========================================
        # Step 3: 不正データの除去
        # ========================================
        # user_id, post_id, timestampがNaNの行を除去
        original_count = len(normalized)
        normalized = normalized.dropna(subset=["user_id", "post_id", "timestamp"])
        dropped_count = original_count - len(normalized)

        if dropped_count > 0:
            logger.warning(f"Dropped {dropped_count} rows with invalid data for {event_type}")

        # ========================================
        # Step 4: 最終的な型変換
        # ========================================
        # NaNが除去されたのでint型に変換可能
        normalized["user_id"] = normalized["user_id"].astype(int)
        normalized["post_id"] = normalized["post_id"].astype(int)

        logger.debug(f"Normalized {len(normalized)} {event_type} events")

        # カラム順序を統一して返す
        return normalized[self.OUTPUT_COLUMNS]

    def combine_events(self, events_list: list[pd.DataFrame]) -> pd.DataFrame:
        """
        複数のイベントDataFrameを結合

        各イベントタイプごとに正規化されたDataFrameを
        1つのDataFrameにまとめる。時系列順にソート。

        Args:
            events_list: 正規化済みイベントDataFrameのリスト

        Returns:
            結合されたDataFrame（timestamp昇順）

        使用例:
            combined = normalizer.combine_events([
                normalizer.normalize(likes_df, "like"),
                normalizer.normalize(comments_df, "comment"),
            ])
        """
        if not events_list:
            return pd.DataFrame(columns=self.OUTPUT_COLUMNS)

        # 全DataFrameを結合
        combined = pd.concat(events_list, ignore_index=True)

        # timestamp昇順でソート
        combined = combined.sort_values("timestamp").reset_index(drop=True)

        logger.info(f"Combined {len(combined)} events from {len(events_list)} sources")

        return combined

    def filter_by_date_range(
        self,
        df: pd.DataFrame,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> pd.DataFrame:
        """
        日付範囲でイベントをフィルタリング

        指定された期間のイベントのみを抽出。
        学習データの期間制限やテストデータの抽出に使用。

        Args:
            df: イベントDataFrame
            start_date: 開始日時（これ以降のイベントを抽出）
            end_date: 終了日時（これ以前のイベントを抽出）

        Returns:
            フィルタリングされたDataFrame

        使用例:
            # 直近30日のイベント
            recent = normalizer.filter_by_date_range(
                df,
                start_date=datetime.now() - timedelta(days=30)
            )
        """
        if df.empty:
            return df

        # 全行をTrueで初期化
        mask = pd.Series(True, index=df.index)

        # start_dateが指定されている場合
        if start_date:
            mask &= df["timestamp"] >= start_date

        # end_dateが指定されている場合
        if end_date:
            mask &= df["timestamp"] <= end_date

        # フィルタリング
        filtered = df[mask].copy()
        logger.debug(f"Filtered events: {len(df)} -> {len(filtered)}")

        return filtered
