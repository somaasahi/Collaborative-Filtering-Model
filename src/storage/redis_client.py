"""
Redis推薦結果ストレージモジュール

推薦結果をRedisに保存・取得するための機能を提供する。
バッチパイプラインで生成された全ユーザーの推薦結果をキャッシュし、
APIからの高速な取得を可能にする。

=== データ構造 ===
- 推薦キー: recsys:recs:{user_id}
  値: JSON配列 [[item_id, score], ...]
  TTL: 設定可能（デフォルト24時間）

- メタデータキー: recsys:metadata
  値: JSON {trained_at, user_count, mrr_at_20, ...}

=== 使用例 ===
# 推薦の保存
with RedisRecommendationStore(settings) as redis_store:
    redis_store.store_recommendations(recommendations, metadata)

# 推薦の取得
recommendations = redis_store.get_recommendations(user_id, n=20)

=== パフォーマンス ===
- パイプライン処理により一括保存を高速化
- バッチ取得でAPIレスポンスを最適化
- キーのTTLにより古いデータを自動削除
"""
import json
import logging
from datetime import datetime
from typing import Any

import redis
from redis import Redis

from config.settings import RedisSettings

logger = logging.getLogger(__name__)


class RedisRecommendationStore:
    """
    Redis推薦結果ストレージクラス

    推薦結果をJSON形式でRedisに保存し、TTL付きで管理する。
    モデルのメタデータ（学習日時、MRR等）も合わせて保存する。

    Attributes:
        settings: Redis接続設定
        KEY_PREFIX: 推薦キーのプレフィックス
        METADATA_KEY: メタデータキー
        STATS_KEY: 統計情報キー

    使用例:
        store = RedisRecommendationStore(settings)
        store.store_recommendations(recs, metadata)
        items = store.get_recommendations(user_id)
    """

    # ========================================
    # キー名の定義
    # ========================================
    # 推薦データのキープレフィックス（recsys:recs:{user_id}）
    KEY_PREFIX = "recsys:recs:"
    # モデルメタデータのキー
    METADATA_KEY = "recsys:metadata"
    # 統計情報のキー
    STATS_KEY = "recsys:stats"

    def __init__(self, settings: RedisSettings | None = None) -> None:
        """
        RedisRecommendationStoreを初期化

        Args:
            settings: Redis接続設定。Noneの場合はデフォルト設定を使用
        """
        if settings is None:
            settings = RedisSettings()
        self.settings = settings
        # 遅延初期化のため、ここではNone
        self._client: Redis | None = None

    @property
    def client(self) -> Redis:
        """
        Redisクライアントを取得（遅延初期化）

        初回アクセス時にRedisに接続し、以降はキャッシュされた
        クライアントを返す。

        Returns:
            Redisクライアントインスタンス
        """
        if self._client is None:
            # 新規接続を作成
            self._client = redis.Redis(
                host=self.settings.host,
                port=self.settings.port,
                db=self.settings.db,
                password=self.settings.password or None,
                # 文字列としてレスポンスを取得（バイト列ではなく）
                decode_responses=True,
            )
        return self._client

    def store_recommendations(
        self,
        recommendations: dict[Any, list[tuple[Any, float]]],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """
        全ユーザーの推薦結果を保存

        パイプライン処理により一括保存を効率的に行う。
        各ユーザーの推薦は[[item_id, score], ...]形式のJSONとして保存。

        処理フロー:
            1. パイプラインを開始
            2. 各ユーザーの推薦をJSON化してSETEX（TTL付き保存）
            3. メタデータを保存
            4. パイプラインを実行

        Args:
            recommendations: {user_id: [(item_id, score), ...], ...}
            metadata: モデルのメタデータ（学習日時、MRR等）

        Returns:
            保存したユーザー数
        """
        # パイプラインで一括処理（ネットワーク往復を削減）
        pipe = self.client.pipeline()

        # ========================================
        # 各ユーザーの推薦を保存
        # ========================================
        for user_id, items in recommendations.items():
            # キー: recsys:recs:{user_id}
            key = f"{self.KEY_PREFIX}{user_id}"
            # 値: [[item_id, score], [item_id, score], ...]
            # タプルをリストに変換してJSON化
            value = json.dumps([[item_id, score] for item_id, score in items])
            # TTL付きで保存（期限切れで自動削除）
            pipe.setex(key, self.settings.ttl, value)

        # ========================================
        # メタデータを保存
        # ========================================
        if metadata:
            # 保存日時を追加
            metadata["stored_at"] = datetime.now().isoformat()
            # 保存ユーザー数を追加
            metadata["user_count"] = len(recommendations)
            # メタデータはTTLなし（永続化）
            pipe.set(self.METADATA_KEY, json.dumps(metadata))

        # パイプラインを実行（一括送信）
        pipe.execute()

        logger.info(f"Stored recommendations for {len(recommendations)} users")
        return len(recommendations)

    def get_recommendations(
        self,
        user_id: Any,
        n: int | None = None,
    ) -> list[tuple[Any, float]]:
        """
        ユーザーの推薦を取得

        RedisからJSONを取得し、(item_id, score)のタプルリストに変換。

        Args:
            user_id: 取得対象のユーザーID
            n: 最大取得件数（Noneなら全件）

        Returns:
            [(item_id, score), ...]
            ユーザーが存在しない場合は空リスト
        """
        # キーを構築して取得
        key = f"{self.KEY_PREFIX}{user_id}"
        value = self.client.get(key)

        # キーが存在しない場合
        if value is None:
            return []

        # JSONをパースしてリストに変換
        items = json.loads(value)

        # 件数制限がある場合はスライス
        if n is not None:
            items = items[:n]

        # [item_id, score]をタプルに変換
        return [(item_id, score) for item_id, score in items]

    def get_recommendations_batch(
        self,
        user_ids: list[Any],
        n: int | None = None,
    ) -> dict[Any, list[tuple[Any, float]]]:
        """
        複数ユーザーの推薦を一括取得

        パイプライン処理により複数キーを効率的に取得。
        APIのバッチリクエストで使用。

        処理フロー:
            1. パイプラインで複数GETをキューイング
            2. 一括実行
            3. 結果をパースしてdict化

        Args:
            user_ids: 取得対象のユーザーIDリスト
            n: 各ユーザーの最大取得件数

        Returns:
            {user_id: [(item_id, score), ...], ...}
            存在しないユーザーは結果に含まれない
        """
        # パイプラインで一括取得
        pipe = self.client.pipeline()
        for user_id in user_ids:
            pipe.get(f"{self.KEY_PREFIX}{user_id}")

        # 一括実行（ネットワーク往復1回）
        results = pipe.execute()

        # 結果をパース
        recommendations = {}
        for user_id, value in zip(user_ids, results):
            if value is not None:
                # JSONをパース
                items = json.loads(value)
                # 件数制限
                if n is not None:
                    items = items[:n]
                # タプルのリストに変換
                recommendations[user_id] = [
                    (item_id, score) for item_id, score in items
                ]

        return recommendations

    def get_metadata(self) -> dict[str, Any]:
        """
        モデルメタデータを取得

        保存されているモデルの学習日時、評価結果、
        ハイパーパラメータ等を取得。

        Returns:
            メタデータ辞書。存在しない場合は空の辞書

        メタデータの内容:
            - trained_at: 学習日時
            - stored_at: 保存日時
            - user_count: 保存ユーザー数
            - mrr_at_20: MRR@20スコア
            - factors: 潜在因子数
            - regularization: 正則化パラメータ
            - iterations: 反復回数
        """
        value = self.client.get(self.METADATA_KEY)
        return json.loads(value) if value else {}

    def delete_user(self, user_id: Any) -> bool:
        """
        ユーザーの推薦を削除

        退会ユーザーの推薦を手動で削除する場合などに使用。
        通常はTTLで自動削除されるため、明示的な削除は稀。

        Args:
            user_id: 削除対象のユーザーID

        Returns:
            削除した場合True、存在しなかった場合False
        """
        key = f"{self.KEY_PREFIX}{user_id}"
        return bool(self.client.delete(key))

    def clear_all(self) -> int:
        """
        全ての推薦を削除

        テストやリセット時に使用。
        SCAN + DELETEでメモリ効率良く削除。

        Returns:
            削除したキーの数

        注意:
            本番環境での使用には注意が必要
        """
        # パターンマッチングで全推薦キーを取得
        pattern = f"{self.KEY_PREFIX}*"
        # SCANでメモリ効率良く列挙
        keys = list(self.client.scan_iter(pattern))

        if keys:
            # 一括削除
            return self.client.delete(*keys)
        return 0

    def health_check(self) -> bool:
        """
        Redis接続のヘルスチェック

        PINGコマンドでRedisへの接続を確認。
        API起動時やヘルスチェックエンドポイントで使用。

        Returns:
            接続可能な場合True、不可の場合False
        """
        try:
            return self.client.ping()
        except redis.RedisError as e:
            logger.error(f"Redis health check failed: {e}")
            return False

    def get_stats(self) -> dict[str, Any]:
        """
        Redis統計情報を取得

        保存されている推薦の統計情報を取得。
        モニタリングやデバッグに使用。

        Returns:
            統計情報辞書:
                - stored_users: 保存ユーザー数
                - model_trained_at: モデル学習日時
                - mrr_at_20: MRR@20スコア
                - redis_connected: Redis接続状態
        """
        # 推薦キーの数をカウント
        pattern = f"{self.KEY_PREFIX}*"
        keys = list(self.client.scan_iter(pattern))

        # メタデータを取得
        metadata = self.get_metadata()

        return {
            "stored_users": len(keys),
            "model_trained_at": metadata.get("trained_at"),
            "mrr_at_20": metadata.get("mrr_at_20"),
            "redis_connected": self.health_check(),
        }

    def close(self) -> None:
        """
        Redis接続を閉じる

        リソースを解放。with文を使用すれば自動的に呼ばれる。
        """
        if self._client:
            self._client.close()
            self._client = None
            logger.info("Redis connection closed")

    def __enter__(self) -> "RedisRecommendationStore":
        """コンテキストマネージャ: 開始時"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """コンテキストマネージャ: 終了時に接続を閉じる"""
        self.close()
