"""
FastAPI依存性注入モジュール

FastAPIのDependsで使用する依存性関数を定義。
設定やRedis接続のシングルトン管理を行う。

=== 依存性一覧 ===
- get_settings: アプリケーション設定（キャッシュ付き）
- get_redis_store: Redisストアインスタンス（シングルトン）

=== 使用例 ===
@router.get("/recommendations")
async def get_recommendations(
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
):
    return redis_store.get_recommendations(user_id)
"""
from functools import lru_cache

from config.settings import Settings, RedisSettings
from src.storage.redis_client import RedisRecommendationStore


@lru_cache
def get_settings() -> Settings:
    """
    アプリケーション設定を取得（キャッシュ付き）

    lru_cacheにより設定は一度だけ読み込まれ、
    以降は同じインスタンスが返される。

    Returns:
        アプリケーション設定インスタンス

    使用例:
        settings = get_settings()
        print(settings.redis.host)
    """
    return Settings()


# ========================================
# グローバルRedisストアインスタンス
# ========================================
# シングルトンパターンでRedis接続を管理
# 複数リクエスト間で同じ接続を共有
_redis_store: RedisRecommendationStore | None = None


def get_redis_store() -> RedisRecommendationStore:
    """
    Redisストアインスタンスを取得（シングルトン）

    初回呼び出し時にRedis接続を作成し、
    以降は同じインスタンスを返す。

    Returns:
        Redis推薦ストアインスタンス

    使用例:
        # エンドポイントでの依存性注入
        @router.get("/users/{user_id}/recommendations")
        async def get_recommendations(
            user_id: str,
            redis_store: RedisRecommendationStore = Depends(get_redis_store),
        ):
            return redis_store.get_recommendations(user_id)
    """
    global _redis_store

    if _redis_store is None:
        # 初回: 設定を読み込んでRedis接続を作成
        settings = get_settings()
        _redis_store = RedisRecommendationStore(settings.redis)

    return _redis_store


def reset_redis_store() -> None:
    """
    Redisストアをリセット

    アプリケーション終了時やテスト時に使用。
    Redis接続をクローズし、インスタンスをクリア。

    使用例:
        # アプリケーション終了時
        reset_redis_store()

        # テストのクリーンアップ
        def teardown():
            reset_redis_store()
    """
    global _redis_store

    if _redis_store is not None:
        # 接続をクローズ
        _redis_store.close()
        # インスタンスをクリア
        _redis_store = None
