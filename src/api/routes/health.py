"""
ヘルスチェックエンドポイントモジュール

サービスの健全性を確認するためのエンドポイントを提供。
Kubernetes等のオーケストレーターからのヘルスチェックに対応。

=== エンドポイント一覧 ===
- GET /health: 総合ヘルスチェック
- GET /ready: レディネスチェック（トラフィック受付可否）
- GET /live: ライブネスチェック（プロセス生存確認）

=== Kubernetesでの使用 ===
livenessProbe:
  httpGet:
    path: /live
    port: 8000

readinessProbe:
  httpGet:
    path: /ready
    port: 8000
"""
from fastapi import APIRouter, Depends

from src.api.schemas import HealthResponse
from src.api.dependencies import get_redis_store
from src.storage.redis_client import RedisRecommendationStore

# ルーターの作成
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check service health and Redis connectivity",
)
async def health_check(
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
) -> HealthResponse:
    """
    総合ヘルスチェック

    サービスの健全性状態を返す。
    Redis接続状態とモデル情報を含む。

    処理内容:
        1. Redis接続を確認
        2. モデルメタデータを取得（接続成功時）
        3. 状態を判定（healthy/degraded）

    Args:
        redis_store: Redis接続（依存性注入）

    Returns:
        HealthResponse:
            - status: "healthy" or "degraded"
            - redis_connected: Redis接続可否
            - model_updated_at: モデル更新日時
            - mrr_at_20: モデルの評価スコア
    """
    # Redis接続を確認
    redis_connected = redis_store.health_check()

    # 接続成功時はメタデータも取得
    metadata = redis_store.get_metadata() if redis_connected else {}

    # 状態を判定
    # Redis接続が可能なら "healthy"、不可なら "degraded"
    status = "healthy" if redis_connected else "degraded"

    return HealthResponse(
        status=status,
        redis_connected=redis_connected,
        model_updated_at=metadata.get("trained_at"),
        mrr_at_20=metadata.get("mrr_at_20"),
    )


@router.get(
    "/ready",
    summary="Readiness check",
    description="Check if service is ready to accept traffic",
)
async def readiness_check(
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
) -> dict:
    """
    レディネスチェック

    サービスがトラフィックを受け付ける準備ができているかを確認。
    Kubernetesのreadinessprobeで使用。

    準備完了の条件:
        1. Redis接続が可能
        2. 推薦データが保存されている

    Args:
        redis_store: Redis接続（依存性注入）

    Returns:
        dict:
            - ready: True/False
            - redis: Redis接続状態（not ready時のみ）
            - has_data: データ存在状態（not ready時のみ）
    """
    # Redis接続を確認
    redis_ok = redis_store.health_check()

    # メタデータを取得してデータ有無を確認
    metadata = redis_store.get_metadata()

    # 推薦データが存在するか（user_count > 0）
    has_data = metadata.get("user_count", 0) > 0

    # 両方の条件を満たせばready
    if redis_ok and has_data:
        return {"ready": True}

    # 詳細な状態を返す（デバッグ用）
    return {
        "ready": False,
        "redis": redis_ok,
        "has_data": has_data,
    }


@router.get(
    "/live",
    summary="Liveness check",
    description="Check if service is alive",
)
async def liveness_check() -> dict:
    """
    ライブネスチェック

    プロセスが生存しているかを確認。
    KubernetesのlivenessProbeで使用。

    このエンドポイントが応答を返せば生存とみなす。
    外部依存（Redis等）は確認しない。

    Returns:
        dict: {"alive": True}
    """
    # 単純に応答を返すだけ
    # このレスポンスが返れば、プロセスは生存している
    return {"alive": True}
