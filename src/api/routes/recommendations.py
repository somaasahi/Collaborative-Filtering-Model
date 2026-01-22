"""
推薦エンドポイントモジュール

ユーザーへの推薦を取得するAPIエンドポイントを提供。
Redisに保存された推薦結果を取得して返す。

=== エンドポイント一覧 ===
- GET /api/v1/users/{user_id}/recommendations: 単一ユーザーの推薦取得
- POST /api/v1/recommendations/batch: 複数ユーザーの一括推薦取得
- GET /api/v1/metadata: モデルメタデータ取得
- GET /api/v1/stats: 統計情報取得

=== 使用例 ===
# 単一ユーザー
GET /api/v1/users/12345/recommendations?limit=10

# バッチ
POST /api/v1/recommendations/batch
{
    "user_ids": ["user1", "user2", "user3"],
    "limit": 20
}
"""
from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.schemas import (
    RecommendationResponse,
    RecommendationItem,
    RecommendationRequest,
    BatchRecommendationResponse,
    MetadataResponse,
)
from src.api.dependencies import get_redis_store
from src.storage.redis_client import RedisRecommendationStore

# ルーターの作成
router = APIRouter()


@router.get(
    "/users/{user_id}/recommendations",
    response_model=RecommendationResponse,
    summary="Get recommendations for a user",
    description="Retrieve personalized recommendations for a specific user",
    responses={
        404: {"description": "No recommendations found for user"},
    },
)
async def get_recommendations(
    user_id: str,
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of recommendations",
    ),
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
) -> RecommendationResponse:
    """
    ユーザーへの推薦を取得

    指定されたユーザーIDに対するパーソナライズされた推薦を返す。
    推薦はスコア降順でソートされている。

    処理フロー:
        1. Redisから推薦を取得
        2. 存在しない場合は404エラー
        3. レスポンス形式に変換して返却

    Args:
        user_id: 推薦を取得するユーザーID
        limit: 返却する最大推薦数（1-100、デフォルト20）
        redis_store: Redis接続（依存性注入）

    Returns:
        RecommendationResponse:
            - user_id: ユーザーID
            - recommendations: 推薦リスト
            - count: 推薦数

    Raises:
        HTTPException (404): ユーザーの推薦が存在しない場合
    """
    # Redisから推薦を取得
    recommendations = redis_store.get_recommendations(user_id, n=limit)

    # 推薦が存在しない場合は404エラー
    if not recommendations:
        raise HTTPException(
            status_code=404,
            detail=f"No recommendations found for user {user_id}",
        )

    # RecommendationItemのリストに変換
    items = [
        RecommendationItem(item_id=str(item_id), score=score)
        for item_id, score in recommendations
    ]

    return RecommendationResponse(
        user_id=user_id,
        recommendations=items,
        count=len(items),
    )


@router.post(
    "/recommendations/batch",
    response_model=BatchRecommendationResponse,
    summary="Get recommendations for multiple users",
    description="Retrieve recommendations for a batch of users",
)
async def get_batch_recommendations(
    request: RecommendationRequest,
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
) -> BatchRecommendationResponse:
    """
    複数ユーザーの推薦を一括取得

    複数のユーザーIDに対する推薦を一度に取得。
    Redisのパイプライン処理で効率的に取得。

    処理フロー:
        1. リクエストからユーザーIDリストを取得
        2. Redisバッチ取得を実行
        3. 各ユーザーの結果をレスポンス形式に変換

    Args:
        request: バッチリクエスト
            - user_ids: ユーザーIDリスト（1-100件）
            - limit: 各ユーザーの最大推薦数
        redis_store: Redis接続（依存性注入）

    Returns:
        BatchRecommendationResponse:
            - recommendations: {user_id: [推薦リスト], ...}
            - user_count: 推薦を返却したユーザー数

    注意:
        存在しないユーザーはレスポンスに含まれない（エラーにはならない）
    """
    # Redisからバッチ取得
    batch_results = redis_store.get_recommendations_batch(
        request.user_ids,
        n=request.limit,
    )

    # レスポンス形式に変換
    recommendations = {}
    for user_id, items in batch_results.items():
        recommendations[str(user_id)] = [
            RecommendationItem(item_id=str(item_id), score=score)
            for item_id, score in items
        ]

    return BatchRecommendationResponse(
        recommendations=recommendations,
        user_count=len(recommendations),
    )


@router.get(
    "/metadata",
    response_model=MetadataResponse,
    summary="Get model metadata",
    description="Retrieve metadata about the recommendation model",
    responses={
        404: {"description": "No metadata found"},
    },
)
async def get_metadata(
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
) -> MetadataResponse:
    """
    モデルメタデータを取得

    学習済みモデルに関する情報を返す。
    モデルの学習日時、評価結果、ハイパーパラメータなど。

    Args:
        redis_store: Redis接続（依存性注入）

    Returns:
        MetadataResponse:
            - trained_at: 学習日時
            - stored_at: Redis保存日時
            - user_count: 学習ユーザー数
            - mrr_at_20: MRR@20スコア
            - factors: 潜在因子数
            - regularization: 正則化パラメータ
            - iterations: 学習反復回数

    Raises:
        HTTPException (404): メタデータが存在しない場合
    """
    # Redisからメタデータを取得
    metadata = redis_store.get_metadata()

    # メタデータが存在しない場合は404エラー
    if not metadata:
        raise HTTPException(
            status_code=404,
            detail="No model metadata found",
        )

    return MetadataResponse(
        trained_at=metadata.get("trained_at"),
        stored_at=metadata.get("stored_at"),
        user_count=metadata.get("user_count"),
        mrr_at_20=metadata.get("mrr_at_20"),
        mrr_std=metadata.get("mrr_std"),
        factors=metadata.get("factors"),
        regularization=metadata.get("regularization"),
        iterations=metadata.get("iterations"),
    )


@router.get(
    "/stats",
    summary="Get recommendation stats",
    description="Retrieve statistics about stored recommendations",
)
async def get_stats(
    redis_store: RedisRecommendationStore = Depends(get_redis_store),
) -> dict:
    """
    推薦統計情報を取得

    Redisに保存されている推薦の統計情報を返す。
    モニタリングやデバッグに使用。

    Args:
        redis_store: Redis接続（依存性注入）

    Returns:
        dict:
            - stored_users: 保存されているユーザー数
            - model_trained_at: モデル学習日時
            - mrr_at_20: MRR@20スコア
            - redis_connected: Redis接続状態
    """
    return redis_store.get_stats()
