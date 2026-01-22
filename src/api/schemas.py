"""
APIリクエスト/レスポンススキーマ定義モジュール

FastAPIで使用するPydanticモデルを定義。
リクエストの検証とレスポンスの型定義に使用。

=== 主要スキーマ ===
- RecommendationItem: 単一の推薦アイテム
- RecommendationResponse: ユーザーへの推薦レスポンス
- BatchRecommendationResponse: バッチ推薦レスポンス
- HealthResponse: ヘルスチェックレスポンス
- MetadataResponse: モデルメタデータレスポンス
"""
from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    """
    単一の推薦アイテムスキーマ

    推薦リストの各アイテムを表現。
    アイテムIDと推薦スコアのペア。

    Attributes:
        item_id: アイテム（投稿）ID
        score: 推薦スコア（0以上、高いほど推薦度が高い）
    """

    item_id: str = Field(..., description="Post/Item ID")
    score: float = Field(..., ge=0, description="Recommendation score")

    class Config:
        """Pydantic設定"""
        json_schema_extra = {
            "example": {"item_id": "12345", "score": 0.95}
        }


class RecommendationResponse(BaseModel):
    """
    推薦レスポンススキーマ

    単一ユーザーへの推薦結果を返す際に使用。

    Attributes:
        user_id: 対象ユーザーID
        recommendations: 推薦アイテムのリスト（スコア降順）
        count: 返却された推薦数
    """

    user_id: str = Field(..., description="User ID")
    recommendations: list[RecommendationItem] = Field(
        ..., description="List of recommended items"
    )
    count: int = Field(..., ge=0, description="Number of recommendations returned")

    class Config:
        """Pydantic設定"""
        json_schema_extra = {
            "example": {
                "user_id": "user_123",
                "recommendations": [
                    {"item_id": "post_456", "score": 0.95},
                    {"item_id": "post_789", "score": 0.87},
                ],
                "count": 2,
            }
        }


class RecommendationRequest(BaseModel):
    """
    バッチ推薦リクエストスキーマ

    複数ユーザーの推薦を一括取得する際のリクエスト。

    Attributes:
        user_ids: 取得対象のユーザーIDリスト（1-100件）
        limit: 各ユーザーの最大推薦数（デフォルト: 20）
    """

    user_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of user IDs",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Max recommendations per user",
    )


class BatchRecommendationResponse(BaseModel):
    """
    バッチ推薦レスポンススキーマ

    複数ユーザーの推薦結果を一括返却。

    Attributes:
        recommendations: ユーザーIDをキーとした推薦結果の辞書
        user_count: 推薦を返却したユーザー数
    """

    recommendations: dict[str, list[RecommendationItem]] = Field(
        ..., description="Recommendations by user ID"
    )
    user_count: int = Field(..., description="Number of users with recommendations")


class HealthResponse(BaseModel):
    """
    ヘルスチェックレスポンススキーマ

    サービスの健全性状態を返却。

    Attributes:
        status: サービス状態（"healthy" or "degraded"）
        redis_connected: Redis接続状態
        model_updated_at: モデル最終更新日時
        mrr_at_20: モデルのMRR@20スコア
    """

    status: str = Field(..., description="Service status")
    redis_connected: bool = Field(..., description="Redis connection status")
    model_updated_at: str | None = Field(
        None, description="Last model update timestamp"
    )
    mrr_at_20: float | None = Field(None, description="Model MRR@20 score")

    class Config:
        """Pydantic設定"""
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "redis_connected": True,
                "model_updated_at": "2024-01-15T10:30:00",
                "mrr_at_20": 0.125,
            }
        }


class MetadataResponse(BaseModel):
    """
    モデルメタデータレスポンススキーマ

    学習済みモデルの詳細情報を返却。

    Attributes:
        trained_at: 学習日時
        stored_at: Redis保存日時
        user_count: 学習ユーザー数
        mrr_at_20: MRR@20スコア
        mrr_std: MRR標準偏差
        factors: 潜在因子数
        regularization: 正則化パラメータ
        iterations: 学習反復回数
    """

    trained_at: str | None = Field(None, description="Training timestamp")
    stored_at: str | None = Field(None, description="Storage timestamp")
    user_count: int | None = Field(None, description="Number of users")
    mrr_at_20: float | None = Field(None, description="MRR@20 score")
    mrr_std: float | None = Field(None, description="MRR standard deviation")
    factors: int | None = Field(None, description="Model factors")
    regularization: float | None = Field(None, description="Regularization")
    iterations: int | None = Field(None, description="Training iterations")


class ErrorResponse(BaseModel):
    """
    エラーレスポンススキーマ

    エラー発生時のレスポンス形式。

    Attributes:
        detail: エラーメッセージ
        error_code: エラーコード（オプション）
    """

    detail: str = Field(..., description="Error message")
    error_code: str | None = Field(None, description="Error code")

    class Config:
        """Pydantic設定"""
        json_schema_extra = {
            "example": {
                "detail": "User not found",
                "error_code": "USER_NOT_FOUND",
            }
        }
