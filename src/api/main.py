"""
FastAPIアプリケーションエントリーポイント

推薦システムのREST APIを提供。
Redisに保存された推薦結果を取得するエンドポイントを公開。

=== エンドポイント一覧 ===
- GET /health: ヘルスチェック
- GET /ready: レディネスチェック
- GET /live: ライブネスチェック
- GET /api/v1/users/{user_id}/recommendations: ユーザーへの推薦取得
- POST /api/v1/recommendations/batch: 複数ユーザーへの推薦取得
- GET /api/v1/metadata: モデルメタデータ取得
- GET /api/v1/stats: 統計情報取得

=== 起動方法 ===
# 開発環境
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Docker
docker-compose up api

=== ドキュメント ===
- Swagger UI: /docs
- ReDoc: /redoc
- OpenAPI: /openapi.json
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import health, recommendations
from src.api.dependencies import get_redis_store, reset_redis_store

# ========================================
# ロギング設定
# ========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    アプリケーションライフスパンマネージャー

    FastAPIアプリケーションの起動時と終了時の処理を定義。
    - 起動時: Redis接続確認
    - 終了時: Redis接続クローズ

    Args:
        app: FastAPIアプリケーションインスタンス

    Yields:
        None（コンテキストマネージャとして使用）
    """
    # ========================================
    # 起動時の処理
    # ========================================
    logger.info("Starting Recommendation API...")

    # Redis接続を確認
    redis_store = get_redis_store()
    if redis_store.health_check():
        logger.info("Redis connection established")
    else:
        # Redis接続失敗でも起動は継続（degraded状態として）
        logger.warning("Redis connection failed - service may be degraded")

    # アプリケーション実行中
    yield

    # ========================================
    # 終了時の処理
    # ========================================
    logger.info("Shutting down Recommendation API...")
    # Redis接続をクローズ
    reset_redis_store()


def create_app() -> FastAPI:
    """
    FastAPIアプリケーションを作成・設定

    アプリケーションの設定:
        - CORS設定（全オリジン許可）
        - ルーターの登録
        - ライフスパンマネージャーの設定

    Returns:
        設定済みのFastAPIアプリケーション
    """
    # ========================================
    # アプリケーションの作成
    # ========================================
    app = FastAPI(
        title="Recommendation API",
        description="Implicit ALS-based recommendation system API",
        version="1.0.0",
        lifespan=lifespan,
        # ドキュメントエンドポイント
        docs_url="/docs",      # Swagger UI
        redoc_url="/redoc",    # ReDoc
        openapi_url="/openapi.json",  # OpenAPI スキーマ
    )

    # ========================================
    # CORSミドルウェアの設定
    # ========================================
    # 開発・テスト用に全オリジン許可
    # 本番環境では適切なオリジンに制限することを推奨
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],       # 全オリジン許可
        allow_credentials=True,    # 認証情報の送信を許可
        allow_methods=["*"],       # 全HTTPメソッド許可
        allow_headers=["*"],       # 全ヘッダー許可
    )

    # ========================================
    # ルーターの登録
    # ========================================
    # ヘルスチェック系エンドポイント
    app.include_router(
        health.router,
        tags=["Health"],
    )

    # 推薦系エンドポイント（/api/v1 プレフィックス）
    app.include_router(
        recommendations.router,
        prefix="/api/v1",
        tags=["Recommendations"],
    )

    return app


# ========================================
# アプリケーションインスタンスの作成
# ========================================
# uvicornから参照されるインスタンス
app = create_app()


if __name__ == "__main__":
    # 開発用：直接実行時の設定
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # コード変更時に自動リロード
    )
