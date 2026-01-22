.PHONY: help up down ps logs logs-api logs-redis \
        batch batch-skip-extract batch-skip-deploy batch-eval-only \
        batch-full-reset batch-full-reset-skip-deploy \
        history history-best history-export \
        health redis-ping test clean reset-watermark

# デフォルトターゲット
help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "=== サービス管理 ==="
	@echo "  up              Redis + API を起動"
	@echo "  up-redis        Redis のみ起動"
	@echo "  up-api          API のみ起動"
	@echo "  down            全サービス停止"
	@echo "  ps              コンテナ状態確認"
	@echo "  logs            全サービスのログ表示"
	@echo "  logs-api        API のログ表示"
	@echo "  logs-redis      Redis のログ表示"
	@echo ""
	@echo "=== バッチパイプライン ==="
	@echo "  batch                全ステップ実行 (Extract→Transform→Train→Evaluate→Deploy)"
	@echo "  batch-skip-extract   抽出スキップ (既存の events.parquet を使用)"
	@echo "  batch-skip-deploy    デプロイスキップ (評価まで実行)"
	@echo "  batch-eval-only      評価のみ (抽出・デプロイをスキップ)"
	@echo "  batch-full-reset     watermarkリセット + 全期間で実行"
	@echo "  batch-full-reset-skip-deploy  上記 + デプロイスキップ"
	@echo "  reset-watermark      watermarkのみリセット"
	@echo ""
	@echo "=== 評価履歴 ==="
	@echo "  history          直近の評価履歴を表示"
	@echo "  history-best     最良結果を表示"
	@echo "  history-export   CSVエクスポート (results.csv)"
	@echo ""
	@echo "=== ヘルスチェック ==="
	@echo "  health           API ヘルスチェック"
	@echo "  redis-ping       Redis 接続確認"
	@echo ""
	@echo "=== 開発 ==="
	@echo "  test             テスト実行"
	@echo "  test-unit        ユニットテスト実行"
	@echo "  test-integration 統合テスト実行"
	@echo "  clean            生成ファイル削除"

# =============================================================================
# サービス管理
# =============================================================================

# 外部ネットワークの作成（存在しない場合のみ）
setup-network:
	@if [ -f .env ]; then \
		NETWORK_NAME=$$(grep EXTERNAL_NETWORK_NAME .env | cut -d '=' -f2); \
		if [ -n "$$NETWORK_NAME" ]; then \
			docker network inspect $$NETWORK_NAME >/dev/null 2>&1 || \
			(echo "Creating network: $$NETWORK_NAME" && docker network create $$NETWORK_NAME); \
		fi \
	fi

up: setup-network
	docker compose up -d --build redis api

up-redis:
	docker compose up -d redis

up-api:
	docker compose up -d api

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs -f

logs-api:
	docker compose logs -f api

logs-redis:
	docker compose logs -f redis

# =============================================================================
# バッチパイプライン
# =============================================================================

batch:
	docker compose run --rm batch python -m batch.daily_pipeline

batch-skip-extract:
	docker compose run --rm batch python -m batch.daily_pipeline --skip-extraction

batch-skip-deploy:
	docker compose run --rm batch python -m batch.daily_pipeline --skip-deploy

batch-eval-only:
	docker compose run --rm batch python -m batch.daily_pipeline --skip-extraction --skip-deploy

# watermarkリセット
reset-watermark:
	rm -f data/watermark.json
	@echo "Watermark reset completed"

# 全期間リセット実行（INTERACTION_DAYS=730で2年分）
batch-full-reset: reset-watermark
	docker compose run --rm -e MODEL_INTERACTION_DAYS=730 batch python -m batch.daily_pipeline

# 全期間リセット実行（デプロイスキップ）
batch-full-reset-skip-deploy: reset-watermark
	docker compose run --rm -e MODEL_INTERACTION_DAYS=730 batch python -m batch.daily_pipeline --skip-deploy

# =============================================================================
# 評価履歴
# =============================================================================

history:
	docker compose run --rm batch python -m batch.show_history

history-best:
	docker compose run --rm batch python -m batch.show_history --best

history-export:
	docker compose run --rm batch python -m batch.show_history --export results.csv

# =============================================================================
# ヘルスチェック
# =============================================================================

health:
	curl -s http://localhost:8001/health | python -m json.tool

redis-ping:
	docker compose exec redis redis-cli ping

# =============================================================================
# 開発
# =============================================================================

test:
	docker compose run --rm batch pytest tests/ -v

test-unit:
	docker compose run --rm batch pytest tests/unit/ -v

test-integration:
	docker compose run --rm batch pytest tests/integration/ -v

clean:
	rm -rf data/processed/*.parquet
	rm -rf data/models/*.pkl
	@echo "Cleaned generated files"
