# レコメンドシステム (recsys)

Implicit ALSを用いた協調フィルタリングベースの推薦システム。

## クイックスタート

```bash
# Docker起動
docker compose up -d redis api

# バッチ実行（初回）
docker compose run --rm batch python -m batch.daily_pipeline

# 推薦取得
curl http://localhost:8001/api/v1/users/12345/recommendations
```

## アーキテクチャ概要

```
MySQL → Extract → Transform → Train → Evaluate → Deploy → Redis → API
```

- **Extract**: MySQLから増分抽出
- **Transform**: スコア計算（時間減衰・金額考慮）
- **Train**: Implicit ALSモデル学習
- **Evaluate**: MRR@20評価（Last Purchase Holdout）
- **Deploy**: Redisに推薦保存

## 主要技術

- **推薦アルゴリズム**: Implicit ALS（implicit ライブラリ）
- **ハイパーパラメータ最適化**: Optuna
- **API**: FastAPI
- **キャッシュ**: Redis
- **データ形式**: Parquet

## ドキュメント

| ドキュメント | 内容 |
|-------------|------|
| **[セットアップガイド](docs/SETUP.md)** | 新規参画者向けの環境構築手順 |
| **[実行フロー](docs/EXECUTION_FLOW.md)** | 日次運用、定期実行設定、トラブルシューティング |
| **[設計書](docs/ARCHITECTURE.md)** | アルゴリズム、スコア計算、評価方法、API仕様 |

## API エンドポイント

| Method | Path | 説明 |
|--------|------|------|
| GET | `/health` | ヘルスチェック |
| GET | `/api/v1/users/{user_id}/recommendations` | 推薦取得 |
| POST | `/api/v1/recommendations/batch` | バッチ推薦取得 |
| GET | `/api/v1/metadata` | モデルメタデータ |

## 開発

```bash
# 依存関係インストール
pip install -e .

# API起動（開発モード）
uvicorn src.api.main:app --reload --port 8001

# テスト実行
pytest tests/

# 評価履歴の確認
python -m batch.show_history
```
