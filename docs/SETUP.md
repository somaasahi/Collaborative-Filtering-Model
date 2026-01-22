# セットアップガイド

新しくプロジェクトに参画するメンバー向けの環境構築手順です。

---

## 目次

1. [前提条件](#1-前提条件)
2. [リポジトリの取得](#2-リポジトリの取得)
3. [環境変数の設定](#3-環境変数の設定)
4. [Dockerでの起動](#4-dockerでの起動)
5. [初回バッチ実行](#5-初回バッチ実行)
6. [動作確認](#6-動作確認)
7. [ローカル開発環境（オプション）](#7-ローカル開発環境オプション)
8. [定期実行設定](#8-定期実行設定)
9. [トラブルシューティング](#9-トラブルシューティング)
10. [次のステップ](#10-次のステップ)

---

## 1. 前提条件

以下のソフトウェアがインストールされていることを確認してください。

### 必須

| ソフトウェア | バージョン | 確認コマンド |
|------------|-----------|-------------|
| Docker | 20.10以上 | `docker --version` |
| Docker Compose | 2.0以上 | `docker compose version` |
| Git | 2.0以上 | `git --version` |

### 既存サービスとの連携

このシステムは既存の連携サービスと連携して動作します。
以下のDockerコンテナが起動していることを確認してください。

```bash
# 確認コマンド（連携サービスのコンテナが起動しているか確認）
docker ps

# 連携サービスのMySQLコンテナが起動していることを確認
```

**重要**: 連携サービスのMySQLコンテナが起動していないと、バッチ処理でデータを取得できません。

---

## 2. リポジトリの取得

```bash
# リポジトリをクローン
git clone <リポジトリURL> recsys
cd recsys
```

### ディレクトリ構成の確認

```bash
ls -la

# 以下のファイル/ディレクトリが存在することを確認
# - docker-compose.yml
# - Dockerfile
# - Dockerfile.batch
# - config/
# - src/
# - batch/
```

---

## 3. 環境変数の設定

### 3.1 .envファイルの作成

```bash
# サンプルからコピー
cp .env.example .env

# エディタで開いて編集
vim .env  # または好みのエディタ
```

### 3.2 設定項目

`.env`ファイルを以下のように編集します。

```bash
# ===========================================
# MySQL接続設定（必須）
# ===========================================
# 連携サービスのMySQLコンテナへの接続情報
MYSQL_HOST=<連携サービスのMySQLホスト名>
MYSQL_PORT=3306
MYSQL_USER=<MySQLユーザー名>
MYSQL_PASSWORD=<MySQLパスワード>
MYSQL_DATABASE=<データベース名>

# Docker Network（連携サービスの外部ネットワーク名）
EXTERNAL_NETWORK_NAME=<連携サービスのネットワーク名>

# ===========================================
# Redis設定（通常は変更不要）
# ===========================================
REDIS_HOST=redis
REDIS_PORT=6379
REDIS_DB=0

# ===========================================
# モデル設定（通常は変更不要）
# ===========================================
MODEL_FACTORS=64
MODEL_REGULARIZATION=0.01
MODEL_ITERATIONS=25

# ===========================================
# Optuna設定（ハイパーパラメータ最適化）
# ===========================================
# 初回は false にして、安定稼働後に true にすることを推奨
OPTUNA_ENABLED=false
OPTUNA_N_TRIALS=50
```

### 3.3 MySQLパスワードの確認方法

連携サービスのプロジェクトの`.env`や`docker-compose.yml`を確認してください。

```bash
# 例: 連携サービスのプロジェクトの設定を確認
cat /path/to/service/.env | grep MYSQL_PASSWORD
```

---

## 4. Dockerでの起動

### 4.1 イメージのビルド

```bash
# 初回はビルドが必要（数分かかります）
docker compose build
```

### 4.2 サービスの起動

```bash
# APIとRedisを起動
docker compose up -d api redis

# 起動確認
docker compose ps

# 期待される出力
# NAME                STATUS
# recsys-api-1        Up
# recsys-redis-1      Up
```

### 4.3 ログの確認

```bash
# APIのログを確認
docker compose logs -f api

# 正常起動時のログ例
# INFO:     Started server process
# INFO:     Waiting for application startup.
# INFO:     Starting Recommendation API...
# INFO:     Application startup complete.
```

---

## 5. 初回バッチ実行

推薦を提供するには、まずバッチパイプラインを実行してモデルを学習する必要があります。

### 5.1 バッチの実行

```bash
# バッチコンテナでパイプラインを実行
docker compose run --rm batch python -m batch.daily_pipeline
```

### 5.2 実行時のログ

正常に実行されると、以下のようなログが出力されます。

```
============================================================
Starting daily recommendation pipeline
Started at: 2024-01-15T10:30:00
============================================================
[Step 1/5] Extracting data from MySQL...
  Extracting post_browsing...
  Extracting like...
  ...
  Extracted 150000 total events
[Step 2/5] Building interaction scores...
  Built 80000 interactions
  Users: 5000, Items: 3000
[Step 3/5] Training ALS model...
  Interaction matrix shape: (5000, 3000), nnz: 80000
  Starting ALS training...
  ALS training completed
  Model trained: 5000 users, 3000 items
[Step 4/5] Evaluating model...
  Evaluation split 1/3
  Evaluation split 2/3
  Evaluation split 3/3
  MRR@20: 0.1250 (+/- 0.0050)
  Hit Rate@20: 0.3500
[Step 5/5] Deploying to Redis...
  Deployed recommendations for 5000 users
============================================================
Pipeline completed successfully in 45.3s
============================================================
```

### 5.3 実行時間の目安

| データ規模 | 所要時間 |
|-----------|---------|
| ユーザー1万、イベント10万 | 1-2分 |
| ユーザー10万、イベント100万 | 5-10分 |
| ユーザー100万、イベント1000万 | 30-60分 |

---

## 6. 動作確認

### 6.1 ヘルスチェック

```bash
# APIのヘルスチェック
curl http://localhost:8001/health

# 期待される出力
{
  "status": "healthy",
  "redis_connected": true,
  "model_updated_at": "2024-01-15T10:30:00",
  "mrr_at_20": 0.125
}
```

### 6.2 推薦の取得

```bash
# ユーザーID 12345 の推薦を取得
curl http://localhost:8001/api/v1/users/12345/recommendations

# 期待される出力
{
  "user_id": "12345",
  "recommendations": [
    {"item_id": "67890", "score": 0.95},
    {"item_id": "11111", "score": 0.87},
    ...
  ],
  "count": 20
}
```

### 6.3 メタデータの確認

```bash
curl http://localhost:8001/api/v1/metadata

# モデルの学習情報が表示されます
{
  "trained_at": "2024-01-15T10:30:00",
  "user_count": 5000,
  "mrr_at_20": 0.125,
  "factors": 64,
  "regularization": 0.01,
  "iterations": 25
}
```

### 6.4 Swagger UIで確認

ブラウザで以下のURLにアクセスすると、APIドキュメントを確認できます。

- Swagger UI: http://localhost:8001/docs
- ReDoc: http://localhost:8001/redoc

---

## 7. ローカル開発環境（オプション）

Dockerを使わずにローカルで開発したい場合の手順です。

### 7.1 Python環境の準備

```bash
# Python 3.11以上を推奨
python --version
# Python 3.11.x

# 仮想環境の作成
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows
```

### 7.2 依存関係のインストール

```bash
# 開発用依存関係も含めてインストール
pip install -e ".[dev]"
```

### 7.3 Redisの起動

```bash
# Redisだけ Docker で起動
docker compose up -d redis
```

### 7.4 環境変数の設定

```bash
# ローカル用の環境変数を設定
export MYSQL_HOST=localhost
export MYSQL_PORT=3306  # または連携サービスのMySQLポート
export REDIS_HOST=localhost
export REDIS_PORT=6380
```

### 7.5 APIの起動

```bash
# 開発モード（ホットリロード有効）
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8001
```

### 7.6 バッチの実行

```bash
# ローカルでバッチ実行
python -m batch.daily_pipeline

# 抽出をスキップ（既存データを使用）
python -m batch.daily_pipeline --skip-extraction
```

### 7.7 テストの実行

```bash
# 全テスト実行
pytest tests/

# 特定のテストのみ
pytest tests/unit/test_metrics.py -v

# カバレッジ付き
pytest tests/ --cov=src --cov-report=html
```

---

## 8. 定期実行設定

### 8.1 cron 設定

```bash
# 毎日午前3時に実行
0 3 * * * cd /path/to/recsys && docker compose run --rm batch python -m batch.daily_pipeline >> /var/log/recsys/batch.log 2>&1
```

### 8.2 Docker 内 cron

```bash
# バッチコンテナを常駐させる場合
docker compose up -d batch
```

---

## 9. トラブルシューティング

### 9.1 MySQL 接続エラー

```bash
# ネットワーク確認
docker network ls
docker network inspect external_service_network

# MySQL ホスト名解決確認
docker compose run --rm batch ping -c 3 service-mysql
```

### 9.2 Redis 接続エラー

```bash
# Redis 状態確認
docker compose exec redis redis-cli ping
```

### 9.3 データ確認

```bash
# 生成されたファイル確認
ls -la data/processed/
ls -la data/models/

# Parquet ファイルの内容確認
docker compose run --rm batch python -c "
import pandas as pd
df = pd.read_parquet('data/processed/events.parquet')
print(df.info())
print(df.head())
"
```

---

## 10. 次のステップ

セットアップが完了したら、以下のドキュメントを参照してください。

- **[設計書 (ARCHITECTURE.md)](./ARCHITECTURE.md)**: システムの詳細な設計仕様、パイプラインフロー、API仕様

---

## 問い合わせ

セットアップで問題が発生した場合は、以下を確認してください。

1. 上記のトラブルシューティング
2. 設計書の[環境変数](./ARCHITECTURE.md#10-環境変数)セクション
3. Dockerのログ出力

それでも解決しない場合は、チームメンバーに相談してください。
