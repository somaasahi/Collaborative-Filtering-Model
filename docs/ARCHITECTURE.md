# レコメンドシステム 設計書

## 1. 概要

本システムは、Implicit ALS（Alternating Least Squares）を用いた協調フィルタリングベースの推薦システムである。
ユーザーの暗黙的フィードバック（閲覧、いいね、購入等）から嗜好を学習し、パーソナライズされた推薦を生成する。

### 1.1 主要な特徴

- **Implicit Feedback**: 明示的な評価（1-5 星）ではなく、行動データから嗜好を推定
- **バッチ学習**: 日次でモデルを完全再学習（インクリメンタル学習ではない）
- **時間減衰**: 古いイベントほど重みを下げる仕組み
- **金額考慮**: 購入金額を対数変換してスコアに反映

---

## 2. アルゴリズム

### 2.1 Implicit ALS（Alternating Least Squares）

暗黙的フィードバックに対する行列分解アルゴリズム。

#### 基本的な考え方

1. ユーザー × アイテムのインタラクション行列 R を用意
2. R を低ランク行列 U（ユーザー因子）と V（アイテム因子）に分解
3. R ≈ U × V^T となるように最適化

#### 推薦スコアの計算

```
score(user, item) = U[user] · V[item]^T
```

ユーザーベクトルとアイテムベクトルの内積が推薦スコアとなる。

#### ハイパーパラメータ

| パラメータ     | デフォルト値 | 説明                | Optuna 探索範囲         |
| -------------- | ------------ | ------------------- | ----------------------- |
| factors        | 64           | 潜在因子の次元数    | 16-256（step 16）       |
| regularization | 0.01         | L2 正則化パラメータ | 1e-4 - 1.0（log scale） |
| iterations     | 25           | 最適化の反復回数    | 10-50                   |

### 2.2 使用ライブラリ

- **implicit**: Implicit ALS の実装
- **scipy.sparse**: 疎行列の効率的な表現

---

## 3. スコア計算式

イベントからインタラクションスコアを計算する式。

### 3.1 計算式

```
score = (base_weight + log(1 + amount)) × decay × max(decay, floor)
```

各要素の説明：

| 要素            | 説明                                         |
| --------------- | -------------------------------------------- |
| base_weight     | イベントタイプごとの基本重み                 |
| log(1 + amount) | 金額の対数変換（大きな金額の影響を緩やかに） |
| decay           | 時間減衰係数                                 |
| floor           | 最小減衰率（スコアが 0 にならないよう保証）  |

### 3.2 時間減衰の計算

```
decay = 2^(-days_since_event / half_life)
```

- **半減期（half_life）**: この日数が経過するとスコアが半分になる
- 例: half_life=30 の場合
  - 30 日後: decay = 0.5
  - 60 日後: decay = 0.25
  - 90 日後: decay = 0.125

### 3.3 イベント重み設定

| イベント                          | base_weight | half_life（日） | floor | has_amount | データソース            |
| --------------------------------- | ----------- | --------------- | ----- | ---------- | ----------------------- |
| post_browsing（投稿閲覧）         | 0.1         | 7               | 0.05  | false      | post_browsing_histories |
| like（いいね）                    | 1.0         | 30              | 0.1   | false      | likes                   |
| comment（コメント）               | 1.5         | 45              | 0.15  | false      | comments                |
| comment_boost（コメントブースト） | 1.0         | 90              | 0.5   | true       | orders (orders_type=13) |
| chip_post（投稿投げ銭）           | 1.3         | 180             | 0.7   | true       | orders (orders_type=1)  |
| purchase_post（単品購入）         | 2.0         | 180             | 0.8   | true       | orders (orders_type=10) |
| back_number（バックナンバー）     | 1.8         | 180             | 0.8   | true       | orders (orders_type=11) |

### 3.4 設計意図

- **購入 > いいね > 閲覧**: 行動の強度に応じた重み付け
- **金額の対数変換**: 高額購入の影響を緩やかにする
- **長い半減期（購入系）**: 購入は重要なシグナルなので長く保持
- **短い半減期（閲覧系）**: 閲覧は一時的な興味なので早く減衰
- **floor 値**: 古いイベントでも完全に無視しない

---

## 4. 評価方法

### 4.0 学習対象と評価対象の違い

| フェーズ | 対象ユーザー | 対象イベント |
|---------|-------------|-------------|
| **学習** | 何らかのイベントがある全ユーザー | 閲覧、いいね、コメント、投げ銭、購入すべて |
| **評価** | 購入履歴があるユーザーのみ | purchase_post、back_number |
| **レコメンド生成** | 学習に含まれた全ユーザー | - |

- 購入経験がなくても、いいねや閲覧だけのユーザーも**学習には含まれる**
- ただしMRR・Hit Rateの**評価対象は購入経験者のみ**（「次に何を買うか」を予測するため）

### 4.1 Last Purchase Holdout

各ユーザーの最後の購入をテストデータとしてホールドアウトする評価戦略。

#### 処理フロー

1. 購入イベント（purchase_post, back_number）を抽出
2. 各ユーザーの最後の購入を特定
3. その購入をテストデータとして分離
4. 残りのデータでモデルを学習
5. テストユーザーに対して推薦を生成
6. 推薦リストに正解アイテムが含まれるかを評価

#### 評価対象

- **対象**: 1 回以上購入したユーザーのみ
- **Ground Truth**: purchase_post または back_number

### 4.2 評価メトリクス

#### MRR@K（Mean Reciprocal Rank）

```
MRR = 1/rank  (if rank <= K)
MRR = 0       (if not found in top-K)
```

- K = 20（Top-20 で評価）
- 正解アイテムの順位の逆数
- 1 位に正解があれば 1.0、2 位なら 0.5、3 位なら 0.33...

#### Hit Rate@K

```
HR = 1.0  (if found in top-K)
HR = 0.0  (if not found)
```

### 4.3 複数回評価

評価の安定性を確保するため、3 回評価して平均を取る。

```
n_splits = 3
結果 = {
    "mrr_mean": 3回の平均,
    "mrr_std": 標準偏差,
    "hit_rate_mean": 3回の平均,
    "hit_rate_std": 標準偏差
}
```

### 4.4 閾値

- **min_mrr**: MRR の最低閾値（これを下回ると警告「デプロイしていいか怪しい」）
- デフォルト: 0.05 平均的に20位以内には正解が入るレベル(1/20=0.05)

### 4.5 評価履歴

各バッチ実行時の評価結果は `data/evaluation_history.json` に自動保存される。
これにより、モデルの性能推移を追跡し、パラメータ変更の効果を比較できる。

#### 保存されるデータ構造 ※下に各項目の説明あり

```json
{
  "timestamp": "2024-01-15T10:30:00",
  "metrics": {
    "mrr_mean": 0.125,
    "mrr_std": 0.005,
    "hit_rate_mean": 0.35,
    "hit_rate_std": 0.01,
    "n_evaluated": 1500
  },
  "hyperparams": {
    "factors": 64,
    "regularization": 0.01,
    "iterations": 25
  },
  "data_stats": {
    "n_users": 5000,
    "n_items": 3000,
    "n_interactions": 80000
  },
  "optuna_enabled": false,
  "note": ""
}
```

#### 各項目の詳細説明

| 項目 | 説明 |
|------|------|
| **timestamp** | 評価実行日時（ISO 8601形式）。バッチ実行のタイミングを記録 |

**metrics（評価指標）**

| 項目 | 説明 |
|------|------|
| **mrr_mean** | Mean Reciprocal Rank の平均値。正解アイテムの順位の逆数の平均。例: 0.125 = 平均して8位付近に正解がある（1/8 ≈ 0.125）。値が高いほど上位に正解が出現 |
| **mrr_std** | MRR の標準偏差。複数回評価（n_splits）間のばらつき。小さいほど安定した評価結果 |
| **hit_rate_mean** | Hit Rate の平均値。Top-K(=20)内に正解が含まれる割合。0.35 = 35%のユーザーでTop-K内に正解アイテムがヒット |
| **hit_rate_std** | Hit Rate の標準偏差。複数回評価間のばらつき |
| **n_evaluated** | 評価対象ユーザー数。購入履歴が2件以上あるユーザーのみが対象（1件はテスト用に保持、残りで学習） |

**hyperparams（ハイパーパラメータ）**

| 項目 | 説明 |
|------|------|
| **factors** | 潜在因子の次元数。ユーザーとアイテムを表現するベクトルの長さ。大きいほど表現力が高いが、過学習リスクと計算コスト増加 |
| **regularization** | L2正則化係数。過学習を防ぐためのペナルティ項の強さ。大きいほど汎化性能を重視 |
| **iterations** | ALS学習の反復回数。ユーザー因子とアイテム因子を交互に最適化する回数 |

**data_stats（データ統計）**

| 項目 | 説明 |
|------|------|
| **n_users** | 学習に使用したユニークユーザー数 |
| **n_items** | 学習に使用したユニークアイテム数 |
| **n_interactions** | 総インタラクション数（ユーザー×アイテムのペア数）。疎行列の非ゼロ要素数に相当 |

**その他**

| 項目 | 説明 |
|------|------|
| **optuna_enabled** | Optunaによるハイパーパラメータ自動最適化を実行したかどうか。`true`の場合、hyperparamsは最適化後の値 |
| **note** | 任意のメモ。手動でパラメータを変更した理由や実験の目的などを記録可能 |

#### 履歴確認コマンド

```bash
# 直近10件の履歴をテーブル表示
python -m batch.show_history

# 直近N件を表示
python -m batch.show_history -n 20

# 最良結果（MRR最高）を表示
python -m batch.show_history --best

# JSON形式で出力（他ツールとの連携用）
python -m batch.show_history --json

# CSVにエクスポート（Excel等で分析用）
python -m batch.show_history --export results.csv
```

#### 出力例

```
================================================================================
Evaluation History (Recent 5)
================================================================================
Date                 MRR@20       Hit Rate     Factors  Users      Optuna
--------------------------------------------------------------------------------
2024-01-15 10:30:00  0.1250 (±0.005) 0.3500    64       5000       No
2024-01-14 10:30:00  0.1180 (±0.006) 0.3300    64       4800       No
2024-01-13 10:30:00  0.1220 (±0.004) 0.3400    64       4600       No
2024-01-12 10:30:00  0.1350 (±0.003) 0.3800    128      4500       Yes
2024-01-11 10:30:00  0.1100 (±0.008) 0.3100    32       4400       No
================================================================================

Best MRR: 0.1350 (2024-01-12)
```

#### 前回比較機能

バッチ実行時に前回の結果と自動比較し、ログに差分を出力:

```
[Step 4/5] Evaluating model...
  MRR@20: 0.1250 (+/- 0.0050)
  Hit Rate@20: 0.3500
  vs Previous: +0.0070 MRR    ← 前回との差分
```

#### 活用方法

| 目的                     | コマンド                                           |
| ------------------------ | -------------------------------------------------- |
| 日々の性能モニタリング   | `python -m batch.show_history`                     |
| パラメータ調整の効果確認 | `python -m batch.show_history -n 20`               |
| 最良パラメータの特定     | `python -m batch.show_history --best`              |
| レポート作成             | `python -m batch.show_history --export report.csv` |
| 自動監視システム連携     | `python -m batch.show_history --json`              |

---

## 5. システムアーキテクチャ

### 5.1 全体構成

```
┌─────────────────────────────────────────────────────────────┐
│                        既存サービス                          │
│  ┌─────────────────┐  ┌─────────────────┐                  │
│  │ 連携サービス    │  │ 連携サービス    │                  │
│  │   (MySQL DB)    │  │   (API Server)  │                  │
│  └────────┬────────┘  └────────┬────────┘                  │
│           │                    │                            │
│           │ external-network   │                            │
└───────────┼────────────────────┼────────────────────────────┘
            │                    │
            ▼                    ▼
┌───────────────────────────────────────────────────────────┐
│                    推薦システム (recsys)                    │
│                                                            │
│  ┌──────────────┐    ┌──────────────┐    ┌─────────────┐  │
│  │    Batch     │───▶│    Redis     │◀───│     API     │  │
│  │  (日次学習)   │    │  (キャッシュ)  │    │  (FastAPI)  │  │
│  └──────┬───────┘    └──────────────┘    └─────────────┘  │
│         │                                       ▲          │
│         │ MySQL抽出                              │          │
│         ▼                                       │          │
│  ┌─────────────-─┐                              │         │
│  │ 連携サービス  │                    既存サービスから呼出   │
│  └──────────────-┘                                          │
└───────────────────────────────────────────────────────────┘
```

### 5.2 コンポーネント

| コンポーネント | 役割                 | ポート |
| -------------- | -------------------- | ------ |
| API            | 推薦結果の提供       | 8001   |
| Redis          | 推薦結果のキャッシュ | 6380   |
| Batch          | 日次学習パイプライン | -      |

---

## 6. パイプラインフロー

日次バッチパイプラインは 5 ステップで構成される。

### 6.1 全体フロー

```
Step 1: Extract    Step 2: Transform    Step 3: Train
   │                    │                    │
   ▼                    ▼                    ▼
┌──────────┐      ┌──────────┐      ┌──────────┐
│  MySQL   │──────│  events  │──────│interactions│
│  Tables  │      │ .parquet │      │ .parquet  │
└──────────┘      └──────────┘      └──────────┘
                                         │
                                         ▼
                                    ┌──────────┐
                                    │ALS Model │
                                    └────┬─────┘
                                         │
         ┌───────────────────────────────┤
         │                               │
         ▼                               ▼
   Step 4: Evaluate              Step 5: Deploy
   ┌──────────┐                  ┌──────────┐
   │  MRR@20  │                  │  Redis   │
   │ 3回評価  │                  │  保存    │
   └──────────┘                  └──────────┘
```

### 6.2 各ステップの詳細

#### Step 1: Extract（データ抽出）

- **入力**: MySQL（連携サービス）の各イベントテーブル
- **処理**: watermark を使用した増分抽出
- **出力**: events.parquet

対象テーブル：

- post_browsing_histories（閲覧）
- likes（いいね）
- comments（コメント）
- orders（orders_type=1: 投稿投げ銭、orders_type=10: 単品購入、orders_type=11: バックナンバー、orders_type=13: コメントブースト）

#### Step 2: Transform（データ変換）

- **入力**: events.parquet
- **処理**: スコア計算式を適用
- **出力**: interactions.parquet

処理内容：

1. 直近 N 日分にフィルタリング（interaction_days）
2. 各イベントのスコアを計算
3. ユーザー × アイテムでグルーピングして合算

#### Step 3: Train（モデル学習）

- **入力**: interactions.parquet
- **処理**: Implicit ALS モデルを学習
- **出力**: als*model*\*.pkl

オプション：

- Optuna によるハイパーパラメータ最適化

#### Step 4: Evaluate（評価）

- **入力**: interactions.parquet, events.parquet
- **処理**: Last Purchase Holdout 評価
- **出力**: MRR@20, Hit Rate@20（3 回平均）
- **履歴保存**: evaluation_history.json に結果を追記

#### Step 5: Deploy（デプロイ）

- **入力**: 学習済みモデル
- **処理**: 全ユーザーの推薦を生成して Redis に保存
- **出力**: Redis（TTL 付き）

保存内容：

- 各ユーザーの推薦リスト（Top-K）
- モデルメタデータ（MRR、学習日時等）

### 6.3 実行ログ例

```
============================================================
Starting daily recommendation pipeline
Started at: 2024-01-15T03:00:00
============================================================
[Step 1/5] Extracting data from MySQL...
  Extracting post_browsing...
  Extracting like...
  Extracting comment...
  Extracting comment_boost...
  Extracting chip_post...
  Extracting purchase_post...
  Extracting back_number...
  Extracted 500,000 total events
[Step 2/5] Building interaction scores...
  Built 150,000 interactions
  Users: 10,000, Items: 5,000
[Step 3/5] Training ALS model...
  Model trained: 10,000 users, 5,000 items
[Step 4/5] Evaluating model...
  MRR@20: 0.1250 (+/- 0.0050)
  Hit Rate@20: 0.3500
  vs Previous: +0.0070 MRR
[Step 5/5] Deploying to Redis...
  Deployed recommendations for 10,000 users
============================================================
Pipeline completed successfully in 120.5s
============================================================
```

---

## 7. データフロー

### 7.1 ファイル構成

```
data/
├── raw/                    # 生データ（未使用）
├── processed/
│   ├── events.parquet      # 正規化済みイベント
│   └── interactions.parquet # スコア計算済みインタラクション
├── models/
│   ├── als_model_latest.pkl    # 最新モデル
│   └── als_model_YYYYMMDD_HHMMSS.pkl  # 日付付きモデル
└── watermark.json          # 増分抽出用watermark
```

### 7.2 データスキーマ

#### events.parquet

| カラム     | 型       | 説明               |
| ---------- | -------- | ------------------ |
| user_id    | int      | ユーザー ID        |
| post_id    | int      | 投稿 ID            |
| amount     | float    | 金額（購入系のみ） |
| timestamp  | datetime | イベント日時       |
| event_type | str      | イベントタイプ     |

#### interactions.parquet

| カラム  | 型    | 説明               |
| ------- | ----- | ------------------ |
| user_id | int   | ユーザー ID        |
| item_id | int   | アイテム（投稿）ID |
| score   | float | 計算されたスコア   |

---

## 8. API 仕様

### 8.1 エンドポイント一覧

| Method | Path                                    | 説明               |
| ------ | --------------------------------------- | ------------------ |
| GET    | /health                                 | ヘルスチェック     |
| GET    | /ready                                  | レディネスチェック |
| GET    | /live                                   | ライブネスチェック |
| GET    | /api/v1/users/{user_id}/recommendations | 推薦取得           |
| POST   | /api/v1/recommendations/batch           | バッチ推薦取得     |
| GET    | /api/v1/metadata                        | モデルメタデータ   |
| GET    | /api/v1/stats                           | 統計情報           |

### 8.2 推薦取得 API

#### リクエスト

```
GET /api/v1/users/{user_id}/recommendations?limit=20
```

#### レスポンス

```json
{
  "user_id": "12345",
  "recommendations": [
    { "item_id": "67890", "score": 0.95 },
    { "item_id": "11111", "score": 0.87 }
  ],
  "count": 2
}
```

---

## 9. ディレクトリ構成

```
recsys/
├── docker-compose.yml      # Docker構成
├── Dockerfile              # API用Dockerfile
├── Dockerfile.batch        # バッチ用Dockerfile
├── pyproject.toml          # Python依存関係
├── .env.example            # 環境変数サンプル
│
├── config/
│   ├── settings.py         # Pydantic Settings
│   └── event_weights.yaml  # イベント重み設定
│
├── src/
│   ├── data/               # データ取得・変換
│   │   ├── mysql_extractor.py
│   │   ├── watermark.py
│   │   ├── event_normalizer.py
│   │   └── interaction_builder.py
│   │
│   ├── model/              # MLモデル
│   │   ├── als_trainer.py
│   │   └── optimizer.py
│   │
│   ├── evaluation/         # 評価
│   │   ├── splitter.py
│   │   ├── metrics.py
│   │   └── evaluator.py
│   │
│   ├── storage/            # ストレージ
│   │   ├── redis_client.py
│   │   └── parquet_io.py
│   │
│   └── api/                # FastAPI
│       ├── main.py
│       ├── schemas.py
│       ├── dependencies.py
│       └── routes/
│           ├── health.py
│           └── recommendations.py
│
├── batch/                  # バッチ処理
│   └── daily_pipeline.py
│
├── data/                   # データ（gitignore）
│   ├── processed/
│   ├── models/
│   └── watermark.json
│
├── docs/                   # ドキュメント
│   ├── ARCHITECTURE.md     # 設計書（本ファイル）
│   ├── SETUP.md            # セットアップガイド
│   └── EXECUTION_FLOW.md   # 実行フロー
│
└── tests/                  # テスト
    ├── conftest.py
    ├── unit/
    └── integration/
```

---

## 10. 環境変数

### 10.1 必須

| 変数           | 説明             | 例                         |
| -------------- | ---------------- | -------------------------- |
| MYSQL_HOST     | MySQL ホスト     | （連携サービスのホスト名） |
| MYSQL_USER     | MySQL ユーザー   | root                       |
| MYSQL_PASSWORD | MySQL パスワード | password                   |
| MYSQL_DATABASE | データベース名   | （連携サービスのDB名）     |

### 10.2 オプション

| 変数                 | 説明          | デフォルト |
| -------------------- | ------------- | ---------- |
| REDIS_HOST           | Redis ホスト  | localhost  |
| REDIS_PORT           | Redis ポート  | 6379       |
| MODEL_FACTORS        | 潜在因子数    | 64         |
| MODEL_REGULARIZATION | 正則化        | 0.01       |
| MODEL_ITERATIONS     | 反復回数      | 25         |
| OPTUNA_ENABLED       | Optuna 有効化 | false      |
| OPTUNA_N_TRIALS      | 試行回数      | 50         |

---

## 11. 実行方法

### 11.1 Docker 起動

```bash
# 全サービス起動
docker-compose up -d

# APIのみ
docker-compose up -d api redis

# バッチ実行
docker-compose run batch python -m batch.daily_pipeline
```

### 11.2 開発環境

```bash
# 依存関係インストール
pip install -e .

# API起動
uvicorn src.api.main:app --reload --port 8001

# バッチ実行
python -m batch.daily_pipeline
```

---

## 12. 設計上の決定事項

### 12.1 バッチ学習 vs インクリメンタル学習

**選択: バッチ学習（完全再学習）**

理由：

- シンプルで再現性が高い
- 古いデータの影響を自然に減衰できる
- モデルのドリフトを防ぎやすい

### 12.2 評価方法の選択

**選択: Last Purchase Holdout**

理由：

- 実際のユースケース「次に何を買うか」を直接評価
- 購入という強いシグナルを正解とするため信頼性が高い
- 実装がシンプル

### 12.3 金額の扱い

**選択: log(1 + amount)**

理由：

- 大きな金額の影響を緩やかにする
- 0 円でも問題なく計算できる（log(1) = 0）
- スケールが適切に抑えられる

---

## 13. 今後の拡張ポイント

### 13.1 検討可能な改善

1. **コールドスタート対策**: 新規ユーザー/アイテムへの対応
2. **コンテンツベース併用**: ハイブリッド推薦への拡張
3. **リアルタイム推薦**: インクリメンタル学習の導入
4. **A/B テスト基盤**: 複数モデルの同時評価
5. **説明可能性**: 推薦理由の提示

### 13.2 モニタリング項目

- MRR@20 の推移
- 推薦カバレッジ（推薦されるアイテムの多様性）
- レスポンスタイム
- Redis 使用量

---

## 更新履歴

| 日付       | 内容     |
| ---------- | -------- |
| 2024-01-15 | 初版作成 |
