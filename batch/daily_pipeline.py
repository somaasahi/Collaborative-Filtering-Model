"""
日次バッチパイプラインモジュール

毎日定時に実行され、以下の5ステップで推薦システムを更新する。

=== パイプラインフロー ===
Step 1: Extract（データ抽出）
    - MySQLから各イベントテーブルのデータを増分抽出
    - watermarkを使用して前回以降の新しいデータのみ取得
    - events.parquetとして保存

Step 2: Transform（データ変換）
    - イベントからインタラクションスコアを計算
    - 時間減衰、金額係数を適用
    - interactions.parquetとして保存

Step 3: Train（モデル学習）
    - Implicit ALSモデルを学習
    - Optunaが有効な場合はハイパーパラメータ最適化
    - モデルをファイルに保存

Step 4: Evaluate（評価）
    - Last Purchase Holdout評価
    - MRR@20を3回計測して平均を算出
    - 閾値を下回る場合は警告

Step 5: Deploy（デプロイ）
    - 全ユーザーの推薦を生成
    - Redisに保存（TTL付き）
    - メタデータ（MRR、学習日時等）も保存

=== 実行方法 ===
# Docker内で実行
python -m batch.daily_pipeline

# 抽出をスキップ（既存データを使用）
python -m batch.daily_pipeline --skip-extraction

=== cron設定例 ===
# 毎日午前3時に実行
0 3 * * * cd /app && python -m batch.daily_pipeline
"""
import logging
import sys
from datetime import datetime
from pathlib import Path

from config.settings import Settings, load_event_weights
from src.data.watermark import WatermarkManager
from src.data.mysql_extractor import MySQLExtractor
from src.data.event_normalizer import EventNormalizer
from src.data.interaction_builder import InteractionBuilder
from src.model.als_trainer import ALSTrainer
from src.model.optimizer import HyperparameterOptimizer
from src.evaluation.evaluator import Evaluator
from src.evaluation.history import EvaluationHistory
from src.storage.redis_client import RedisRecommendationStore
from src.storage.parquet_io import ParquetIO

# ========================================
# ロギング設定
# ========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


class DailyPipeline:
    """
    日次バッチパイプラインクラス

    5ステップのパイプラインを順次実行し、
    推薦システムを最新の状態に更新する。

    Attributes:
        settings: アプリケーション設定
        event_weights: イベント重み設定
        start_time: パイプライン開始時刻

    使用例:
        pipeline = DailyPipeline()
        success = pipeline.run()
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """
        パイプラインを初期化

        Args:
            settings: アプリケーション設定。Noneの場合は環境変数から読み込み
        """
        if settings is None:
            settings = Settings()

        self.settings = settings
        self.event_weights = load_event_weights()
        self.start_time = datetime.now()

        # データディレクトリの作成
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.raw_dir.mkdir(parents=True, exist_ok=True)
        self.settings.processed_dir.mkdir(parents=True, exist_ok=True)
        self.settings.models_dir.mkdir(parents=True, exist_ok=True)

    def run(self, skip_extraction: bool = False, skip_deploy: bool = False) -> bool:
        """
        パイプラインを実行

        Args:
            skip_extraction: Trueの場合、MySQLからの抽出をスキップし
                           既存のevents.parquetを使用
            skip_deploy: Trueの場合、Redisへのデプロイをスキップ
                        （Extract→Evaluate のみ実行したい場合に使用）

        Returns:
            成功した場合True、エラーの場合False
        """
        logger.info("=" * 60)
        logger.info("Starting daily recommendation pipeline")
        logger.info(f"Started at: {self.start_time.isoformat()}")
        logger.info("=" * 60)

        try:
            # ========================================
            # Step 1: データ抽出
            # ========================================
            if skip_extraction:
                logger.info("[Step 1/5] Skipping extraction, using existing data")
                events_df = self._load_existing_events()
            else:
                events_df = self._step1_extract()

            if events_df.empty:
                logger.error("No events data available")
                return False

            # ========================================
            # Step 2: データ変換（スコア計算）
            # ========================================
            interactions_df = self._step2_transform(events_df)

            if interactions_df.empty:
                logger.error("No interactions built")
                return False

            # ========================================
            # Step 3: モデル学習
            # ========================================
            trainer, best_params = self._step3_train(interactions_df)

            # ========================================
            # Step 4: モデル評価
            # ========================================
            eval_results = self._step4_evaluate(interactions_df, events_df, best_params)

            # ========================================
            # Step 5: Redisへデプロイ
            # ========================================
            if skip_deploy:
                logger.info("[Step 5/5] Skipping deploy to Redis")
            else:
                self._step5_deploy(trainer, eval_results, best_params)

            # 完了ログ
            elapsed = (datetime.now() - self.start_time).total_seconds()
            logger.info("=" * 60)
            logger.info(f"Pipeline completed successfully in {elapsed:.1f}s")
            logger.info("=" * 60)

            return True

        except Exception as e:
            logger.exception(f"Pipeline failed: {e}")
            return False

    def _step1_extract(self):
        """
        Step 1: MySQLからデータを抽出

        watermarkを使用して増分抽出を行い、
        既存のevents.parquetとマージする。

        Returns:
            全イベントを含むDataFrame
        """
        logger.info("[Step 1/5] Extracting data from MySQL...")

        # watermarkとnormalizerの初期化
        watermark = WatermarkManager(self.settings.watermark_path)
        normalizer = EventNormalizer()
        parquet_io = ParquetIO(self.settings.processed_dir)

        all_events = []

        try:
            # MySQLに接続してイベントを抽出
            with MySQLExtractor(self.settings.mysql, watermark) as extractor:
                for event_type in self.event_weights["events"].keys():
                    logger.info(f"  Extracting {event_type}...")

                    # バッチ単位で抽出・正規化
                    for batch_df in extractor.extract_events(event_type):
                        normalized = normalizer.normalize(batch_df, event_type)
                        all_events.append(normalized)

            # watermarkを保存
            watermark.save()

        except Exception as e:
            logger.error(f"MySQL extraction failed: {e}")
            # エラー時は既存データを使用
            return self._load_existing_events()

        if not all_events:
            logger.warning("No new events extracted")
            return self._load_existing_events()

        import pandas as pd

        events_df = pd.concat(all_events, ignore_index=True)

        # 既存イベントとマージ
        existing_events = self._load_existing_events()
        if not existing_events.empty:
            events_df = pd.concat([existing_events, events_df], ignore_index=True)
            # 重複を除去
            events_df = events_df.drop_duplicates(
                subset=["user_id", "post_id", "timestamp", "event_type"]
            )

        # Parquetに保存
        parquet_io.write(events_df, "events.parquet")
        logger.info(f"  Extracted {len(events_df)} total events")

        return events_df

    def _load_existing_events(self):
        """
        既存のevents.parquetを読み込み

        Returns:
            既存イベントのDataFrame。ファイルがない場合は空のDataFrame
        """
        import pandas as pd

        parquet_io = ParquetIO(self.settings.processed_dir)

        if parquet_io.exists("events.parquet"):
            return parquet_io.read("events.parquet")

        return pd.DataFrame(
            columns=["user_id", "post_id", "amount", "timestamp", "event_type"]
        )

    def _step2_transform(self, events_df):
        """
        Step 2: イベントからインタラクションスコアを計算

        時間減衰と金額係数を適用し、
        ユーザー×アイテムのスコアを算出する。

        Args:
            events_df: イベントDataFrame

        Returns:
            インタラクションDataFrame
        """
        logger.info("[Step 2/5] Building interaction scores...")

        builder = InteractionBuilder(self.event_weights, self.settings.model)
        interactions_df, stats = builder.build_with_stats(events_df)

        # Parquetに保存
        parquet_io = ParquetIO(self.settings.processed_dir)
        parquet_io.write(interactions_df, "interactions.parquet")

        logger.info(f"  Built {len(interactions_df)} interactions")
        logger.info(f"  Users: {stats['unique_users']}, Items: {stats['unique_items']}")

        return interactions_df

    def _step3_train(self, interactions_df):
        """
        Step 3: ALSモデルを学習

        Optunaが有効な場合はハイパーパラメータ最適化を行う。
        モデルをファイルに保存する。

        Args:
            interactions_df: インタラクションDataFrame

        Returns:
            tuple: (学習済みALSTrainer, 使用したハイパーパラメータ)
        """
        logger.info("[Step 3/5] Training ALS model...")

        best_params = {}

        # Optuna最適化（有効時のみ）
        if self.settings.optuna.enabled:
            logger.info("  Running Optuna hyperparameter optimization...")
            parquet_io = ParquetIO(self.settings.processed_dir)
            events_df = parquet_io.read("events.parquet")

            optimizer = HyperparameterOptimizer(
                self.settings.optuna,
                self.settings.model,
                self.settings.evaluation,
            )
            best_params = optimizer.optimize(interactions_df, events_df)
            logger.info(f"  Best params: {best_params}")

        # モデルを学習
        trainer = ALSTrainer(self.settings.model)
        trainer.fit(
            interactions_df,
            factors=best_params.get("factors"),
            regularization=best_params.get("regularization"),
            iterations=best_params.get("iterations"),
        )

        # モデルを日付付きで保存
        model_path = (
            self.settings.models_dir
            / f"als_model_{self.start_time.strftime('%Y%m%d_%H%M%S')}.pkl"
        )
        trainer.save(model_path)

        # 最新モデルとしても保存（上書き）
        trainer.save(self.settings.models_dir / "als_model_latest.pkl")

        logger.info(f"  Model trained: {trainer.n_users} users, {trainer.n_items} items")

        return trainer, best_params

    def _step4_evaluate(self, interactions_df, events_df, best_params=None):
        """
        Step 4: モデルを評価

        Last Purchase Holdout評価を3回実施し、
        MRR@20の平均を算出する。
        結果は履歴ファイルに保存される。

        Args:
            interactions_df: インタラクションDataFrame
            events_df: イベントDataFrame（購入履歴を含む）
            best_params: 使用したハイパーパラメータ

        Returns:
            評価結果の辞書
        """
        logger.info("[Step 4/5] Evaluating model...")

        evaluator = Evaluator(self.settings.evaluation, self.settings.model)
        results = evaluator.evaluate(interactions_df, events_df)

        # 結果をログ出力
        logger.info(
            f"  MRR@{self.settings.evaluation.k}: "
            f"{results['mrr_mean']:.4f} (+/- {results['mrr_std']:.4f})"
        )
        logger.info(
            f"  Hit Rate@{self.settings.evaluation.k}: "
            f"{results['hit_rate_mean']:.4f}"
        )

        # 閾値チェック
        if not evaluator.check_threshold(results["mrr_mean"]):
            logger.warning("  Model performance below threshold!")

        # ========================================
        # 評価履歴に保存
        # ========================================
        history = EvaluationHistory(self.settings.data_dir / "evaluation_history.json")

        # ハイパーパラメータ
        hyperparams = {
            "factors": (best_params or {}).get("factors", self.settings.model.factors),
            "regularization": (best_params or {}).get(
                "regularization", self.settings.model.regularization
            ),
            "iterations": (best_params or {}).get(
                "iterations", self.settings.model.iterations
            ),
        }

        # データ統計
        data_stats = {
            "n_users": interactions_df["user_id"].nunique(),
            "n_items": interactions_df["item_id"].nunique(),
            "n_interactions": len(interactions_df),
        }

        # 前回との比較
        comparison = history.compare_with_previous(results)
        if comparison["previous"]:
            diff = comparison["mrr_diff"]
            symbol = "+" if diff >= 0 else ""
            logger.info(f"  vs Previous: {symbol}{diff:.4f} MRR")

        # 履歴に追加
        history.add_entry(
            eval_results=results,
            hyperparams=hyperparams,
            data_stats=data_stats,
            optuna_enabled=self.settings.optuna.enabled,
        )

        return results

    def _step5_deploy(self, trainer, eval_results, best_params):
        """
        Step 5: 推薦結果をRedisにデプロイ

        全ユーザーの推薦を生成し、
        TTL付きでRedisに保存する。

        Args:
            trainer: 学習済みALSTrainer
            eval_results: 評価結果
            best_params: 使用したハイパーパラメータ
        """
        logger.info("[Step 5/5] Deploying to Redis...")

        # 全ユーザーの推薦を生成
        recommendations = trainer.recommend_all(n=self.settings.model.top_k)

        # メタデータを準備
        metadata = {
            "trained_at": self.start_time.isoformat(),
            "mrr_at_20": eval_results["mrr_mean"],
            "mrr_std": eval_results["mrr_std"],
            "hit_rate_at_20": eval_results["hit_rate_mean"],
            "n_users": trainer.n_users,
            "n_items": trainer.n_items,
            "factors": best_params.get("factors", self.settings.model.factors),
            "regularization": best_params.get(
                "regularization", self.settings.model.regularization
            ),
            "iterations": best_params.get("iterations", self.settings.model.iterations),
        }

        # Redisに保存
        with RedisRecommendationStore(self.settings.redis) as redis_store:
            count = redis_store.store_recommendations(recommendations, metadata)
            logger.info(f"  Deployed recommendations for {count} users")


def main():
    """
    パイプラインのエントリーポイント

    コマンドライン引数:
        --skip-extraction: MySQLからの抽出をスキップ
        --skip-deploy: Redisへのデプロイをスキップ
    """
    import argparse

    parser = argparse.ArgumentParser(description="Daily recommendation pipeline")
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip MySQL extraction, use existing events.parquet",
    )
    parser.add_argument(
        "--skip-deploy",
        action="store_true",
        help="Skip deploy to Redis (run Extract to Evaluate only)",
    )
    args = parser.parse_args()

    # パイプラインを実行
    settings = Settings()
    pipeline = DailyPipeline(settings)
    success = pipeline.run(
        skip_extraction=args.skip_extraction,
        skip_deploy=args.skip_deploy,
    )

    # 終了コードを設定
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
