"""
モデル評価モジュール

推薦モデルの性能をMRR@Kで評価する。
Last Purchase Holdout評価を複数回実施し、平均と標準偏差を算出。

=== 評価戦略: Last Purchase Holdout ===
1. 各ユーザーの最後の購入をテストデータとしてホールドアウト
2. 残りのデータでモデルを学習
3. ホールドアウトしたアイテムが推薦Top-Kに含まれるかを評価
4. MRR@KとHit Rate@Kを計算

=== 複数回評価 ===
評価の安定性を確保するため、異なるランダムシードで複数回実施し平均を取る。
- デフォルトは3回評価（n_splits=3）
- 各回でランダムシードを変えることでバリエーションを確認

=== 評価対象 ===
- 購入履歴のあるユーザーのみが評価対象
- 学習データに存在しないユーザーはスキップ

データフロー:
    interactions.parquet + events.parquet
    -> Evaluator.evaluate()
    -> {mrr_mean, mrr_std, hit_rate_mean, hit_rate_std}
"""
import logging
from typing import Any, Callable

import numpy as np
import pandas as pd

from config.settings import EvaluationSettings, ModelSettings
from src.model.als_trainer import ALSTrainer
from src.evaluation.splitter import LastPurchaseHoldoutSplitter
from src.evaluation.metrics import calculate_mrr, calculate_hit_rate

logger = logging.getLogger(__name__)


class Evaluator:
    """
    推薦モデル評価クラス

    MRR@KとHit Rate@Kを使用してモデルを評価。
    Last Purchase Holdout戦略で複数回評価を実施。

    Attributes:
        eval_settings: 評価設定（K値、n_splits、閾値）
        model_settings: モデル設定
        splitter: データ分割器

    使用例:
        evaluator = Evaluator(eval_settings, model_settings)
        results = evaluator.evaluate(interactions, events)
        print(f"MRR@20: {results['mrr_mean']:.4f}")
    """

    def __init__(
        self,
        evaluation_settings: EvaluationSettings | None = None,
        model_settings: ModelSettings | None = None,
    ) -> None:
        """
        Evaluatorを初期化

        Args:
            evaluation_settings: 評価設定
                - k: 評価対象のTop-K（デフォルト: 20）
                - n_splits: 評価回数（デフォルト: 3）
                - min_mrr: 最低MRR閾値
            model_settings: モデル学習用設定
        """
        if evaluation_settings is None:
            evaluation_settings = EvaluationSettings()
        if model_settings is None:
            model_settings = ModelSettings()

        self.eval_settings = evaluation_settings
        self.model_settings = model_settings
        # Last Purchase Holdout分割器を初期化
        # min_item_purchases: コールドアイテム問題を回避するため、
        # 指定回数以上購入されたアイテムのみを評価対象にする
        self.splitter = LastPurchaseHoldoutSplitter(
            min_item_purchases=evaluation_settings.min_item_purchases
        )

    def evaluate(
        self,
        interactions: pd.DataFrame,
        events: pd.DataFrame,
        trainer_factory: Callable[[], ALSTrainer] | None = None,
    ) -> dict[str, float]:
        """
        モデルを複数回評価

        処理フロー:
            1. n_splits回のループ
            2. 各回でデータを分割
            3. モデルを学習
            4. MRR@KとHit Rate@Kを計算
            5. 平均と標準偏差を算出

        Args:
            interactions: インタラクションDataFrame
                         columns: [user_id, item_id, score]
            events: イベントDataFrame（購入履歴を含む）
            trainer_factory: ALSTrainerを生成するファクトリ関数
                           Noneの場合はデフォルト設定で作成

        Returns:
            評価結果の辞書:
                - mrr_mean: MRR@Kの平均
                - mrr_std: MRR@Kの標準偏差
                - hit_rate_mean: Hit Rate@Kの平均
                - hit_rate_std: Hit Rate@Kの標準偏差
                - n_evaluated: 評価ユーザー数（平均）
        """
        # トレーナーのファクトリ関数（デフォルト）
        if trainer_factory is None:
            trainer_factory = lambda: ALSTrainer(self.model_settings)

        # 各評価回の結果を格納
        mrr_scores = []
        hit_rates = []
        n_evaluated_list = []

        # ========================================
        # n_splits回の評価を実施
        # ========================================
        for split_idx in range(self.eval_settings.n_splits):
            logger.info(
                f"Evaluation split {split_idx + 1}/{self.eval_settings.n_splits}"
            )

            # ========================================
            # データを分割
            # ========================================
            # random_stateを変えることで異なる分割を得る
            train_interactions, test_data = self.splitter.split(
                interactions, events, random_state=split_idx
            )

            if not test_data:
                logger.warning(f"No test data for split {split_idx}")
                continue

            # ========================================
            # モデルを学習
            # ========================================
            trainer = trainer_factory()
            trainer.fit(train_interactions)

            # ========================================
            # 評価を実施
            # ========================================
            split_mrr, split_hr, n_eval = self._evaluate_split(
                trainer, test_data
            )

            mrr_scores.append(split_mrr)
            hit_rates.append(split_hr)
            n_evaluated_list.append(n_eval)

            logger.info(
                f"Split {split_idx + 1}: "
                f"MRR@{self.eval_settings.k}={split_mrr:.4f}, "
                f"HR@{self.eval_settings.k}={split_hr:.4f}, "
                f"n_users={n_eval}"
            )

        # ========================================
        # 結果がない場合のエラーハンドリング
        # ========================================
        if not mrr_scores:
            logger.error("No valid evaluation splits")
            return {
                "mrr_mean": 0.0,
                "mrr_std": 0.0,
                "hit_rate_mean": 0.0,
                "hit_rate_std": 0.0,
                "n_evaluated": 0,
            }

        # ========================================
        # 平均と標準偏差を計算
        # ========================================
        results = {
            "mrr_mean": float(np.mean(mrr_scores)),
            "mrr_std": float(np.std(mrr_scores)),
            "hit_rate_mean": float(np.mean(hit_rates)),
            "hit_rate_std": float(np.std(hit_rates)),
            "n_evaluated": int(np.mean(n_evaluated_list)),
        }

        logger.info(
            f"Final results: "
            f"MRR@{self.eval_settings.k}={results['mrr_mean']:.4f} "
            f"(+/- {results['mrr_std']:.4f})"
        )

        return results

    def _evaluate_split(
        self,
        trainer: ALSTrainer,
        test_data: list[tuple[Any, Any]],
    ) -> tuple[float, float, int]:
        """
        単一分割の評価を実施

        Args:
            trainer: 学習済みALSTrainer
            test_data: [(user_id, true_item_id), ...] テストペアのリスト

        Returns:
            tuple: (mean_mrr, mean_hit_rate, n_evaluated)
        """
        mrr_scores = []
        hit_rates = []

        for user_id, true_item_id in test_data:
            # ========================================
            # 学習データに存在しないユーザーはスキップ
            # ========================================
            if user_id not in trainer.user_mapping:
                continue

            # ========================================
            # 推薦を生成
            # ========================================
            # filter_already_liked=False: テストアイテムが学習データから
            # 除去されているため、フィルタリングは不要
            recommendations = trainer.recommend(
                user_id,
                n=self.eval_settings.k,
                filter_already_liked=False,
            )

            if not recommendations:
                continue

            # 推薦リストからアイテムIDのみを抽出
            predicted_items = [item_id for item_id, _ in recommendations]

            # ========================================
            # メトリクスを計算
            # ========================================
            mrr = calculate_mrr(true_item_id, predicted_items, k=self.eval_settings.k)
            hr = calculate_hit_rate(true_item_id, predicted_items, k=self.eval_settings.k)

            mrr_scores.append(mrr)
            hit_rates.append(hr)

        n_evaluated = len(mrr_scores)

        # 評価ユーザーがいない場合
        if n_evaluated == 0:
            return 0.0, 0.0, 0

        return (
            float(np.mean(mrr_scores)),
            float(np.mean(hit_rates)),
            n_evaluated,
        )

    def evaluate_single(
        self,
        trainer: ALSTrainer,
        interactions: pd.DataFrame,
        events: pd.DataFrame,
    ) -> float:
        """
        学習済みモデルを単一評価（Optuna用）

        既に学習済みのモデルを評価。
        Optunaの目的関数として使用。

        Args:
            trainer: 学習済みALSTrainer
            interactions: インタラクションDataFrame
            events: イベントDataFrame

        Returns:
            MRR@K値
        """
        # random_state=0 で固定（比較可能にするため）
        _, test_data = self.splitter.split(interactions, events, random_state=0)

        if not test_data:
            return 0.0

        mrr, _, _ = self._evaluate_split(trainer, test_data)
        return mrr

    def check_threshold(self, mrr: float) -> bool:
        """
        MRRが閾値を満たすかチェック

        モデルの品質が最低限の基準を満たしているか確認。
        閾値を下回る場合は警告をログに出力。

        Args:
            mrr: チェックするMRR値

        Returns:
            True: MRR >= 閾値
            False: MRR < 閾値
        """
        meets_threshold = mrr >= self.eval_settings.min_mrr

        if not meets_threshold:
            logger.warning(
                f"MRR {mrr:.4f} is below threshold {self.eval_settings.min_mrr}"
            )

        return meets_threshold
