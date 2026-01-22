"""
Optunaハイパーパラメータ最適化モジュール

ALSモデルのハイパーパラメータをOptunaで自動最適化する。
MRR@Kを目的関数として、最適なパラメータ組み合わせを探索。

=== 最適化対象パラメータ ===
- factors: 潜在因子数（16-256、ステップ16）
  表現力に影響。大きすぎると過学習のリスク
- regularization: L2正則化（1e-4 - 1.0、対数スケール）
  過学習を防ぐペナルティ項
- iterations: 反復回数（10-50）
  収束に必要な回数

=== 最適化アルゴリズム ===
- TPESampler: Tree-structured Parzen Estimator
  ベイズ最適化の一種で、探索効率が高い
- MedianPruner: 中央値より悪い試行を早期終了

=== 使用例 ===
optimizer = HyperparameterOptimizer(optuna_settings)
best_params = optimizer.optimize(interactions_df, events_df)
# best_params = {"factors": 128, "regularization": 0.01, "iterations": 30}

データフロー:
    interactions.parquet + events.parquet
    -> HyperparameterOptimizer
    -> 最適パラメータ
    -> ALSTrainer.fit()
"""
import logging

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import pandas as pd

from config.settings import OptunaSettings, ModelSettings, EvaluationSettings
from src.model.als_trainer import ALSTrainer
from src.evaluation.evaluator import Evaluator

logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    """
    Optunaを使用したハイパーパラメータ最適化クラス

    ALSモデルの最適なハイパーパラメータを探索。
    MRR@Kを目的関数として最大化を行う。

    Attributes:
        optuna_settings: Optuna設定（試行回数、タイムアウト等）
        model_settings: モデル設定（ベースパラメータ）
        eval_settings: 評価設定（MRR@K）
        PARAM_RANGES: パラメータの探索範囲

    使用例:
        optimizer = HyperparameterOptimizer(settings)
        best_params = optimizer.optimize(interactions, events)
    """

    # ========================================
    # パラメータ探索範囲の定義
    # ========================================
    PARAM_RANGES = {
        # factors: (最小値, 最大値, ステップ)
        # 潜在因子の次元数。16の倍数が効率的
        "factors": (16, 256, 16),

        # regularization: (最小値, 最大値) - 対数スケールで探索
        # 正則化パラメータ。小さいと過学習、大きいと未学習
        "regularization": (1e-4, 1.0),

        # iterations: (最小値, 最大値)
        # 最適化の反復回数。多いほど収束するが時間がかかる
        "iterations": (10, 50),
    }

    def __init__(
        self,
        optuna_settings: OptunaSettings | None = None,
        model_settings: ModelSettings | None = None,
        evaluation_settings: EvaluationSettings | None = None,
    ) -> None:
        """
        HyperparameterOptimizerを初期化

        Args:
            optuna_settings: Optuna設定（試行回数、タイムアウト）
            model_settings: モデルのベース設定
            evaluation_settings: 評価設定（K値、閾値）
        """
        if optuna_settings is None:
            optuna_settings = OptunaSettings()
        if model_settings is None:
            model_settings = ModelSettings()
        if evaluation_settings is None:
            evaluation_settings = EvaluationSettings()

        self.optuna_settings = optuna_settings
        self.model_settings = model_settings
        self.eval_settings = evaluation_settings

    def optimize(
        self,
        interactions: pd.DataFrame,
        events: pd.DataFrame,
    ) -> dict:
        """
        ハイパーパラメータ最適化を実行

        処理フロー:
            1. Evaluatorを初期化（目的関数の評価用）
            2. Studyを作成（TPESampler + MedianPruner）
            3. 指定回数の試行を実行
            4. 最良のパラメータを返す

        Args:
            interactions: 学習用インタラクションDataFrame
            events: 評価用イベントDataFrame

        Returns:
            最適パラメータの辞書:
                - factors: int（最適な潜在因子数）
                - regularization: float（最適な正則化値）
                - iterations: int（最適な反復回数）
                - best_mrr: float（達成したMRR）
        """
        # 評価器を初期化（MRR@Kを計算）
        evaluator = Evaluator(self.eval_settings, self.model_settings)

        def objective(trial: optuna.Trial) -> float:
            """
            目的関数: モデルを学習してMRR@Kを返す

            Args:
                trial: Optunaの試行オブジェクト

            Returns:
                MRR@Kスコア（最大化対象）
            """
            # ========================================
            # パラメータのサンプリング
            # ========================================
            # factors: 16-256の範囲で16刻み
            factors = trial.suggest_int(
                "factors",
                self.PARAM_RANGES["factors"][0],
                self.PARAM_RANGES["factors"][1],
                step=self.PARAM_RANGES["factors"][2],
            )

            # regularization: 1e-4 - 1.0の範囲で対数スケール
            # 対数スケールにより、小さい値の探索を重点的に行う
            regularization = trial.suggest_float(
                "regularization",
                self.PARAM_RANGES["regularization"][0],
                self.PARAM_RANGES["regularization"][1],
                log=True,  # 対数スケール
            )

            # iterations: 10-50の範囲
            iterations = trial.suggest_int(
                "iterations",
                self.PARAM_RANGES["iterations"][0],
                self.PARAM_RANGES["iterations"][1],
            )

            # ========================================
            # モデルの学習
            # ========================================
            trainer = ALSTrainer(self.model_settings)
            trainer.fit(
                interactions,
                factors=factors,
                regularization=regularization,
                iterations=iterations,
            )

            # ========================================
            # 評価（MRR@Kを計算）
            # ========================================
            mrr = evaluator.evaluate_single(trainer, interactions, events)

            return mrr

        # ========================================
        # Studyの作成
        # ========================================
        study = optuna.create_study(
            # 最大化（MRRは高いほど良い）
            direction="maximize",
            # TPESampler: ベイズ最適化の一種
            # 過去の結果から有望な領域を推定
            sampler=TPESampler(seed=42),
            # MedianPruner: 中央値より悪い試行を早期終了
            # n_startup_trials: 最初の5試行はプルーニングしない
            # n_warmup_steps: 各試行の最初の10ステップはプルーニングしない
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        )

        # Optunaのログレベルを下げる（大量のログを抑制）
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        logger.info(
            f"Starting Optuna optimization: "
            f"n_trials={self.optuna_settings.n_trials}, "
            f"timeout={self.optuna_settings.timeout}s"
        )

        # ========================================
        # 最適化の実行
        # ========================================
        study.optimize(
            objective,
            n_trials=self.optuna_settings.n_trials,  # 試行回数
            timeout=self.optuna_settings.timeout,      # タイムアウト（秒）
            show_progress_bar=True,                    # 進捗バーを表示
        )

        # ========================================
        # 結果の取得
        # ========================================
        best_params = {
            "factors": study.best_params["factors"],
            "regularization": study.best_params["regularization"],
            "iterations": study.best_params["iterations"],
            "best_mrr": study.best_value,
        }

        logger.info(f"Optimization complete. Best MRR: {study.best_value:.4f}")
        logger.info(f"Best parameters: {study.best_params}")

        return best_params

    def get_optimization_history(
        self,
        study: optuna.Study,
    ) -> pd.DataFrame:
        """
        最適化履歴をDataFrameとして取得

        各試行のパラメータとMRRを表形式で取得。
        最適化プロセスの分析やデバッグに使用。

        Args:
            study: 完了したOptunaのStudy

        Returns:
            試行履歴のDataFrame:
                columns: [trial, mrr, factors, regularization, iterations]
        """
        trials_data = []
        for trial in study.trials:
            # 完了した試行のみ
            if trial.state == optuna.trial.TrialState.COMPLETE:
                data = {
                    "trial": trial.number,
                    "mrr": trial.value,
                    **trial.params,  # パラメータを展開
                }
                trials_data.append(data)

        return pd.DataFrame(trials_data)


def quick_optimize(
    interactions: pd.DataFrame,
    events: pd.DataFrame,
    n_trials: int = 20,
) -> dict:
    """
    簡易最適化関数

    少ない試行回数で素早くパラメータを最適化。
    開発時やテスト時に使用。

    Args:
        interactions: インタラクションDataFrame
        events: イベントDataFrame
        n_trials: 試行回数（デフォルト: 20）

    Returns:
        最適パラメータの辞書

    使用例:
        params = quick_optimize(interactions, events, n_trials=10)
    """
    settings = OptunaSettings(n_trials=n_trials, timeout=1800)
    optimizer = HyperparameterOptimizer(settings)
    return optimizer.optimize(interactions, events)
