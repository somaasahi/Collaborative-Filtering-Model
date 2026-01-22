"""
評価履歴管理モジュール

モデル評価結果の履歴を保存・比較するための機能を提供。
各評価実行の結果をJSONファイルに記録し、後から比較できるようにする。

=== 保存される情報 ===
- 評価日時
- MRR@K、Hit Rate@K（平均・標準偏差）
- ハイパーパラメータ（factors, regularization, iterations）
- データ統計（ユーザー数、アイテム数、インタラクション数）
- Optuna使用有無

=== 使用例 ===
# 履歴の保存
history = EvaluationHistory("data/evaluation_history.json")
history.add_entry(eval_results, hyperparams, data_stats)

# 履歴の読み込みと比較
all_entries = history.load_all()
history.print_summary(n=10)  # 直近10件を表示
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class EvaluationHistory:
    """
    評価履歴管理クラス

    評価結果をJSONファイルに追記保存し、
    過去の結果と比較できるようにする。

    Attributes:
        history_path: 履歴ファイルのパス

    使用例:
        history = EvaluationHistory(Path("data/evaluation_history.json"))
        history.add_entry(
            eval_results={"mrr_mean": 0.15, "mrr_std": 0.01, ...},
            hyperparams={"factors": 64, "regularization": 0.01, ...},
            data_stats={"n_users": 5000, "n_items": 3000, ...}
        )
    """

    def __init__(self, history_path: Path | str) -> None:
        """
        EvaluationHistoryを初期化

        Args:
            history_path: 履歴JSONファイルのパス
        """
        self.history_path = Path(history_path)
        # 親ディレクトリがなければ作成
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

    def add_entry(
        self,
        eval_results: dict[str, float],
        hyperparams: dict[str, Any] | None = None,
        data_stats: dict[str, Any] | None = None,
        optuna_enabled: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        """
        評価結果を履歴に追加

        Args:
            eval_results: 評価結果
                - mrr_mean: MRR@Kの平均
                - mrr_std: MRR@Kの標準偏差
                - hit_rate_mean: Hit Rate@Kの平均
                - hit_rate_std: Hit Rate@Kの標準偏差
                - n_evaluated: 評価ユーザー数
            hyperparams: ハイパーパラメータ
                - factors: 潜在因子数
                - regularization: 正則化パラメータ
                - iterations: 反復回数
            data_stats: データ統計
                - n_users: ユーザー数
                - n_items: アイテム数
                - n_interactions: インタラクション数
            optuna_enabled: Optuna最適化が有効だったか
            note: 備考（任意）

        Returns:
            追加したエントリ
        """
        # 新しいエントリを作成
        entry = {
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "mrr_mean": eval_results.get("mrr_mean", 0.0),
                "mrr_std": eval_results.get("mrr_std", 0.0),
                "hit_rate_mean": eval_results.get("hit_rate_mean", 0.0),
                "hit_rate_std": eval_results.get("hit_rate_std", 0.0),
                "n_evaluated": eval_results.get("n_evaluated", 0),
            },
            "hyperparams": hyperparams or {},
            "data_stats": data_stats or {},
            "optuna_enabled": optuna_enabled,
            "note": note,
        }

        # 既存の履歴を読み込み
        history = self._load_history()

        # エントリを追加
        history.append(entry)

        # ファイルに保存
        self._save_history(history)

        logger.info(f"Evaluation result saved to {self.history_path}")

        return entry

    def load_all(self) -> list[dict[str, Any]]:
        """
        全履歴を読み込み

        Returns:
            履歴エントリのリスト（時系列順）
        """
        return self._load_history()

    def load_recent(self, n: int = 10) -> list[dict[str, Any]]:
        """
        直近N件の履歴を取得

        Args:
            n: 取得件数

        Returns:
            直近N件の履歴エントリ
        """
        history = self._load_history()
        return history[-n:] if len(history) >= n else history

    def get_best(self, metric: str = "mrr_mean") -> dict[str, Any] | None:
        """
        指定メトリクスで最良の結果を取得

        Args:
            metric: 比較するメトリクス名

        Returns:
            最良のエントリ。履歴がない場合はNone
        """
        history = self._load_history()

        if not history:
            return None

        return max(history, key=lambda x: x["metrics"].get(metric, 0))

    def compare_with_previous(
        self, current_results: dict[str, float]
    ) -> dict[str, Any]:
        """
        現在の結果と前回を比較

        Args:
            current_results: 今回の評価結果

        Returns:
            比較結果
                - previous: 前回の結果（ない場合はNone）
                - mrr_diff: MRRの差分
                - improved: 改善したかどうか
        """
        history = self._load_history()

        if not history:
            return {
                "previous": None,
                "mrr_diff": 0.0,
                "improved": True,
            }

        previous = history[-1]
        prev_mrr = previous["metrics"].get("mrr_mean", 0.0)
        curr_mrr = current_results.get("mrr_mean", 0.0)

        return {
            "previous": previous,
            "mrr_diff": curr_mrr - prev_mrr,
            "improved": curr_mrr >= prev_mrr,
        }

    def print_summary(self, n: int = 10) -> None:
        """
        履歴のサマリーを表示

        Args:
            n: 表示件数
        """
        history = self.load_recent(n)

        if not history:
            print("No evaluation history found.")
            return

        print("\n" + "=" * 80)
        print("Evaluation History (Recent {})".format(len(history)))
        print("=" * 80)
        print(
            f"{'Date':<20} {'MRR@20':<12} {'Hit Rate':<12} "
            f"{'Factors':<8} {'Users':<10} {'Optuna':<8}"
        )
        print("-" * 80)

        for entry in history:
            timestamp = entry["timestamp"][:19].replace("T", " ")
            metrics = entry["metrics"]
            params = entry["hyperparams"]
            stats = entry["data_stats"]

            mrr = f"{metrics['mrr_mean']:.4f}"
            if metrics.get("mrr_std", 0) > 0:
                mrr += f" (±{metrics['mrr_std']:.3f})"

            hr = f"{metrics['hit_rate_mean']:.4f}"
            factors = str(params.get("factors", "-"))
            users = str(stats.get("n_users", "-"))
            optuna = "Yes" if entry.get("optuna_enabled") else "No"

            print(f"{timestamp:<20} {mrr:<12} {hr:<12} {factors:<8} {users:<10} {optuna:<8}")

        print("=" * 80)

        # 最良結果を表示
        best = self.get_best()
        if best:
            print(
                f"\nBest MRR: {best['metrics']['mrr_mean']:.4f} "
                f"({best['timestamp'][:10]})"
            )

    def export_csv(self, output_path: Path | str) -> None:
        """
        履歴をCSVにエクスポート

        Args:
            output_path: 出力CSVファイルのパス
        """
        import csv

        history = self._load_history()

        if not history:
            logger.warning("No history to export")
            return

        output_path = Path(output_path)

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # ヘッダー
            writer.writerow([
                "timestamp",
                "mrr_mean",
                "mrr_std",
                "hit_rate_mean",
                "hit_rate_std",
                "n_evaluated",
                "factors",
                "regularization",
                "iterations",
                "n_users",
                "n_items",
                "n_interactions",
                "optuna_enabled",
                "note",
            ])

            # データ行
            for entry in history:
                metrics = entry["metrics"]
                params = entry["hyperparams"]
                stats = entry["data_stats"]

                writer.writerow([
                    entry["timestamp"],
                    metrics.get("mrr_mean", ""),
                    metrics.get("mrr_std", ""),
                    metrics.get("hit_rate_mean", ""),
                    metrics.get("hit_rate_std", ""),
                    metrics.get("n_evaluated", ""),
                    params.get("factors", ""),
                    params.get("regularization", ""),
                    params.get("iterations", ""),
                    stats.get("n_users", ""),
                    stats.get("n_items", ""),
                    stats.get("n_interactions", ""),
                    entry.get("optuna_enabled", False),
                    entry.get("note", ""),
                ])

        logger.info(f"Exported {len(history)} entries to {output_path}")

    def _load_history(self) -> list[dict[str, Any]]:
        """
        履歴ファイルを読み込み

        Returns:
            履歴エントリのリスト
        """
        if not self.history_path.exists():
            return []

        try:
            with open(self.history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load history: {e}")
            return []

    def _save_history(self, history: list[dict[str, Any]]) -> None:
        """
        履歴をファイルに保存

        Args:
            history: 保存する履歴リスト
        """
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
