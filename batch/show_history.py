"""
評価履歴表示スクリプト

過去の評価結果を表示・比較するためのユーティリティ。

=== 使用方法 ===
# 直近10件を表示
python -m batch.show_history

# 直近N件を表示
python -m batch.show_history -n 20

# CSVにエクスポート
python -m batch.show_history --export evaluation_results.csv

# 最良結果を表示
python -m batch.show_history --best
"""
import argparse
from pathlib import Path

from config.settings import Settings
from src.evaluation.history import EvaluationHistory


def main():
    parser = argparse.ArgumentParser(description="Show evaluation history")
    parser.add_argument(
        "-n",
        type=int,
        default=10,
        help="Number of recent entries to show (default: 10)",
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export history to CSV file",
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="Show best result only",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON",
    )
    args = parser.parse_args()

    settings = Settings()
    history = EvaluationHistory(settings.data_dir / "evaluation_history.json")

    # CSVエクスポート
    if args.export:
        history.export_csv(Path(args.export))
        print(f"Exported to {args.export}")
        return

    # 最良結果のみ
    if args.best:
        best = history.get_best()
        if best:
            print("\nBest Evaluation Result:")
            print(f"  Date: {best['timestamp']}")
            print(f"  MRR@20: {best['metrics']['mrr_mean']:.4f}")
            print(f"  Hit Rate: {best['metrics']['hit_rate_mean']:.4f}")
            print(f"  Factors: {best['hyperparams'].get('factors', '-')}")
        else:
            print("No evaluation history found.")
        return

    # JSON出力
    if args.json:
        import json
        entries = history.load_recent(args.n)
        print(json.dumps(entries, indent=2, ensure_ascii=False))
        return

    # サマリー表示
    history.print_summary(n=args.n)


if __name__ == "__main__":
    main()
