"""
推薦システム評価メトリクスモジュール

推薦システムの性能を評価するための各種メトリクスを提供する。
主にランキング品質を測定するメトリクスを実装。

=== 主要メトリクス ===

1. MRR@K (Mean Reciprocal Rank)
   - 正解アイテムの順位の逆数
   - 最初の正解がどれだけ上位にあるかを測定
   - 単一の正解アイテムがある場合に使用

2. Hit Rate@K
   - 上位K件に正解が含まれるかどうか
   - 0か1のバイナリ指標

3. NDCG@K (Normalized Discounted Cumulative Gain)
   - 上位ほど重要視する順位付け指標
   - 複数の正解アイテムがある場合に使用

4. Precision@K
   - 上位K件中の正解の割合

5. Recall@K
   - 全正解中、上位K件に含まれる割合

=== 本システムでの使用 ===
- メイン指標: MRR@20（単一の購入を予測）
- サブ指標: Hit Rate@20（正解が含まれるか）
"""
from typing import Any


def calculate_mrr(
    true_item: Any,
    predicted_items: list[Any],
    k: int = 20,
) -> float:
    """
    MRR (Mean Reciprocal Rank) を計算

    正解アイテムが推薦リストの何位に出現するかを測定。
    出現順位の逆数を返す（1位なら1.0、2位なら0.5、3位なら0.33...）。

    計算式:
        MRR = 1 / rank  (if rank <= k)
        MRR = 0         (if not found in top-k)

    Args:
        true_item: 正解アイテム（Ground Truth）
        predicted_items: 推薦リスト（スコア降順）
        k: 評価対象の上位件数

    Returns:
        Reciprocal Rank（0.0 - 1.0）
        - 1位に正解: 1.0
        - 2位に正解: 0.5
        - K位に正解: 1/K
        - 上位K件に正解なし: 0.0

    使用例:
        mrr = calculate_mrr(
            true_item=123,
            predicted_items=[456, 123, 789],
            k=20
        )
        # -> 0.5 (2位に正解)
    """
    # 上位K件に限定
    top_k = predicted_items[:k]

    try:
        # 正解アイテムの順位を取得（0-indexed -> 1-indexed）
        rank = top_k.index(true_item) + 1
        return 1.0 / rank
    except ValueError:
        # 正解が上位K件に含まれない場合
        return 0.0


def calculate_hit_rate(
    true_item: Any,
    predicted_items: list[Any],
    k: int = 20,
) -> float:
    """
    Hit Rate @ K を計算

    上位K件に正解アイテムが含まれているかどうかを判定。
    バイナリ指標（0か1）。

    Args:
        true_item: 正解アイテム
        predicted_items: 推薦リスト
        k: 評価対象の上位件数

    Returns:
        1.0: 上位K件に正解が含まれる
        0.0: 上位K件に正解が含まれない

    使用例:
        hr = calculate_hit_rate(123, [456, 123, 789], k=20)
        # -> 1.0 (正解が含まれる)
    """
    return 1.0 if true_item in predicted_items[:k] else 0.0


def calculate_ndcg(
    true_items: list[Any],
    predicted_items: list[Any],
    k: int = 20,
) -> float:
    """
    NDCG (Normalized Discounted Cumulative Gain) @ K を計算

    複数の正解アイテムがある場合に使用。
    上位ほど重要視する重み付けを行う。

    計算式:
        DCG = Σ (rel_i / log2(i + 2))  for i in range(k)
        IDCG = 理想的なDCG（全正解が上位にある場合）
        NDCG = DCG / IDCG

    Args:
        true_items: 正解アイテムのリスト
        predicted_items: 推薦リスト
        k: 評価対象の上位件数

    Returns:
        NDCG値（0.0 - 1.0）
        1.0に近いほど、正解が上位に集中している

    使用例:
        ndcg = calculate_ndcg(
            true_items=[123, 456],
            predicted_items=[123, 789, 456],
            k=20
        )
    """
    import math

    top_k = predicted_items[:k]
    true_set = set(true_items)

    # ========================================
    # DCG (Discounted Cumulative Gain) の計算
    # ========================================
    # 位置 i での重みは 1/log2(i+2)
    # i=0 (1位): 1/log2(2) = 1.0
    # i=1 (2位): 1/log2(3) ≈ 0.63
    # i=2 (3位): 1/log2(4) = 0.5
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in true_set:
            # +2 は 1-indexed かつ log2(1)=0 を避けるため
            dcg += 1.0 / math.log2(i + 2)

    # ========================================
    # IDCG (Ideal DCG) の計算
    # ========================================
    # 理想的には全ての正解が上位に並ぶ
    n_relevant = min(len(true_items), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_relevant))

    # 正解がない場合は0
    if idcg == 0:
        return 0.0

    return dcg / idcg


def calculate_precision_at_k(
    true_items: list[Any],
    predicted_items: list[Any],
    k: int = 20,
) -> float:
    """
    Precision @ K を計算

    上位K件中の正解アイテムの割合。

    計算式:
        Precision@K = (上位K件中の正解数) / K

    Args:
        true_items: 正解アイテムのリスト
        predicted_items: 推薦リスト
        k: 評価対象の上位件数

    Returns:
        Precision値（0.0 - 1.0）

    使用例:
        precision = calculate_precision_at_k(
            true_items=[123, 456],
            predicted_items=[123, 789, 456],  # 上位3件中2件が正解
            k=3
        )
        # -> 0.67 (2/3)
    """
    top_k = predicted_items[:k]
    true_set = set(true_items)

    # 上位K件中の正解数をカウント
    n_relevant = sum(1 for item in top_k if item in true_set)
    return n_relevant / k if k > 0 else 0.0


def calculate_recall_at_k(
    true_items: list[Any],
    predicted_items: list[Any],
    k: int = 20,
) -> float:
    """
    Recall @ K を計算

    全正解中、上位K件に含まれる割合。

    計算式:
        Recall@K = (上位K件中の正解数) / (全正解数)

    Args:
        true_items: 正解アイテムのリスト
        predicted_items: 推薦リスト
        k: 評価対象の上位件数

    Returns:
        Recall値（0.0 - 1.0）

    使用例:
        recall = calculate_recall_at_k(
            true_items=[123, 456, 789, 101],  # 4件の正解
            predicted_items=[123, 456, 999],  # 上位3件中2件が正解
            k=3
        )
        # -> 0.5 (2/4)
    """
    if not true_items:
        return 0.0

    top_k = predicted_items[:k]
    true_set = set(true_items)

    # 上位K件中の正解数をカウント
    n_relevant = sum(1 for item in top_k if item in true_set)
    return n_relevant / len(true_items)
