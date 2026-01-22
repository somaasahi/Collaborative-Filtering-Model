"""Unit tests for evaluation metrics."""
import pytest
from src.evaluation.metrics import (
    calculate_mrr,
    calculate_hit_rate,
    calculate_ndcg,
    calculate_precision_at_k,
    calculate_recall_at_k,
)


class TestMRR:
    """Test Mean Reciprocal Rank calculation."""

    def test_mrr_rank_1(self):
        """Test MRR when true item is at rank 1."""
        mrr = calculate_mrr("item_a", ["item_a", "item_b", "item_c"], k=20)
        assert mrr == 1.0

    def test_mrr_rank_2(self):
        """Test MRR when true item is at rank 2."""
        mrr = calculate_mrr("item_b", ["item_a", "item_b", "item_c"], k=20)
        assert mrr == 0.5

    def test_mrr_rank_5(self):
        """Test MRR when true item is at rank 5."""
        items = ["item_a", "item_b", "item_c", "item_d", "item_e"]
        mrr = calculate_mrr("item_e", items, k=20)
        assert mrr == 0.2

    def test_mrr_not_found(self):
        """Test MRR when true item is not in predictions."""
        mrr = calculate_mrr("item_x", ["item_a", "item_b", "item_c"], k=20)
        assert mrr == 0.0

    def test_mrr_beyond_k(self):
        """Test MRR when true item is beyond k."""
        items = [f"item_{i}" for i in range(25)]
        mrr = calculate_mrr("item_22", items, k=20)
        assert mrr == 0.0  # Item at position 23 is beyond k=20

    def test_mrr_k_limit(self):
        """Test MRR respects k limit."""
        items = ["item_a", "item_b", "item_c", "item_d", "item_e"]
        mrr = calculate_mrr("item_e", items, k=3)
        assert mrr == 0.0  # Item at position 5 is beyond k=3


class TestHitRate:
    """Test Hit Rate calculation."""

    def test_hit_rate_found(self):
        """Test hit rate when item is found."""
        hr = calculate_hit_rate("item_b", ["item_a", "item_b", "item_c"], k=20)
        assert hr == 1.0

    def test_hit_rate_not_found(self):
        """Test hit rate when item is not found."""
        hr = calculate_hit_rate("item_x", ["item_a", "item_b", "item_c"], k=20)
        assert hr == 0.0

    def test_hit_rate_beyond_k(self):
        """Test hit rate when item is beyond k."""
        items = [f"item_{i}" for i in range(30)]
        hr = calculate_hit_rate("item_25", items, k=20)
        assert hr == 0.0


class TestNDCG:
    """Test Normalized Discounted Cumulative Gain calculation."""

    def test_ndcg_perfect(self):
        """Test NDCG with perfect ranking."""
        true_items = ["a", "b", "c"]
        predicted = ["a", "b", "c", "d", "e"]
        ndcg = calculate_ndcg(true_items, predicted, k=5)
        assert ndcg == 1.0

    def test_ndcg_no_relevant(self):
        """Test NDCG with no relevant items in predictions."""
        true_items = ["x", "y", "z"]
        predicted = ["a", "b", "c", "d", "e"]
        ndcg = calculate_ndcg(true_items, predicted, k=5)
        assert ndcg == 0.0

    def test_ndcg_partial(self):
        """Test NDCG with partial overlap."""
        true_items = ["a", "b", "c"]
        predicted = ["d", "a", "e", "b", "f"]  # a at 2, b at 4
        ndcg = calculate_ndcg(true_items, predicted, k=5)
        assert 0 < ndcg < 1.0

    def test_ndcg_empty_true(self):
        """Test NDCG with empty true items."""
        ndcg = calculate_ndcg([], ["a", "b", "c"], k=5)
        assert ndcg == 0.0


class TestPrecisionRecall:
    """Test Precision and Recall calculations."""

    def test_precision_all_relevant(self):
        """Test precision when all predictions are relevant."""
        true_items = ["a", "b", "c", "d", "e"]
        predicted = ["a", "b", "c"]
        precision = calculate_precision_at_k(true_items, predicted, k=3)
        assert precision == 1.0

    def test_precision_none_relevant(self):
        """Test precision when no predictions are relevant."""
        true_items = ["x", "y", "z"]
        predicted = ["a", "b", "c"]
        precision = calculate_precision_at_k(true_items, predicted, k=3)
        assert precision == 0.0

    def test_precision_partial(self):
        """Test precision with partial relevance."""
        true_items = ["a", "b", "c"]
        predicted = ["a", "x", "b", "y", "z"]
        precision = calculate_precision_at_k(true_items, predicted, k=5)
        assert precision == 0.4  # 2 relevant out of 5

    def test_recall_all_found(self):
        """Test recall when all true items are found."""
        true_items = ["a", "b"]
        predicted = ["a", "b", "c", "d", "e"]
        recall = calculate_recall_at_k(true_items, predicted, k=5)
        assert recall == 1.0

    def test_recall_none_found(self):
        """Test recall when no true items are found."""
        true_items = ["x", "y", "z"]
        predicted = ["a", "b", "c"]
        recall = calculate_recall_at_k(true_items, predicted, k=3)
        assert recall == 0.0

    def test_recall_partial(self):
        """Test recall with partial overlap."""
        true_items = ["a", "b", "c", "d"]
        predicted = ["a", "x", "b", "y", "z"]
        recall = calculate_recall_at_k(true_items, predicted, k=5)
        assert recall == 0.5  # 2 found out of 4 true

    def test_recall_empty_true(self):
        """Test recall with empty true items."""
        recall = calculate_recall_at_k([], ["a", "b", "c"], k=3)
        assert recall == 0.0
