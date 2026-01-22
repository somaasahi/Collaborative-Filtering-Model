"""Unit tests for interaction score calculation."""
import pytest
import pandas as pd
import numpy as np
import math
from datetime import datetime, timedelta

from src.data.interaction_builder import InteractionBuilder
from config.settings import ModelSettings


class TestScoreCalculation:
    """Test score calculation logic."""

    @pytest.fixture
    def builder(self, event_weights, model_settings):
        """Create InteractionBuilder instance."""
        return InteractionBuilder(event_weights, model_settings)

    def test_like_score_no_decay(self, builder):
        """Test like score without time decay (same day)."""
        reference = datetime.now()
        row = pd.Series({
            "event_type": "like",
            "amount": 0,
            "timestamp": reference,
        })

        score = builder._calculate_score(row, reference)

        # decay = 1.0, floor = 0.1
        # score = 1.0 * 1.0 * max(1.0, 0.1) = 1.0
        assert abs(score - 1.0) < 0.01

    def test_like_score_with_half_life_decay(self, builder):
        """Test like score after one half-life (30 days)."""
        reference = datetime.now()
        row = pd.Series({
            "event_type": "like",
            "amount": 0,
            "timestamp": reference - timedelta(days=30),
        })

        score = builder._calculate_score(row, reference)

        # decay = 0.5, floor = 0.1
        # score = 1.0 * 0.5 * max(0.5, 0.1) = 0.25
        assert abs(score - 0.25) < 0.01

    def test_purchase_score_with_amount(self, builder):
        """Test purchase score with amount factor."""
        reference = datetime.now()
        amount = 1000
        row = pd.Series({
            "event_type": "purchase_post",
            "amount": amount,
            "timestamp": reference,
        })

        score = builder._calculate_score(row, reference)

        # base = 2.0, amount_factor = log(1001) ≈ 6.91
        # decay = 1.0, floor = 0.8
        # score = (2.0 + 6.91) * 1.0 * 1.0 ≈ 8.91
        expected = (2.0 + math.log1p(amount)) * 1.0 * 1.0
        assert abs(score - expected) < 0.01

    def test_floor_effect(self, builder):
        """Test that floor prevents score from decaying to zero."""
        reference = datetime.now()
        row = pd.Series({
            "event_type": "like",
            "amount": 0,
            "timestamp": reference - timedelta(days=180),  # 6 half-lives
        })

        score = builder._calculate_score(row, reference)

        # decay = 2^(-180/30) = 2^(-6) ≈ 0.016
        # effective_decay = max(0.016, 0.1) = 0.1
        # score = 1.0 * 0.016 * 0.1 ≈ 0.0016
        decay = 2 ** (-180 / 30)
        expected = 1.0 * decay * max(decay, 0.1)
        assert abs(score - expected) < 0.001
        assert score > 0  # Floor prevents complete decay

    def test_unknown_event_type(self, builder):
        """Test that unknown event type returns 0."""
        reference = datetime.now()
        row = pd.Series({
            "event_type": "unknown_event",
            "amount": 0,
            "timestamp": reference,
        })

        score = builder._calculate_score(row, reference)
        assert score == 0.0

    def test_browsing_low_weight(self, builder):
        """Test that browsing has low base weight."""
        reference = datetime.now()
        row = pd.Series({
            "event_type": "post_browsing",
            "amount": 0,
            "timestamp": reference,
        })

        score = builder._calculate_score(row, reference)

        # base_weight = 0.1, decay = 1.0, floor = 0.05
        # score = 0.1 * 1.0 * 1.0 = 0.1
        assert abs(score - 0.1) < 0.01

    def test_build_aggregates_scores(self, builder, sample_events):
        """Test that build() aggregates scores by user-item pair."""
        interactions = builder.build(sample_events)

        # Should have user_id, item_id, score columns
        assert "user_id" in interactions.columns
        assert "item_id" in interactions.columns
        assert "score" in interactions.columns

        # Each user-item pair should appear only once
        duplicates = interactions.duplicated(subset=["user_id", "item_id"])
        assert not duplicates.any()

    def test_build_filters_old_events(self, builder):
        """Test that build() filters events older than interaction_days."""
        now = datetime.now()

        events = pd.DataFrame({
            "user_id": [1, 1, 2],
            "post_id": [10, 20, 10],
            "event_type": ["like", "like", "like"],
            "amount": [0, 0, 0],
            "timestamp": [
                now - timedelta(days=30),   # Within 90 days
                now - timedelta(days=100),  # Outside 90 days
                now - timedelta(days=10),   # Within 90 days
            ],
        })

        interactions = builder.build(events, reference_date=now)

        # Should only include events within 90 days
        assert len(interactions) == 2  # user 1 + user 2 (one event each after filter)


class TestInteractionBuilderStats:
    """Test interaction builder statistics."""

    def test_build_with_stats(self, event_weights, model_settings, sample_events):
        """Test that build_with_stats returns correct statistics."""
        builder = InteractionBuilder(event_weights, model_settings)
        interactions, stats = builder.build_with_stats(sample_events)

        assert "total_events" in stats
        assert "total_interactions" in stats
        assert "unique_users" in stats
        assert "unique_items" in stats
        assert "score_mean" in stats
        assert "score_std" in stats

        # Stats should be non-negative
        assert stats["unique_users"] >= 0
        assert stats["unique_items"] >= 0
        assert stats["score_mean"] >= 0

    def test_empty_events(self, event_weights, model_settings):
        """Test handling of empty events DataFrame."""
        builder = InteractionBuilder(event_weights, model_settings)
        empty_events = pd.DataFrame(
            columns=["user_id", "post_id", "event_type", "amount", "timestamp"]
        )

        interactions = builder.build(empty_events)

        assert interactions.empty
        assert "user_id" in interactions.columns
        assert "item_id" in interactions.columns
        assert "score" in interactions.columns
