"""Integration tests for the recommendation pipeline."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.model.als_trainer import ALSTrainer
from src.data.interaction_builder import InteractionBuilder
from src.evaluation.evaluator import Evaluator
from src.evaluation.splitter import LastPurchaseHoldoutSplitter
from config.settings import ModelSettings, EvaluationSettings


class TestALSTrainer:
    """Integration tests for ALS trainer."""

    def test_train_and_recommend(self, sample_interactions, model_settings):
        """Test basic train and recommend flow."""
        trainer = ALSTrainer(model_settings)
        trainer.fit(sample_interactions)

        # Should be trained
        assert trainer.is_trained
        assert trainer.n_users > 0
        assert trainer.n_items > 0

        # Get recommendations for a known user
        user_id = sample_interactions["user_id"].iloc[0]
        recommendations = trainer.recommend(user_id, n=10)

        assert len(recommendations) > 0
        assert len(recommendations) <= 10

        # Check recommendation format
        for item_id, score in recommendations:
            assert isinstance(score, float)

    def test_recommend_unknown_user(self, sample_interactions, model_settings):
        """Test recommendation for unknown user returns empty."""
        trainer = ALSTrainer(model_settings)
        trainer.fit(sample_interactions)

        recommendations = trainer.recommend(user_id=999999, n=10)
        assert recommendations == []

    def test_recommend_all(self, sample_interactions, model_settings):
        """Test batch recommendation for all users."""
        trainer = ALSTrainer(model_settings)
        trainer.fit(sample_interactions)

        all_recs = trainer.recommend_all(n=5)

        assert len(all_recs) == trainer.n_users
        for user_id, recs in all_recs.items():
            assert len(recs) <= 5

    def test_save_and_load(self, sample_interactions, model_settings, temp_dir):
        """Test model serialization."""
        trainer = ALSTrainer(model_settings)
        trainer.fit(sample_interactions)

        # Save
        model_path = temp_dir / "test_model.pkl"
        trainer.save(model_path)
        assert model_path.exists()

        # Load
        loaded_trainer = ALSTrainer.load(model_path)

        # Compare recommendations
        user_id = sample_interactions["user_id"].iloc[0]
        original_recs = trainer.recommend(user_id, n=5)
        loaded_recs = loaded_trainer.recommend(user_id, n=5)

        assert original_recs == loaded_recs

    def test_similar_items(self, sample_interactions, model_settings):
        """Test similar items functionality."""
        trainer = ALSTrainer(model_settings)
        trainer.fit(sample_interactions)

        item_id = sample_interactions["item_id"].iloc[0]
        similar = trainer.similar_items(item_id, n=5)

        assert len(similar) <= 5
        # Original item should not be in results
        assert item_id not in [i for i, _ in similar]


class TestLastPurchaseHoldout:
    """Integration tests for evaluation splitter."""

    def test_split_creates_holdout(self, sample_interactions, sample_events):
        """Test that split creates proper holdout."""
        # Add item_id column to match expected schema
        interactions = sample_interactions.copy()
        events = sample_events.rename(columns={"post_id": "item_id"})

        splitter = LastPurchaseHoldoutSplitter()
        train_interactions, test_data = splitter.split(
            interactions, events, random_state=42
        )

        # Train should have fewer interactions
        assert len(train_interactions) <= len(interactions)

        # Test data should have user-item pairs
        assert len(test_data) > 0
        for user_id, item_id in test_data:
            assert user_id is not None
            assert item_id is not None


class TestFullPipeline:
    """End-to-end pipeline integration tests."""

    def test_events_to_recommendations(
        self, event_weights, model_settings, evaluation_settings
    ):
        """Test full pipeline from events to recommendations."""
        # Generate synthetic data
        np.random.seed(42)
        now = datetime.now()

        n_users = 100
        n_items = 200
        n_events = 2000

        events = pd.DataFrame({
            "user_id": np.random.randint(1, n_users + 1, n_events),
            "post_id": np.random.randint(1, n_items + 1, n_events),
            "event_type": np.random.choice(
                ["post_browsing", "like", "comment", "purchase_post"],
                n_events,
                p=[0.5, 0.3, 0.1, 0.1],
            ),
            "amount": np.where(
                np.random.random(n_events) > 0.9,
                np.random.randint(100, 5000, n_events),
                0,
            ),
            "timestamp": [
                now - timedelta(days=np.random.randint(0, 60))
                for _ in range(n_events)
            ],
        })

        # Build interactions
        builder = InteractionBuilder(event_weights, model_settings)
        interactions = builder.build(events)

        assert not interactions.empty
        assert "user_id" in interactions.columns
        assert "item_id" in interactions.columns
        assert "score" in interactions.columns

        # Train model
        trainer = ALSTrainer(model_settings)
        trainer.fit(interactions)

        assert trainer.is_trained

        # Generate recommendations
        all_recs = trainer.recommend_all(n=20)

        assert len(all_recs) > 0

        # Verify recommendation format
        for user_id, recs in all_recs.items():
            assert isinstance(recs, list)
            for item_id, score in recs:
                assert score >= 0

    def test_evaluation_flow(
        self, event_weights, model_settings, evaluation_settings
    ):
        """Test evaluation with synthetic data."""
        np.random.seed(42)
        now = datetime.now()

        # Generate events with guaranteed purchases
        n_users = 50
        n_items = 100
        n_events = 1000

        # Regular events
        events_data = {
            "user_id": np.random.randint(1, n_users + 1, n_events),
            "post_id": np.random.randint(1, n_items + 1, n_events),
            "event_type": np.random.choice(
                ["post_browsing", "like", "comment"],
                n_events,
                p=[0.6, 0.3, 0.1],
            ),
            "amount": np.zeros(n_events),
            "timestamp": [
                now - timedelta(days=np.random.randint(1, 60))
                for _ in range(n_events)
            ],
        }

        events = pd.DataFrame(events_data)

        # Add purchases for evaluation
        purchase_events = pd.DataFrame({
            "user_id": list(range(1, n_users + 1)),
            "post_id": np.random.randint(1, n_items + 1, n_users),
            "event_type": ["purchase_post"] * n_users,
            "amount": np.random.randint(500, 3000, n_users),
            "timestamp": [now - timedelta(days=i % 30) for i in range(n_users)],
        })

        all_events = pd.concat([events, purchase_events], ignore_index=True)

        # Build interactions
        builder = InteractionBuilder(event_weights, model_settings)
        interactions = builder.build(all_events)

        # Run evaluation
        evaluator = Evaluator(evaluation_settings, model_settings)
        results = evaluator.evaluate(interactions, all_events)

        assert "mrr_mean" in results
        assert "mrr_std" in results
        assert "hit_rate_mean" in results
        assert results["mrr_mean"] >= 0
        assert results["n_evaluated"] > 0


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_interactions(self, model_settings):
        """Test handling of empty interactions."""
        trainer = ALSTrainer(model_settings)
        empty_df = pd.DataFrame(columns=["user_id", "item_id", "score"])

        with pytest.raises(ValueError):
            trainer.fit(empty_df)

    def test_single_user(self, model_settings):
        """Test with single user."""
        interactions = pd.DataFrame({
            "user_id": [1, 1, 1],
            "item_id": [10, 20, 30],
            "score": [1.0, 2.0, 3.0],
        })

        trainer = ALSTrainer(model_settings)
        trainer.fit(interactions)

        recs = trainer.recommend(1, n=5)
        assert len(recs) >= 0

    def test_single_item(self, model_settings):
        """Test with single item."""
        interactions = pd.DataFrame({
            "user_id": [1, 2, 3],
            "item_id": [10, 10, 10],
            "score": [1.0, 2.0, 3.0],
        })

        trainer = ALSTrainer(model_settings)
        trainer.fit(interactions)

        # Should still work but may have limited recommendations
        recs = trainer.recommend(1, n=5)
        assert isinstance(recs, list)
