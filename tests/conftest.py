"""Pytest fixtures and configuration."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import tempfile

from config.settings import Settings, ModelSettings, EvaluationSettings, RedisSettings


@pytest.fixture
def sample_events():
    """Generate sample event data."""
    np.random.seed(42)
    n_events = 1000

    now = datetime.now()

    return pd.DataFrame({
        "user_id": np.random.randint(1, 101, n_events),
        "post_id": np.random.randint(1, 201, n_events),
        "event_type": np.random.choice(
            ["post_browsing", "like", "comment", "purchase_post", "back_number"],
            n_events,
            p=[0.5, 0.25, 0.1, 0.1, 0.05],
        ),
        "amount": np.where(
            np.random.random(n_events) > 0.8,
            np.random.randint(100, 10000, n_events),
            0,
        ),
        "timestamp": [
            now - timedelta(days=np.random.randint(0, 90))
            for _ in range(n_events)
        ],
    })


@pytest.fixture
def sample_interactions():
    """Generate sample interaction data."""
    np.random.seed(42)
    n_interactions = 500

    return pd.DataFrame({
        "user_id": np.random.randint(1, 101, n_interactions),
        "item_id": np.random.randint(1, 201, n_interactions),
        "score": np.random.uniform(0.1, 5.0, n_interactions),
    })


@pytest.fixture
def sample_purchase_events():
    """Generate sample purchase events for evaluation."""
    np.random.seed(42)
    n_purchases = 200

    now = datetime.now()

    return pd.DataFrame({
        "user_id": np.random.randint(1, 51, n_purchases),  # 50 users
        "post_id": np.random.randint(1, 201, n_purchases),
        "event_type": np.random.choice(
            ["purchase_post", "back_number"],
            n_purchases,
            p=[0.7, 0.3],
        ),
        "amount": np.random.randint(500, 5000, n_purchases),
        "timestamp": [
            now - timedelta(days=np.random.randint(0, 60))
            for _ in range(n_purchases)
        ],
    })


@pytest.fixture
def model_settings():
    """Test model settings with small values for fast tests."""
    return ModelSettings(
        factors=16,
        regularization=0.1,
        iterations=5,
        top_k=20,
        interaction_days=90,
    )


@pytest.fixture
def evaluation_settings():
    """Test evaluation settings."""
    return EvaluationSettings(
        k=20,
        n_splits=2,
        min_mrr=0.01,
    )


@pytest.fixture
def event_weights():
    """Sample event weights configuration."""
    return {
        "events": {
            "post_browsing": {
                "base_weight": 0.1,
                "half_life_days": 7,
                "floor": 0.05,
                "has_amount": False,
            },
            "like": {
                "base_weight": 1.0,
                "half_life_days": 30,
                "floor": 0.1,
                "has_amount": False,
            },
            "comment": {
                "base_weight": 1.5,
                "half_life_days": 45,
                "floor": 0.15,
                "has_amount": False,
            },
            "purchase_post": {
                "base_weight": 2.0,
                "half_life_days": 180,
                "floor": 0.8,
                "has_amount": True,
            },
            "back_number": {
                "base_weight": 1.8,
                "half_life_days": 180,
                "floor": 0.8,
                "has_amount": True,
            },
        }
    }


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_redis(mocker):
    """Mock Redis client."""
    mock = mocker.patch("redis.Redis")
    mock_instance = mock.return_value
    mock_instance.ping.return_value = True
    mock_instance.get.return_value = None
    mock_instance.setex.return_value = True
    mock_instance.pipeline.return_value.execute.return_value = []
    return mock_instance
