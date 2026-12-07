"""Automated unit and integration tests for the ML module (PW#3).

Covers:
1. Singleton & Facade pattern behavior (`MoviePredictor`)
2. Output contract for Flask routes & HTML templates
3. Form string parsing, currency stripping, and genre aliases ('sci-fi')
4. Input validation error handling (`InvalidMovieInputError`)
5. Domain sanity checks & unknown category safety
6. Strategy Pattern training pipeline on small synthetic data
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from predictor import (
    ModelNotFoundError,
    MoviePredictor,
    classify_box_office_tier,
    classify_rating_category,
    get_predictor,
    predict_movie_success,
)
from schemas import InvalidMovieInputError, MovieInput
from train_model import (
    GradientBoostingStrategy,
    RidgeRegressionStrategy,
    train_and_select_models,
)


def test_singleton_pattern_returns_same_instance() -> None:
    """MoviePredictor.get_instance() must load model.joblib once and reuse it."""
    MoviePredictor.reset_instance()
    first = get_predictor()
    second = get_predictor()
    assert first is second
    assert first.is_healthy() is True


def test_missing_model_file_raises_clear_error(tmp_path: Path) -> None:
    """Loading from a non-existent path must raise ModelNotFoundError."""
    missing_file = tmp_path / "missing_model.joblib"
    with pytest.raises(ModelNotFoundError, match="Trained model file not found"):
        MoviePredictor(model_path=missing_file)


def test_predict_with_valid_dict_returns_expected_contract() -> None:
    """Valid movie dictionary must return all revenue, ROI, and rating keys."""
    payload = {
        "title": "Galactic Horizon",
        "budget": 150_000_000,
        "primary_genre": "Science Fiction",
        "secondary_genre": "Action",
        "runtime": 142,
        "release_month": 7,
        "release_year": 2025,
        "original_language": "en",
        "is_franchise": True,
    }
    result = predict_movie_success(payload)

    expected_keys = {
        "title",
        "predicted_revenue",
        "predicted_revenue_formatted",
        "estimated_profit",
        "estimated_profit_formatted",
        "roi_multiple",
        "roi_percentage",
        "success_tier",
        "predicted_rating",
        "rating_category",
        "overall_verdict",
        "input_summary",
        "model_info",
    }
    assert expected_keys.issubset(result.keys())
    assert result["title"] == "Galactic Horizon"
    assert result["predicted_revenue"] >= 1_000.0
    assert 1.0 <= result["predicted_rating"] <= 10.0
    assert result["roi_multiple"] == round(result["predicted_revenue"] / 150_000_000, 2)
    assert result["predicted_revenue_formatted"].startswith("$")


def test_predict_accepts_html_form_strings_and_aliases() -> None:
    """Raw string values from an HTML form must be parsed and normalized."""
    form_payload = {
        "title": "  Neon Echoes  ",
        "budget": "$45,000,000",
        "primary_genre": "sci-fi",
        "secondary_genre": "sci-fi",
        "runtime": "118",
        "release_month": "11",
        "release_year": "2025",
        "original_language": "EN",
        "is_franchise": "on",
    }
    result = predict_movie_success(form_payload)

    summary = result["input_summary"]
    assert summary["title"] == "Neon Echoes"
    assert summary["budget"] == 45_000_000.0
    assert summary["primary_genre"] == "Science Fiction"
    assert summary["secondary_genre"] is None
    assert summary["is_franchise"] is True
    assert summary["original_language"] == "en"


def test_predict_accepts_typed_movie_input_dataclass() -> None:
    """MoviePredictor must also accept a validated MovieInput object directly."""
    movie = MovieInput(
        title="Quiet Autumn",
        budget=12_000_000,
        primary_genre="Drama",
        runtime=124,
        release_month=10,
        release_year=2025,
    )
    typed_result = get_predictor().predict_typed(movie)
    assert typed_result.title == "Quiet Autumn"
    assert typed_result.predicted_revenue > 0
    assert 1.0 <= typed_result.predicted_rating <= 10.0


def test_domain_monotonicity_tentpole_vs_micro_budget() -> None:
    """A $180M summer franchise movie must predict higher revenue than a $1.5M indie."""
    indie = predict_movie_success(
        {
            "budget": 1_500_000,
            "primary_genre": "Drama",
            "runtime": 95,
            "release_month": 1,
            "release_year": 2025,
            "is_franchise": False,
        }
    )
    tentpole = predict_movie_success(
        {
            "budget": 180_000_000,
            "primary_genre": "Action",
            "secondary_genre": "Adventure",
            "runtime": 145,
            "release_month": 7,
            "release_year": 2025,
            "is_franchise": True,
        }
    )
    assert tentpole["predicted_revenue"] > indie["predicted_revenue"] * 5


def test_director_and_franchise_history_boost_predictions() -> None:
    """Known hit directors and big prior franchise revenues should boost predictions."""
    unknown_dir = predict_movie_success(
        {
            "budget": 100_000_000,
            "primary_genre": "Drama",
            "secondary_genre": "History",
            "runtime": 165,
            "release_month": 7,
            "release_year": 2025,
            "is_franchise": False,
        }
    )
    nolan_film = predict_movie_success(
        {
            "budget": 100_000_000,
            "primary_genre": "Drama",
            "secondary_genre": "History",
            "runtime": 165,
            "release_month": 7,
            "release_year": 2025,
            "director": "Christopher Nolan",
            "lead_actors": "Cillian Murphy, Robert Downey Jr.",
            "is_franchise": False,
        }
    )
    assert nolan_film["predicted_rating"] > unknown_dir["predicted_rating"]
    assert nolan_film["input_summary"]["lead_actors"] == [
        "Cillian Murphy",
        "Robert Downey Jr.",
    ]

    modest_sequel = predict_movie_success(
        {
            "budget": 150_000_000,
            "primary_genre": "Animation",
            "secondary_genre": "Family",
            "is_franchise": True,
            "prior_franchise_revenue": 180_000_000,
        }
    )
    megahit_sequel = predict_movie_success(
        {
            "budget": 150_000_000,
            "primary_genre": "Animation",
            "secondary_genre": "Family",
            "is_franchise": True,
            "prior_franchise_revenue": 1_000_000_000,
        }
    )
    assert megahit_sequel["predicted_revenue"] > modest_sequel["predicted_revenue"]


def test_unseen_genre_and_language_do_not_crash() -> None:
    """Unknown categories must be safely ignored by OneHotEncoder."""
    result = predict_movie_success(
        {
            "budget": 20_000_000,
            "primary_genre": "Experimental Synthwave",
            "secondary_genre": "Avant-Garde",
            "runtime": 105,
            "release_month": 5,
            "release_year": 2025,
            "original_language": "sv",
            "is_franchise": False,
        }
    )
    assert result["predicted_revenue"] > 0
    assert 1.0 <= result["predicted_rating"] <= 10.0


@pytest.mark.parametrize(
    "bad_payload,expected_msg",
    [
        ({"primary_genre": "Action"}, "'budget' is required"),
        ({"budget": "not-a-number", "primary_genre": "Action"}, "must be a valid number"),
        ({"budget": -5000, "primary_genre": "Action"}, "Budget must be between"),
        ({"budget": 0, "primary_genre": "Action"}, "Budget must be between"),
        ({"budget": 5_000_000_000, "primary_genre": "Action"}, "Budget must be between"),
        ({"budget": 10_000_000, "primary_genre": "   "}, "Primary genre cannot be empty"),
        ({"budget": 10_000_000, "primary_genre": "Action", "runtime": 10}, "Runtime must be between"),
        ({"budget": 10_000_000, "primary_genre": "Action", "runtime": 500}, "Runtime must be between"),
        ({"budget": 10_000_000, "primary_genre": "Action", "release_month": 13}, "Release month must be"),
        ({"budget": 10_000_000, "primary_genre": "Action", "release_month": 6.5}, "whole integer"),
        ({"budget": 10_000_000, "primary_genre": "Action", "release_year": 1920}, "Release year must be"),
        ({"budget": 10_000_000, "primary_genre": "Action", "is_franchise": "maybe"}, "boolean value"),
    ],
)
def test_invalid_inputs_raise_validation_error(
    bad_payload: dict[str, Any], expected_msg: str
) -> None:
    """Invalid user inputs must raise InvalidMovieInputError with a clear message."""
    with pytest.raises(InvalidMovieInputError, match=expected_msg):
        predict_movie_success(bad_payload)


def test_tier_and_rating_classification_boundaries() -> None:
    """Check ROI and rating category thresholds (great test to demo in Segment 3)."""
    assert classify_box_office_tier(0.6) == "Box Office Bomb"
    assert classify_box_office_tier(1.4) == "Modest / Break-Even"
    assert classify_box_office_tier(2.5) == "Commercial Hit"
    assert classify_box_office_tier(4.2) == "Blockbuster"

    assert classify_rating_category(4.8) == "Poor Reception"
    assert classify_rating_category(6.0) == "Mixed Reception"
    assert classify_rating_category(7.1) == "Positive Reception"
    assert classify_rating_category(8.2) == "Critical & Audience Acclaim"


def test_recent_movies_benchmark_and_metadata_helpers() -> None:
    """Benchmark movies and dropdown metadata must be accessible via MoviePredictor."""
    predictor = get_predictor()
    meta = predictor.get_metadata()
    assert "revenue_model_comparison" in meta
    assert "rating_model_comparison" in meta
    assert "Action" in meta["supported_genres"]

    recent = predictor.get_recent_movies()
    assert len(recent) >= 8
    dune = predictor.get_recent_movie_by_slug("dune-part-two")
    assert dune is not None
    assert dune["title"] == "Dune: Part Two"
    assert predictor.get_recent_movie_by_slug("unknown-movie-slug") is None


def test_strategy_pattern_training_pipeline_end_to_end(tmp_path: Path) -> None:
    """Strategy Pattern trainer must compare models and save a valid bundle offline."""
    rng = np.random.default_rng(123)
    n_samples = 120
    budgets = rng.uniform(2_000_000, 150_000_000, size=n_samples)
    is_franchise = rng.choice([True, False], size=n_samples)
    genres = rng.choice(["Action", "Drama", "Comedy", "Horror"], size=n_samples)
    runtimes = rng.uniform(85, 165, size=n_samples)
    revenues = np.maximum(
        budgets * (1.8 + 1.2 * is_franchise) + rng.normal(0, 8_000_000, size=n_samples),
        250_000.0,
    )
    ratings = np.clip(
        5.5 + (runtimes - 90) * 0.02 + rng.normal(0, 0.3, size=n_samples), 2.0, 9.5
    )

    synthetic_df = pd.DataFrame(
        {
            "title": [f"Synthetic Film {i}" for i in range(n_samples)],
            "budget": budgets,
            "revenue": revenues,
            "vote_average": ratings,
            "runtime": runtimes,
            "release_year": rng.integers(2010, 2025, size=n_samples),
            "release_month": rng.integers(1, 13, size=n_samples),
            "primary_genre": genres,
            "secondary_genre": [None] * n_samples,
            "original_language": ["en"] * n_samples,
            "is_franchise": is_franchise,
        }
    )

    out_model = tmp_path / "test_model.joblib"
    out_meta = tmp_path / "test_metadata.json"

    meta = train_and_select_models(
        df_cleaned=synthetic_df,
        strategies=[RidgeRegressionStrategy(), GradientBoostingStrategy()],
        output_model_path=out_model,
        output_metadata_path=out_meta,
    )

    assert out_model.exists()
    assert out_meta.exists()
    assert set(meta["revenue_model_comparison"].keys()) == {
        "Ridge Regression",
        "HistGradientBoosting",
    }

    isolated_predictor = MoviePredictor(model_path=out_model, metadata_path=out_meta)
    pred = isolated_predictor.predict(
        {"budget": 50_000_000, "primary_genre": "Action", "is_franchise": True}
    )
    assert pred["predicted_revenue"] > 0
    assert 1.0 <= pred["predicted_rating"] <= 10.0
