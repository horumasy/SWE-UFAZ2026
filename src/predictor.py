"""Live prediction module using Singleton and Facade design patterns.

Design Patterns in this file:
1. Singleton Pattern (`MoviePredictor.get_instance`):
   - Problem solved: Deserializing `model.joblib` from disk on every HTTP POST
     request wastes CPU and RAM.
   - Solution: `get_instance()` loads the trained pipelines once and reuses
     the single in-memory instance across all Flask requests.

2. Facade Pattern (`MoviePredictor.predict`):
   - Problem solved: Predicting movie success involves input validation,
     director/franchise history lookup, feature engineering, running two
     separate scikit-learn pipelines (revenue + rating), calculating ROI/profit,
     and classifying tiers.
   - Solution: `MoviePredictor` hides all ML complexity behind a single
     `predict(movie_data)` method returning a ready-to-render dictionary
     for the Flask backend (`app.py`) and HTML templates.
"""

import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional

import joblib

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from features import DEFAULT_GLOBAL_RATING, build_feature_dataframe
from schemas import (
    SUPPORTED_GENRES,
    SUPPORTED_LANGUAGES,
    InvalidMovieInputError,
    MovieInput,
    PredictionResult,
    format_currency,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = _HERE / "model.joblib"
DEFAULT_METADATA_PATH = _HERE / "model_metadata.json"


class ModelNotFoundError(RuntimeError):
    """Raised when `model.joblib` is missing or corrupted."""


def classify_box_office_tier(roi_multiple: float) -> str:
    """Classify financial return based on ROI."""
    if roi_multiple < 1.0:
        return "Box Office Bomb"
    if roi_multiple < 2.0:
        return "Modest / Break-Even"
    if roi_multiple < 3.5:
        return "Commercial Hit"
    return "Blockbuster"


def classify_rating_category(rating: float) -> str:
    """Classify predicted 1-10 audience score into reception tiers."""
    if rating < 5.5:
        return "Poor Reception"
    if rating < 6.5:
        return "Mixed Reception"
    if rating < 7.5:
        return "Positive Reception"
    return "Critical & Audience Acclaim"


def build_overall_verdict(
    title: str,
    roi_multiple: float,
    success_tier: str,
    predicted_rating: float,
    rating_category: str,
) -> str:
    """Combine financial ROI and audience rating into a one-sentence summary."""
    if roi_multiple >= 2.0 and predicted_rating >= 7.0:
        return (
            f"'{title}' projects as a {success_tier.lower()} ({roi_multiple:.2f}x ROI) "
            f"with strong audience appeal ({predicted_rating:.1f}/10 — {rating_category})."
        )
    if roi_multiple >= 2.0:
        return (
            f"'{title}' is projected to succeed commercially ({roi_multiple:.2f}x ROI, "
            f"{success_tier}) despite {rating_category.lower()} ({predicted_rating:.1f}/10)."
        )
    if predicted_rating >= 7.0:
        return (
            f"'{title}' looks like an audience favorite ({predicted_rating:.1f}/10) "
            f"but carries box-office risk ({roi_multiple:.2f}x ROI — {success_tier})."
        )
    return (
        f"'{title}' faces commercial risk ({roi_multiple:.2f}x ROI — {success_tier}) "
        f"with {rating_category.lower()} ({predicted_rating:.1f}/10)."
    )


class MoviePredictor:
    """Singleton + Facade wrapper around the trained Revenue and Rating pipelines."""

    _instance: Optional["MoviePredictor"] = None

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        metadata_path: Path | str = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self._bundle: Optional[dict[str, Any]] = None
        self._metadata: dict[str, Any] = {}
        self._load_artifacts()

    @classmethod
    def get_instance(cls) -> "MoviePredictor":
        """Singleton accessor: load the model once and reuse it everywhere."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Clear the cached singleton instance (used in unit tests)."""
        cls._instance = None

    def _load_artifacts(self) -> None:
        """Load `model.joblib` and `model_metadata.json` from disk."""
        if not self.model_path.exists():
            raise ModelNotFoundError(
                f"Trained model file not found at '{self.model_path}'. "
                "Run `python -m src.train_model` first."
            )

        logger.info("Loading ML model bundle from %s", self.model_path)
        loaded = joblib.load(self.model_path)
        if (
            not isinstance(loaded, dict)
            or "revenue_pipeline" not in loaded
            or "rating_pipeline" not in loaded
        ):
            raise ModelNotFoundError(
                f"Model bundle at '{self.model_path}' is missing required pipelines."
            )
        self._bundle = loaded

        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as fh:
                self._metadata = json.load(fh)
        else:
            self._metadata = loaded.get("metadata", {})

    def is_healthy(self) -> bool:
        """Return True when both ML pipelines are loaded in memory (PW#8 /health)."""
        return (
            self._bundle is not None
            and "revenue_pipeline" in self._bundle
            and "rating_pipeline" in self._bundle
        )

    def predict_typed(self, movie_data: dict[str, Any] | MovieInput) -> PredictionResult:
        """Validate inputs, run both ML pipelines, and return PredictionResult."""
        movie = (
            movie_data
            if isinstance(movie_data, MovieInput)
            else MovieInput.from_dict(movie_data)
        )
        assert self._bundle is not None

        features_df = build_feature_dataframe(
            [movie],
            director_lookup=self._bundle.get("director_lookup"),
            actor_lookup=self._bundle.get("actor_lookup"),
            global_mean_rating=float(
                self._bundle.get("global_mean_rating", DEFAULT_GLOBAL_RATING)
            ),
        )

        raw_revenue = float(self._bundle["revenue_pipeline"].predict(features_df)[0])
        predicted_revenue = max(round(raw_revenue, 2), 1_000.0)

        raw_rating = float(self._bundle["rating_pipeline"].predict(features_df)[0])
        predicted_rating = round(min(max(raw_rating, 1.0), 10.0), 2)

        estimated_profit = round(predicted_revenue - movie.budget, 2)
        roi_multiple = round(predicted_revenue / movie.budget, 2)
        roi_percentage = round(
            ((predicted_revenue - movie.budget) / movie.budget) * 100.0, 1
        )

        success_tier = classify_box_office_tier(roi_multiple)
        rating_category = classify_rating_category(predicted_rating)
        verdict = build_overall_verdict(
            title=movie.title,
            roi_multiple=roi_multiple,
            success_tier=success_tier,
            predicted_rating=predicted_rating,
            rating_category=rating_category,
        )

        model_info = {
            "revenue_model": self._metadata.get("best_revenue_model", "Unknown"),
            "rating_model": self._metadata.get("best_rating_model", "Unknown"),
            "revenue_r2": self._metadata.get("best_revenue_r2"),
            "rating_r2": self._metadata.get("best_rating_r2"),
        }

        logger.info(
            "Prediction for '%s' (budget=%s): revenue=%s (%.2fx, %s), rating=%.2f/10",
            movie.title,
            format_currency(movie.budget),
            format_currency(predicted_revenue),
            roi_multiple,
            success_tier,
            predicted_rating,
        )

        return PredictionResult(
            title=movie.title,
            predicted_revenue=predicted_revenue,
            predicted_revenue_formatted=format_currency(predicted_revenue),
            estimated_profit=estimated_profit,
            estimated_profit_formatted=format_currency(estimated_profit),
            roi_multiple=roi_multiple,
            roi_percentage=roi_percentage,
            success_tier=success_tier,
            predicted_rating=predicted_rating,
            rating_category=rating_category,
            overall_verdict=verdict,
            input_summary=movie.to_dict(),
            model_info=model_info,
        )

    def predict(self, movie_data: dict[str, Any] | MovieInput) -> dict[str, Any]:
        """Facade method called by Flask routes: returns a plain Python dict."""
        return self.predict_typed(movie_data).to_dict()

    def get_metadata(self) -> dict[str, Any]:
        """Return model metrics plus supported genres & languages for UI forms."""
        info = dict(self._metadata)
        info["supported_genres"] = list(SUPPORTED_GENRES)
        info["supported_languages"] = dict(SUPPORTED_LANGUAGES)
        return info

    def get_recent_movies(self) -> list[dict[str, Any]]:
        """Return held-out recent movies (2023-2026) with actual vs predicted stats."""
        return list(self._metadata.get("recent_movies_benchmark", []))

    def get_recent_movie_by_slug(self, slug: str) -> Optional[dict[str, Any]]:
        """Find a benchmark movie by URL slug (like 'dune-part-two')."""
        target = slug.strip().lower()
        for movie in self.get_recent_movies():
            if movie.get("slug") == target:
                return movie
        return None


def get_predictor() -> MoviePredictor:
    """Return the shared singleton MoviePredictor instance."""
    return MoviePredictor.get_instance()


def predict_movie_success(movie_data: dict[str, Any] | MovieInput) -> dict[str, Any]:
    """Function wrapping `get_predictor().predict()` for readibility and understanding."""
    return get_predictor().predict(movie_data)
