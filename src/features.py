"""Feature engineering shared between offline training and live web predictions.

Using one shared function (`build_feature_dataframe`) guarantees that the Flask
web app computes the exact same columns that the models were trained on.
"""

from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from schemas import SUPPORTED_LANGUAGES, MovieInput

NUMERIC_FEATURES = [
    "budget",
    "log_budget",
    "runtime",
    "budget_per_minute",
    "release_year",
    "release_month",
    "is_franchise",
    "is_english",
]

CATEGORICAL_FEATURES = [
    "primary_genre",
    "secondary_genre",
    "release_season",
    "language_group",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def get_release_season(month: int) -> str:
    """Map release month (1-12) to theatrical box-office season."""
    if month in (5, 6, 7):
        return "Summer"
    if month in (11, 12):
        return "Holiday"
    if month in (3, 4):
        return "Spring"
    if month in (8, 9, 10):
        return "Fall"
    return "Winter"


def build_feature_dataframe(records: Iterable[Any]) -> pd.DataFrame:
    """Transform MovieInput objects or dicts into the 12-column model DataFrame."""
    rows = []
    for item in records:
        data = item.to_dict() if isinstance(item, MovieInput) else item

        budget = float(data["budget"])
        runtime = max(float(data.get("runtime") or 110.0), 30.0)
        release_month = int(data.get("release_month") or 7)
        release_year = int(data.get("release_year") or 2025)
        primary_genre = str(data.get("primary_genre") or "Drama").strip()

        raw_secondary = data.get("secondary_genre")
        secondary_genre = (
            str(raw_secondary).strip()
            if raw_secondary not in (None, "", "None", "nan")
            else "None"
        )
        if secondary_genre == primary_genre:
            secondary_genre = "None"

        lang = str(data.get("original_language") or "en").strip().lower()
        is_franchise = bool(data.get("is_franchise", False))

        rows.append(
            {
                "budget": budget,
                "log_budget": float(np.log1p(budget)),
                "runtime": runtime,
                "budget_per_minute": budget / runtime,
                "release_year": float(release_year),
                "release_month": float(release_month),
                "is_franchise": 1.0 if is_franchise else 0.0,
                "is_english": 1.0 if lang == "en" else 0.0,
                "primary_genre": primary_genre,
                "secondary_genre": secondary_genre,
                "release_season": get_release_season(release_month),
                "language_group": lang if lang in SUPPORTED_LANGUAGES else "other",
            }
        )

    return pd.DataFrame(rows, columns=ALL_MODEL_FEATURES)
