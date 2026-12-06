"""Feature engineering shared between offline training and live web predictions.

Using one shared function (`build_feature_dataframe`) guarantees that the Flask
web app computes the exact same columns that the models were trained on.
"""

from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from schemas import SUPPORTED_LANGUAGES, MovieInput

DEFAULT_GLOBAL_RATING = 6.45
NEUTRAL_ROI_MULTIPLE = 2.2

NUMERIC_FEATURES = [
    "budget",
    "log_budget",
    "runtime",
    "budget_per_minute",
    "release_year",
    "release_month",
    "is_franchise",
    "prior_franchise_revenue",
    "log_prior_franchise_revenue",
    "director_expected_revenue",
    "log_director_expected_revenue",
    "director_peak_revenue",
    "log_director_peak_revenue",
    "director_avg_rating",
    "actor_expected_revenue",
    "log_actor_expected_revenue",
    "actor_peak_revenue",
    "log_actor_peak_revenue",
    "actor_avg_rating",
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
    """Map release month to box-office season."""
    if month in (5, 6, 7):
        return "Summer"
    if month in (11, 12):
        return "Holiday"
    if month in (3, 4):
        return "Spring"
    if month in (8, 9, 10):
        return "Fall"
    return "Winter"


def resolve_person_stats(
    names: list[str],
    budget: float,
    lookup: Optional[dict[str, dict[str, Any]]] = None,
    global_mean_rating: float = DEFAULT_GLOBAL_RATING,
) -> tuple[float, float, float]:
    """Compute leak-free past box-office & rating stats for a director or lead actors."""
    neutral_rev = budget * NEUTRAL_ROI_MULTIPLE
    if not names or not lookup:
        return neutral_rev, neutral_rev, global_mean_rating

    matched = [lookup[n.strip().lower()] for n in names if n and n.strip().lower() in lookup]
    if not matched:
        return neutral_rev, neutral_rev, global_mean_rating

    expected_revs = [(s["sum_revenue"] + neutral_rev) / (s["count"] + 1.0) for s in matched]
    peak_revs = [max(s["max_revenue"], neutral_rev) for s in matched]
    avg_ratings = [
        (s["sum_rating"] + 2.0 * global_mean_rating) / (s["count"] + 2.0) for s in matched
    ]
    return (
        float(np.mean(expected_revs)),
        float(np.max(peak_revs)),
        float(np.mean(avg_ratings)),
    )


def build_feature_dataframe(
    records: Iterable[Any],
    director_lookup: Optional[dict[str, dict[str, Any]]] = None,
    actor_lookup: Optional[dict[str, dict[str, Any]]] = None,
    global_mean_rating: float = DEFAULT_GLOBAL_RATING,
) -> pd.DataFrame:
    """Transform MovieInput objects or dicts into the model feature DataFrame."""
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

        if "director_expected_revenue" in data:
            dir_exp_rev = float(data["director_expected_revenue"])
            dir_peak_rev = float(data["director_peak_revenue"])
            dir_avg_rat = float(data["director_avg_rating"])
        else:
            director_name = data.get("director")
            dir_exp_rev, dir_peak_rev, dir_avg_rat = resolve_person_stats(
                names=[director_name] if director_name else [],
                budget=budget,
                lookup=director_lookup,
                global_mean_rating=global_mean_rating,
            )

        if "actor_expected_revenue" in data:
            act_exp_rev = float(data["actor_expected_revenue"])
            act_peak_rev = float(data["actor_peak_revenue"])
            act_avg_rat = float(data["actor_avg_rating"])
        else:
            raw_actors = data.get("lead_actors") or data.get("lead_actor") or []
            if isinstance(raw_actors, str):
                actor_names = [a.strip() for a in raw_actors.split(",") if a.strip()]
            else:
                actor_names = [str(a).strip() for a in raw_actors if str(a).strip()]
            act_exp_rev, act_peak_rev, act_avg_rat = resolve_person_stats(
                names=actor_names[:3],
                budget=budget,
                lookup=actor_lookup,
                global_mean_rating=global_mean_rating,
            )

        raw_prior_rev = data.get("prior_franchise_revenue")
        if raw_prior_rev is not None:
            prior_rev = float(raw_prior_rev)
        elif is_franchise:
            prior_rev = budget * 2.5
        else:
            prior_rev = 0.0

        rows.append(
            {
                "budget": budget,
                "log_budget": float(np.log1p(budget)),
                "runtime": runtime,
                "budget_per_minute": budget / runtime,
                "release_year": float(release_year),
                "release_month": float(release_month),
                "is_franchise": 1.0 if is_franchise else 0.0,
                "prior_franchise_revenue": prior_rev,
                "log_prior_franchise_revenue": float(np.log1p(prior_rev)),
                "director_expected_revenue": dir_exp_rev,
                "log_director_expected_revenue": float(np.log1p(dir_exp_rev)),
                "director_peak_revenue": dir_peak_rev,
                "log_director_peak_revenue": float(np.log1p(dir_peak_rev)),
                "director_avg_rating": dir_avg_rat,
                "actor_expected_revenue": act_exp_rev,
                "log_actor_expected_revenue": float(np.log1p(act_exp_rev)),
                "actor_peak_revenue": act_peak_rev,
                "log_actor_peak_revenue": float(np.log1p(act_peak_rev)),
                "actor_avg_rating": act_avg_rat,
                "is_english": 1.0 if lang == "en" else 0.0,
                "primary_genre": primary_genre,
                "secondary_genre": secondary_genre,
                "release_season": get_release_season(release_month),
                "language_group": lang if lang in SUPPORTED_LANGUAGES else "other",
            }
        )

    return pd.DataFrame(rows, columns=ALL_MODEL_FEATURES)
