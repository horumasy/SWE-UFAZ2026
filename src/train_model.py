"""Offline dataset preparation and model comparison script (Person 1 — ML).

Design Pattern in this file (Bonus Rubric — Segment 4):
- Strategy Pattern (`ModelTrainingStrategy` and its concrete subclasses):
  - Problem solved: We need to train, preprocess, and compare four different
    regression algorithms (Ridge, Random Forest, Extra Trees, Gradient Boosting)
    across two targets (Box Office Revenue and Audience Rating) using identical
    MAE, RMSE, and R² evaluation logic without duplicating code or writing big
    if/elif blocks.
  - Solution: Each algorithm is encapsulated in its own Strategy class sharing
    the `ModelTrainingStrategy` interface. `train_and_select_models()` loops
    over the strategies polymorphically and picks the highest-R² winner.

Usage (requires `pip install pyarrow` only on first raw dataset download):
    python -m src.train_model
"""

from abc import ABC, abstractmethod
import concurrent.futures
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Optional
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from features import (
    CATEGORICAL_FEATURES,
    NEUTRAL_ROI_MULTIPLE,
    NUMERIC_FEATURES,
    build_feature_dataframe,
)
from predictor import classify_box_office_tier, classify_rating_category
from schemas import format_currency

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = _HERE.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_OUTPUT_PATH = _HERE / "model.joblib"
METADATA_OUTPUT_PATH = _HERE / "model_metadata.json"

HF_DATASET_REPO = "NdeyeAidaNdour/tmdb-movies-2000-2026"

# 12 well-known recent movies (2023-2026) excluded from training for honest testing
RECENT_BENCHMARK_TARGETS = [
    ("Oppenheimer", 2023),
    ("Barbie", 2023),
    ("Dune: Part Two", 2024),
    ("Inside Out 2", 2024),
    ("Alien: Romulus", 2024),
    ("The Substance", 2024),
    ("Civil War", 2024),
    ("Furiosa: A Mad Max Saga", 2024),
    ("Joker: Folie à Deux", 2024),
    ("Wicked", 2024),
    ("Zootopia 2", 2025),
    ("The Odyssey", 2026),
]


def slugify(text: str) -> str:
    """Convert a movie title to a clean URL slug (e.g. 'dune-part-two')."""
    normalized = (
        text.lower()
        .replace("à", "a")
        .replace("é", "e")
        .replace("&", "and")
    )
    return re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numeric scaling & genre one-hot encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10,
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


# ---------------------------------------------------------------------------
# Strategy Pattern: Interchangeable Regression Model Strategies
# ---------------------------------------------------------------------------


class ModelTrainingStrategy(ABC):
    """Strategy interface implemented by every candidate ML algorithm."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Display name of the regression algorithm."""

    @abstractmethod
    def create_revenue_estimator(self) -> Any:
        """Create estimator for skewed USD box-office revenue."""

    @abstractmethod
    def create_rating_estimator(self) -> Any:
        """Create estimator for 1-10 audience rating."""

    def build_revenue_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", self.create_revenue_estimator()),
            ]
        )

    def build_rating_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", self.create_rating_estimator()),
            ]
        )


class RidgeRegressionStrategy(ModelTrainingStrategy):
    """Linear L2-regularized regression baseline."""

    @property
    def name(self) -> str:
        return "Ridge Regression"

    def create_revenue_estimator(self) -> Any:
        return TransformedTargetRegressor(
            regressor=Ridge(alpha=10.0),
            func=np.log1p,
            inverse_func=np.expm1,
        )

    def create_rating_estimator(self) -> Any:
        return Ridge(alpha=10.0)


class RandomForestStrategy(ModelTrainingStrategy):
    """Ensemble of bagged decision trees (depth-capped to keep model compact)."""

    @property
    def name(self) -> str:
        return "Random Forest"

    def create_revenue_estimator(self) -> Any:
        return TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=150,
                max_depth=13,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            ),
            func=np.sqrt,
            inverse_func=np.square,
        )

    def create_rating_estimator(self) -> Any:
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=13,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        )


class ExtraTreesStrategy(ModelTrainingStrategy):
    """Ensemble of randomized decision trees reducing variance on noisy features."""

    @property
    def name(self) -> str:
        return "Extra Trees"

    def create_revenue_estimator(self) -> Any:
        return TransformedTargetRegressor(
            regressor=ExtraTreesRegressor(
                n_estimators=150,
                max_depth=13,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            ),
            func=np.sqrt,
            inverse_func=np.square,
        )

    def create_rating_estimator(self) -> Any:
        return ExtraTreesRegressor(
            n_estimators=150,
            max_depth=13,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        )


class GradientBoostingStrategy(ModelTrainingStrategy):
    """Histogram-based gradient boosted trees using Poisson log-link for revenue."""

    @property
    def name(self) -> str:
        return "HistGradientBoosting"

    def create_revenue_estimator(self) -> Any:
        return HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=42,
        )

    def create_rating_estimator(self) -> Any:
        return HistGradientBoostingRegressor(
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=42,
        )


def get_default_strategies() -> list[ModelTrainingStrategy]:
    """Return the four candidate strategies to compare."""
    return [
        RidgeRegressionStrategy(),
        RandomForestStrategy(),
        ExtraTreesStrategy(),
        GradientBoostingStrategy(),
    ]


# ---------------------------------------------------------------------------
# Dataset Download, Cleaning & Leak-Free Historical Track Records
# ---------------------------------------------------------------------------


def _download_parquet_table(table_name: str, data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Download TMDB Parquet shards from Hugging Face (requires `pyarrow`)."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Reading raw Parquet shards requires `pyarrow`. "
            "Install it offline via `pip install pyarrow` before retraining."
        ) from exc

    table_dir = data_dir / table_name
    table_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(table_dir.glob("*.parquet"))

    if not shards:
        logger.info("Downloading '%s' table from %s ...", table_name, HF_DATASET_REPO)
        api_url = (
            f"https://huggingface.co/api/datasets/{HF_DATASET_REPO}/tree/main/data/{table_name}"
        )
        with urllib.request.urlopen(api_url, timeout=20) as resp:
            files_meta = json.loads(resp.read().decode("utf-8"))

        def _fetch_file(file_info: dict[str, Any]) -> Path:
            rel_path = file_info["path"]
            dest = table_dir / Path(rel_path).name
            if not dest.exists():
                dl_url = (
                    f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main/{rel_path}"
                )
                urllib.request.urlretrieve(dl_url, dest)
            return dest

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            shards = sorted(pool.map(_fetch_file, files_meta))

    return pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)


def add_chronological_history_features(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    float,
]:
    """Compute past-only director, lead-actor & franchise stats without data leakage."""
    df = df.sort_values("release_dt").reset_index(drop=True)
    global_mean_rating = round(float(df["vote_average"].mean()), 4)

    benchmark_keys = set(RECENT_BENCHMARK_TARGETS)
    director_history: dict[str, dict[str, Any]] = {}
    actor_history: dict[str, dict[str, Any]] = {}
    collection_history: dict[Any, list[float]] = {}

    dir_exp_rev, dir_peak_rev, dir_avg_rat = [], [], []
    act_exp_rev, act_peak_rev, act_avg_rat = [], [], []
    prior_coll_rev = []

    for row in df.itertuples(index=False):
        neutral_rev = float(row.budget) * NEUTRAL_ROI_MULTIPLE

        # 1. Director past track record
        director = (
            str(row.director).strip()
            if hasattr(row, "director") and pd.notna(row.director) and str(row.director).strip()
            else None
        )
        dir_key = director.lower() if director else None
        if dir_key and dir_key in director_history:
            stats = director_history[dir_key]
            count = stats["count"]
            dir_exp_rev.append((stats["sum_revenue"] + neutral_rev) / (count + 1.0))
            dir_peak_rev.append(max(stats["max_revenue"], neutral_rev))
            dir_avg_rat.append(
                (stats["sum_rating"] + 2.0 * global_mean_rating) / (count + 2.0)
            )
        else:
            dir_exp_rev.append(neutral_rev)
            dir_peak_rev.append(neutral_rev)
            dir_avg_rat.append(global_mean_rating)

        # 2. Lead actor(s) past track record
        actors_raw = getattr(row, "lead_actors", None)
        actors = (
            [str(a).strip() for a in actors_raw if str(a).strip()]
            if isinstance(actors_raw, (list, tuple))
            else []
        )
        known_actors = [actor_history[a.lower()] for a in actors if a.lower() in actor_history]
        if known_actors:
            exps = [(s["sum_revenue"] + neutral_rev) / (s["count"] + 1.0) for s in known_actors]
            peaks = [max(s["max_revenue"], neutral_rev) for s in known_actors]
            rats = [
                (s["sum_rating"] + 2.0 * global_mean_rating) / (s["count"] + 2.0)
                for s in known_actors
            ]
            act_exp_rev.append(float(np.mean(exps)))
            act_peak_rev.append(float(np.max(peaks)))
            act_avg_rat.append(float(np.mean(rats)))
        else:
            act_exp_rev.append(neutral_rev)
            act_peak_rev.append(neutral_rev)
            act_avg_rat.append(global_mean_rating)

        # 3. Prior franchise installment revenue
        coll_id = (
            row.collection_id
            if hasattr(row, "collection_id") and pd.notna(row.collection_id)
            else None
        )
        if coll_id is not None and coll_id in collection_history:
            prior_coll_rev.append(float(np.mean(collection_history[coll_id])))
        elif hasattr(row, "prior_franchise_revenue") and pd.notna(row.prior_franchise_revenue):
            prior_coll_rev.append(float(row.prior_franchise_revenue))
        else:
            prior_coll_rev.append(0.0)

        # Keep held-out recent benchmark movies strictly out of lookup histories
        if (str(row.title), int(row.release_year)) in benchmark_keys:
            continue

        rev = float(row.revenue)
        rat = float(row.vote_average)

        if dir_key and director:
            entry = director_history.setdefault(
                dir_key,
                {
                    "display_name": director,
                    "count": 0.0,
                    "sum_revenue": 0.0,
                    "max_revenue": 0.0,
                    "sum_rating": 0.0,
                },
            )
            entry["count"] += 1.0
            entry["sum_revenue"] += rev
            entry["max_revenue"] = max(entry["max_revenue"], rev)
            entry["sum_rating"] += rat

        for actor in actors:
            akey = actor.lower()
            entry = actor_history.setdefault(
                akey,
                {
                    "display_name": actor,
                    "count": 0.0,
                    "sum_revenue": 0.0,
                    "max_revenue": 0.0,
                    "sum_rating": 0.0,
                },
            )
            entry["count"] += 1.0
            entry["sum_revenue"] += rev
            entry["max_revenue"] = max(entry["max_revenue"], rev)
            entry["sum_rating"] += rat

        if coll_id is not None:
            collection_history.setdefault(coll_id, []).append(rev)

    df = df.copy()
    df["director_expected_revenue"] = dir_exp_rev
    df["director_peak_revenue"] = dir_peak_rev
    df["director_avg_rating"] = dir_avg_rat
    df["actor_expected_revenue"] = act_exp_rev
    df["actor_peak_revenue"] = act_peak_rev
    df["actor_avg_rating"] = act_avg_rat
    df["prior_franchise_revenue"] = prior_coll_rev

    return df, director_history, actor_history, global_mean_rating


def load_and_clean_dataset(data_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, int]:
    """Join TMDB movies with genres, directors & top-2 actors for theatrical films."""
    movies = _download_parquet_table("movies", data_dir=data_dir)
    genres = _download_parquet_table("genres", data_dir=data_dir)
    movie_genres = _download_parquet_table("movie_genres", data_dir=data_dir)
    people = _download_parquet_table("people", data_dir=data_dir)[["id", "name"]]
    credits = _download_parquet_table("credits", data_dir=data_dir)

    raw_count = len(movies)

    mg_named = movie_genres.merge(genres, left_on="genre_id", right_on="id")
    genre_lists = mg_named.groupby("movie_id")["name"].apply(list).reset_index()
    df = movies.merge(genre_lists, left_on="id", right_on="movie_id", how="left")

    cleaned = df[
        (df["status"] == "Released")
        & (df["budget"] >= 100_000)
        & (df["budget"] <= 450_000_000)
        & (df["revenue"] >= 100_000)
        & (df["runtime"] >= 45)
        & (df["runtime"] <= 260)
        & (df["vote_count"] >= 50)
        & (df["name"].notna())
        & (df["release_date"].notna())
    ].copy()

    valid_ids = set(cleaned["id"])
    credits_named = credits[credits["movie_id"].isin(valid_ids)].merge(
        people, left_on="person_id", right_on="id"
    )

    directors = (
        credits_named[
            (credits_named["type"] == "crew") & (credits_named["job"] == "Director")
        ]
        .drop_duplicates("movie_id")[["movie_id", "name"]]
        .rename(columns={"name": "director"})
    )

    top_actors = (
        credits_named[credits_named["type"] == "cast"]
        .sort_values("order")
        .groupby("movie_id")["name"]
        .apply(lambda names: list(names)[:2])
        .reset_index()
        .rename(columns={"name": "lead_actors"})
    )

    cleaned = cleaned.merge(
        directors, left_on="id", right_on="movie_id", how="left"
    ).drop(columns=["movie_id"], errors="ignore")
    cleaned = cleaned.merge(
        top_actors, left_on="id", right_on="movie_id", how="left"
    ).drop(columns=["movie_id"], errors="ignore")

    cleaned["release_dt"] = pd.to_datetime(cleaned["release_date"])
    cleaned["release_year"] = cleaned["release_dt"].dt.year.astype(int)
    cleaned["release_month"] = cleaned["release_dt"].dt.month.astype(int)
    cleaned["primary_genre"] = cleaned["name"].apply(lambda g: g[0])
    cleaned["secondary_genre"] = cleaned["name"].apply(
        lambda g: g[1] if len(g) > 1 else None
    )
    cleaned["is_franchise"] = cleaned["collection_id"].notna()

    return cleaned.reset_index(drop=True), raw_count


def dataframe_to_raw_records(
    df: pd.DataFrame, include_precomputed_history: bool = True
) -> list[dict[str, Any]]:
    """Convert DataFrame rows into standardized input dictionaries."""
    records = []
    for row in df.itertuples(index=False):
        director_val = (
            str(row.director)
            if hasattr(row, "director") and pd.notna(row.director)
            else None
        )
        actors_raw = getattr(row, "lead_actors", None)
        actors_val = (
            [str(a) for a in actors_raw]
            if isinstance(actors_raw, (list, tuple))
            else []
        )
        prior_rev = (
            float(row.prior_franchise_revenue)
            if hasattr(row, "prior_franchise_revenue") and pd.notna(row.prior_franchise_revenue)
            else 0.0
        )
        rec: dict[str, Any] = {
            "title": str(row.title),
            "budget": float(row.budget),
            "primary_genre": str(row.primary_genre),
            "secondary_genre": (
                str(row.secondary_genre) if pd.notna(row.secondary_genre) else None
            ),
            "runtime": float(row.runtime),
            "release_month": int(row.release_month),
            "release_year": int(row.release_year),
            "original_language": str(row.original_language),
            "is_franchise": bool(row.is_franchise),
            "director": director_val,
            "lead_actors": actors_val,
            "prior_franchise_revenue": prior_rev if prior_rev > 0 else None,
        }
        if include_precomputed_history and hasattr(row, "director_expected_revenue"):
            rec["director_expected_revenue"] = float(row.director_expected_revenue)
            rec["director_peak_revenue"] = float(row.director_peak_revenue)
            rec["director_avg_rating"] = float(row.director_avg_rating)
            rec["actor_expected_revenue"] = float(row.actor_expected_revenue)
            rec["actor_peak_revenue"] = float(row.actor_peak_revenue)
            rec["actor_avg_rating"] = float(row.actor_avg_rating)
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Evaluation Metrics (MAE, RMSE, R²) & Model Selection
# ---------------------------------------------------------------------------


def evaluate_revenue_predictions(
    y_true: np.ndarray, y_pred_raw: np.ndarray
) -> dict[str, float]:
    """Calculate MAE, RMSE, and R² for Box Office Revenue predictions."""
    y_pred = np.maximum(y_pred_raw, 1_000.0)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_rating_predictions(
    y_true: np.ndarray, y_pred_raw: np.ndarray
) -> dict[str, float]:
    """Calculate MAE, RMSE, and R² for 1-10 Audience Rating predictions."""
    y_pred = np.clip(y_pred_raw, 1.0, 10.0)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_and_select_models(
    df_cleaned: pd.DataFrame,
    raw_count: int = 0,
    strategies: Optional[list[ModelTrainingStrategy]] = None,
    output_model_path: Path = MODEL_OUTPUT_PATH,
    output_metadata_path: Path = METADATA_OUTPUT_PATH,
) -> dict[str, Any]:
    """Compare all strategies, pick best models by R², test recent movies, and save."""
    candidate_strategies = strategies or get_default_strategies()

    work_df = df_cleaned.copy()
    if "release_dt" not in work_df.columns:
        work_df["release_dt"] = pd.to_datetime(
            work_df["release_year"].astype(str)
            + "-"
            + work_df["release_month"].astype(str).str.zfill(2)
            + "-01"
        )

    enriched_df, director_lookup, actor_lookup, global_mean_rating = (
        add_chronological_history_features(work_df)
    )

    benchmark_keys = set(RECENT_BENCHMARK_TARGETS)
    is_benchmark = enriched_df.apply(
        lambda r: (str(r["title"]), int(r["release_year"])) in benchmark_keys,
        axis=1,
    )
    benchmark_df = enriched_df[is_benchmark].copy().reset_index(drop=True)
    modeling_df = enriched_df[~is_benchmark].copy().reset_index(drop=True)

    X_all = build_feature_dataframe(
        dataframe_to_raw_records(modeling_df, include_precomputed_history=True),
        director_lookup=director_lookup,
        actor_lookup=actor_lookup,
        global_mean_rating=global_mean_rating,
    )
    y_rev_all = modeling_df["revenue"].to_numpy(dtype=float)
    y_rat_all = modeling_df["vote_average"].to_numpy(dtype=float)

    X_train, X_test, y_rev_train, y_rev_test, y_rat_train, y_rat_test = train_test_split(
        X_all,
        y_rev_all,
        y_rat_all,
        test_size=0.20,
        random_state=42,
    )

    revenue_comparison: dict[str, dict[str, float]] = {}
    rating_comparison: dict[str, dict[str, float]] = {}

    best_rev_strategy: Optional[ModelTrainingStrategy] = None
    best_rev_r2 = -float("inf")

    best_rat_strategy: Optional[ModelTrainingStrategy] = None
    best_rat_r2 = -float("inf")

    logger.info("Evaluating %d ML strategies on 20%% test split...", len(candidate_strategies))
    for strategy in candidate_strategies:
        rev_pipe = strategy.build_revenue_pipeline()
        rev_pipe.fit(X_train, y_rev_train)
        rev_metrics = evaluate_revenue_predictions(y_rev_test, rev_pipe.predict(X_test))
        revenue_comparison[strategy.name] = rev_metrics

        logger.info(
            "[Revenue] %-22s | MAE: %s | RMSE: %s | R²: %.4f",
            strategy.name,
            format_currency(rev_metrics["mae"]),
            format_currency(rev_metrics["rmse"]),
            rev_metrics["r2"],
        )
        if rev_metrics["r2"] > best_rev_r2:
            best_rev_r2 = rev_metrics["r2"]
            best_rev_strategy = strategy

        rat_pipe = strategy.build_rating_pipeline()
        rat_pipe.fit(X_train, y_rat_train)
        rat_metrics = evaluate_rating_predictions(y_rat_test, rat_pipe.predict(X_test))
        rating_comparison[strategy.name] = rat_metrics

        logger.info(
            "[Rating]  %-22s | MAE: %.4f | RMSE: %.4f | R²: %.4f",
            strategy.name,
            rat_metrics["mae"],
            rat_metrics["rmse"],
            rat_metrics["r2"],
        )
        if rat_metrics["r2"] > best_rat_r2:
            best_rat_r2 = rat_metrics["r2"]
            best_rat_strategy = strategy

    assert best_rev_strategy is not None and best_rat_strategy is not None
    logger.info(
        "Best Models Selected -> Revenue: %s (R²=%.4f) | Rating: %s (R²=%.4f)",
        best_rev_strategy.name,
        best_rev_r2,
        best_rat_strategy.name,
        best_rat_r2,
    )

    final_revenue_pipeline = best_rev_strategy.build_revenue_pipeline()
    final_revenue_pipeline.fit(X_all, y_rev_all)

    final_rating_pipeline = best_rat_strategy.build_rating_pipeline()
    final_rating_pipeline.fit(X_all, y_rat_all)

    recent_benchmarks = []
    if not benchmark_df.empty:
        clean_bench_inputs = dataframe_to_raw_records(
            benchmark_df, include_precomputed_history=False
        )
        X_bench = build_feature_dataframe(
            clean_bench_inputs,
            director_lookup=director_lookup,
            actor_lookup=actor_lookup,
            global_mean_rating=global_mean_rating,
        )
        bench_rev_preds = np.maximum(final_revenue_pipeline.predict(X_bench), 1_000.0)
        bench_rat_preds = np.clip(final_rating_pipeline.predict(X_bench), 1.0, 10.0)

        for row, rec, pred_rev, pred_rat in zip(
            benchmark_df.itertuples(index=False),
            clean_bench_inputs,
            bench_rev_preds,
            bench_rat_preds,
        ):
            actual_rev = float(row.revenue)
            pred_rev_f = round(float(pred_rev), 2)
            pred_rat_f = round(float(pred_rat), 2)
            actual_roi = round(actual_rev / float(row.budget), 2)
            pred_roi = round(pred_rev_f / float(row.budget), 2)

            recent_benchmarks.append(
                {
                    "slug": slugify(str(row.title)),
                    "title": str(row.title),
                    "release_year": int(row.release_year),
                    "input": rec,
                    "actual_revenue": actual_rev,
                    "actual_revenue_formatted": format_currency(actual_rev),
                    "predicted_revenue": pred_rev_f,
                    "predicted_revenue_formatted": format_currency(pred_rev_f),
                    "actual_roi_multiple": actual_roi,
                    "predicted_roi_multiple": pred_roi,
                    "actual_tier": classify_box_office_tier(actual_roi),
                    "predicted_tier": classify_box_office_tier(pred_roi),
                    "actual_rating": round(float(row.vote_average), 2),
                    "predicted_rating": pred_rat_f,
                    "rating_category": classify_rating_category(pred_rat_f),
                }
            )

        recent_benchmarks.sort(
            key=lambda item: (item["release_year"], item["actual_revenue"]),
            reverse=True,
        )

    top_directors = [
        info["display_name"]
        for info in sorted(
            director_lookup.values(),
            key=lambda d: d["sum_revenue"],
            reverse=True,
        )[:100]
    ]
    top_actors = [
        info["display_name"]
        for info in sorted(
            actor_lookup.values(),
            key=lambda a: a["sum_revenue"],
            reverse=True,
        )[:150]
    ]

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": HF_DATASET_REPO,
            "raw_movies_count": raw_count or len(df_cleaned),
            "cleaned_theatrical_movies_count": len(df_cleaned),
            "modeling_movies_count": len(modeling_df),
            "recent_holdout_count": len(benchmark_df),
            "known_directors_count": len(director_lookup),
            "known_actors_count": len(actor_lookup),
            "year_min": int(df_cleaned["release_year"].min()),
            "year_max": int(df_cleaned["release_year"].max()),
        },
        "best_revenue_model": best_rev_strategy.name,
        "best_rating_model": best_rat_strategy.name,
        "best_revenue_r2": revenue_comparison[best_rev_strategy.name]["r2"],
        "best_rating_r2": rating_comparison[best_rat_strategy.name]["r2"],
        "revenue_model_comparison": revenue_comparison,
        "rating_model_comparison": rating_comparison,
        "top_directors": top_directors,
        "top_actors": top_actors,
        "recent_movies_benchmark": recent_benchmarks,
    }

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "revenue_pipeline": final_revenue_pipeline,
        "rating_pipeline": final_rating_pipeline,
        "director_lookup": director_lookup,
        "actor_lookup": actor_lookup,
        "global_mean_rating": global_mean_rating,
        "metadata": metadata,
    }
    joblib.dump(bundle, output_model_path, compress=3)

    with output_metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    size_mb = output_model_path.stat().st_size / (1024 * 1024)
    logger.info("Saved model bundle to %s (%.2f MB)", output_model_path, size_mb)
    return metadata


def main() -> None:
    df_cleaned, raw_count = load_and_clean_dataset()
    metadata = train_and_select_models(df_cleaned, raw_count=raw_count)

    print("\n=== RECENT MOVIES OUT-OF-SAMPLE BENCHMARK (2023-2026) ===")
    header = f"{'Title':26s} | {'Year':4s} | {'Budget':8s} | {'Actual Rev':10s} | {'Pred Rev':10s} | {'Act/Pred Rating'}"
    print(header)
    print("-" * len(header))
    for item in metadata["recent_movies_benchmark"]:
        bud = format_currency(item["input"]["budget"])
        print(
            f"{item['title'][:26]:26s} | {item['release_year']:4d} | {bud:8s} | "
            f"{item['actual_revenue_formatted']:10s} | {item['predicted_revenue_formatted']:10s} | "
            f"{item['actual_rating']:.2f} vs {item['predicted_rating']:.2f}"
        )


if __name__ == "__main__":
    main()
