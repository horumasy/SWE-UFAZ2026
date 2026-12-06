"""Offline dataset preparation and model comparison script.

Design Pattern in this file (Bonus Rubric — Segment 4):
- Strategy Pattern (`ModelTrainingStrategy` and its  subclasses):
  - Problem solved: We need to train, preprocess, and compare four different
    regression algorithms (Ridge, Random Forest, Extra Trees, Gradient Boosting)
    across two targets (Box Office Revenue and Audience Rating) using identical
    MAE, RMSE, and R² evaluation logic without duplicating code or writing if logic.
  - Solution: Each algorithm is encapsulated in its own Strategy class sharing
    the `ModelTrainingStrategy` interface. `train_and_select_models()` loops
    over the strategies polymorphically and picks the highest-R² winner.

Usage:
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

# 12 well-known recent movies (2023-2026) excluded from training for fairer testing towards average movies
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


# Strategy Pattern: Interchangeable Regression Model Strategies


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
        # Log transform helps a linear model handle $100K to $2B revenue range
        return TransformedTargetRegressor(
            regressor=Ridge(alpha=10.0),
            func=np.log1p,
            inverse_func=np.expm1,
        )

    def create_rating_estimator(self) -> Any:
        return Ridge(alpha=10.0)


class RandomForestStrategy(ModelTrainingStrategy):
    """Ensemble of bagged decision trees (depth-capped to keep model < 5 MB)."""

    @property
    def name(self) -> str:
        return "Random Forest"

    def create_revenue_estimator(self) -> Any:
        return TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
            func=np.sqrt,
            inverse_func=np.square,
        )

    def create_rating_estimator(self) -> Any:
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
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
                max_depth=12,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
            func=np.sqrt,
            inverse_func=np.square,
        )

    def create_rating_estimator(self) -> Any:
        return ExtraTreesRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )


class GradientBoostingStrategy(ModelTrainingStrategy):
    """Histogram-based gradient boosted trees (fast, accurate, tiny file size)."""

    @property
    def name(self) -> str:
        return "HistGradientBoosting"

    def create_revenue_estimator(self) -> Any:
        return TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(
                max_iter=300,
                max_depth=6,
                learning_rate=0.05,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
            func=np.sqrt,
            inverse_func=np.square,
        )

    def create_rating_estimator(self) -> Any:
        return HistGradientBoostingRegressor(
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=20,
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


# Dataset Download & Cleaning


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


def load_and_clean_dataset(data_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, int]:
    """Join TMDB movies with genres and filter to verified theatrical films."""
    movies = _download_parquet_table("movies", data_dir=data_dir)
    genres = _download_parquet_table("genres", data_dir=data_dir)
    movie_genres = _download_parquet_table("movie_genres", data_dir=data_dir)

    raw_count = len(movies)

    mg_named = movie_genres.merge(genres, left_on="genre_id", right_on="id")
    genre_lists = mg_named.groupby("movie_id")["name"].apply(list).reset_index()
    df = movies.merge(genre_lists, left_on="id", right_on="movie_id", how="left")

    # Remove entries with missing ($0) budgets/revenues or low vote counts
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

    release_dt = pd.to_datetime(cleaned["release_date"])
    cleaned["release_year"] = release_dt.dt.year.astype(int)
    cleaned["release_month"] = release_dt.dt.month.astype(int)
    cleaned["primary_genre"] = cleaned["name"].apply(lambda g: g[0])
    cleaned["secondary_genre"] = cleaned["name"].apply(
        lambda g: g[1] if len(g) > 1 else None
    )
    cleaned["is_franchise"] = cleaned["collection_id"].notna()

    return cleaned.reset_index(drop=True), raw_count


def dataframe_to_raw_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame rows into standardized input dictionaries."""
    records = []
    for row in df.itertuples(index=False):
        records.append(
            {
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
            }
        )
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

    # Hold out the 12 recent movies before train/test split so there is zero leakage
    benchmark_keys = set(RECENT_BENCHMARK_TARGETS)
    is_benchmark = df_cleaned.apply(
        lambda r: (str(r["title"]), int(r["release_year"])) in benchmark_keys,
        axis=1,
    )
    benchmark_df = df_cleaned[is_benchmark].copy().reset_index(drop=True)
    modeling_df = df_cleaned[~is_benchmark].copy().reset_index(drop=True)

    X_all = build_feature_dataframe(dataframe_to_raw_records(modeling_df))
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
        # Train & evaluate Revenue pipeline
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

        # Train & evaluate Rating pipeline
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

    # Fit winning pipelines on the full modeling dataset (still excluding recent benchmark)
    final_revenue_pipeline = best_rev_strategy.build_revenue_pipeline()
    final_revenue_pipeline.fit(X_all, y_rev_all)

    final_rating_pipeline = best_rat_strategy.build_rating_pipeline()
    final_rating_pipeline.fit(X_all, y_rat_all)

    # Evaluate on the held-out recent movies (2023-2026)
    recent_benchmarks = []
    if not benchmark_df.empty:
        bench_records = dataframe_to_raw_records(benchmark_df)
        X_bench = build_feature_dataframe(bench_records)
        bench_rev_preds = np.maximum(final_revenue_pipeline.predict(X_bench), 1_000.0)
        bench_rat_preds = np.clip(final_rating_pipeline.predict(X_bench), 1.0, 10.0)

        for row, rec, pred_rev, pred_rat in zip(
            benchmark_df.itertuples(index=False),
            bench_records,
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

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": HF_DATASET_REPO,
            "raw_movies_count": raw_count or len(df_cleaned),
            "cleaned_theatrical_movies_count": len(df_cleaned),
            "modeling_movies_count": len(modeling_df),
            "recent_holdout_count": len(benchmark_df),
            "year_min": int(df_cleaned["release_year"].min()),
            "year_max": int(df_cleaned["release_year"].max()),
        },
        "best_revenue_model": best_rev_strategy.name,
        "best_rating_model": best_rat_strategy.name,
        "best_revenue_r2": revenue_comparison[best_rev_strategy.name]["r2"],
        "best_rating_r2": rating_comparison[best_rat_strategy.name]["r2"],
        "revenue_model_comparison": revenue_comparison,
        "rating_model_comparison": rating_comparison,
        "recent_movies_benchmark": recent_benchmarks,
    }

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "revenue_pipeline": final_revenue_pipeline,
        "rating_pipeline": final_rating_pipeline,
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
