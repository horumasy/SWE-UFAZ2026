"""Automated unit and integration tests for the Flask backend (`src/app.py`).

Covers:
1. Application Factory & Dependency Injection (`create_app(predictor=...)`)
2. Static and dynamic routes (`/`, `/predict`, `/movies`, `/movies/<slug>`, `/health`)
3. HTML form processing, optional fields, and validation error handling (400)
4. JSON prediction API (`/api/predict`) validation and response contract
5. Health check behavior (200 healthy vs 503 unhealthy / missing model)
6. End-to-end integration with the real trained ML model (`src/model.joblib`)
"""

from pathlib import Path
import shutil
from typing import Any, Optional

import pytest

from app import create_app
from predictor import ModelNotFoundError
from schemas import (
    SUPPORTED_GENRES,
    SUPPORTED_LANGUAGES,
    MovieInput,
)

REPO_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "src" / "templates"

FALLBACK_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head><title>Movie Success Predictor</title></head>
<body>
  <h1>Movie Success Predictor</h1>
  {% if error %}
  <div class="alert-error" role="alert">{{ error }}</div>
  {% endif %}
  <form action="/predict" method="post">
    <input name="title" value="{{ form_data.get('title', '') }}">
    <input name="budget" value="{{ form_data.get('budget', '') }}">
    <select name="primary_genre">
      {% for g in genres %}<option value="{{ g }}">{{ g }}</option>{% endfor %}
    </select>
    <select name="original_language">
      {% for code, label in languages.items() %}<option value="{{ code }}">{{ label }}</option>{% endfor %}
    </select>
  </form>
</body>
</html>
"""

FALLBACK_RESULT_HTML = """<!DOCTYPE html>
<html lang="en">
<head><title>Prediction Result</title></head>
<body>
  <h1>{{ result.title }}</h1>
  <p class="revenue">{{ result.predicted_revenue_formatted }}</p>
  <p class="profit">{{ result.estimated_profit_formatted }}</p>
  <p class="roi">{{ result.roi_multiple }}x</p>
  <p class="tier">{{ result.success_tier }}</p>
  <p class="rating">{{ result.predicted_rating }}/10</p>
  <p class="verdict">{{ result.overall_verdict }}</p>
</body>
</html>
"""


class FakePredictor:
    """Lightweight deterministic predictor injected via Dependency Injection."""

    def __init__(
        self,
        *,
        healthy: bool = True,
        fail_with: Optional[Exception] = None,
    ) -> None:
        self._healthy = healthy
        self._fail_with = fail_with
        self.received_payloads: list[dict[str, Any]] = []

    def is_healthy(self) -> bool:
        if self._fail_with is not None:
            raise self._fail_with
        return self._healthy

    def get_metadata(self) -> dict[str, Any]:
        return {
            "best_revenue_model": "FakeForest",
            "best_rating_model": "FakeTrees",
            "best_revenue_r2": 0.70,
            "best_rating_r2": 0.35,
            "supported_genres": list(SUPPORTED_GENRES),
            "supported_languages": dict(SUPPORTED_LANGUAGES),
            "top_directors": ["Christopher Nolan", "Denis Villeneuve"],
        }

    def get_recent_movies(self) -> list[dict[str, Any]]:
        return [
            {
                "slug": "dune-part-two",
                "title": "Dune: Part Two",
                "release_year": 2024,
                "actual_revenue": 714444358.0,
                "predicted_revenue": 510000000.0,
            },
            {
                "slug": "oppenheimer",
                "title": "Oppenheimer",
                "release_year": 2023,
                "actual_revenue": 975000000.0,
                "predicted_revenue": 420000000.0,
            },
        ]

    def get_recent_movie_by_slug(self, slug: str) -> Optional[dict[str, Any]]:
        target = slug.strip().lower()
        for movie in self.get_recent_movies():
            if movie["slug"] == target:
                return movie
        return None

    def predict(self, movie_data: dict[str, Any]) -> dict[str, Any]:
        self.received_payloads.append(dict(movie_data))
        if self._fail_with is not None:
            raise self._fail_with

        # Reuse real schema validation so validation rules stay identical.
        movie = MovieInput.from_dict(movie_data)
        predicted_revenue = round(movie.budget * 3.0, 2)
        estimated_profit = round(predicted_revenue - movie.budget, 2)
        return {
            "title": movie.title,
            "predicted_revenue": predicted_revenue,
            "predicted_revenue_formatted": f"${predicted_revenue / 1_000_000:.2f}M",
            "estimated_profit": estimated_profit,
            "estimated_profit_formatted": f"${estimated_profit / 1_000_000:.2f}M",
            "roi_multiple": 3.0,
            "roi_percentage": 200.0,
            "success_tier": "Commercial Hit",
            "predicted_rating": 7.45,
            "rating_category": "Positive Reception",
            "overall_verdict": f"'{movie.title}' projects as a commercial hit (3.00x ROI).",
            "input_summary": movie.to_dict(),
            "model_info": {
                "revenue_model": "FakeForest",
                "rating_model": "FakeTrees",
                "revenue_r2": 0.70,
                "rating_r2": 0.35,
            },
        }


@pytest.fixture()
def resolved_template_dir(tmp_path: Path) -> Optional[Path]:
    """Use real `src/templates` when complete, or synthesize missing HTML templates.

    This keeps backend CI green even before frontend PRs merge both
    `index.html` and `result.html`, while automatically exercising the real
    templates as soon as they exist in `src/templates/`.
    """
    real_index = REPO_TEMPLATES_DIR / "index.html"
    real_result = REPO_TEMPLATES_DIR / "result.html"

    if real_index.exists() and real_result.exists():
        return None

    templates_dir = tmp_path / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)

    if real_index.exists():
        shutil.copy2(real_index, templates_dir / "index.html")
    else:
        (templates_dir / "index.html").write_text(FALLBACK_INDEX_HTML, encoding="utf-8")

    if real_result.exists():
        shutil.copy2(real_result, templates_dir / "result.html")
    else:
        (templates_dir / "result.html").write_text(FALLBACK_RESULT_HTML, encoding="utf-8")

    return templates_dir


@pytest.fixture()
def fake_predictor() -> FakePredictor:
    return FakePredictor()


@pytest.fixture()
def client(fake_predictor: FakePredictor, resolved_template_dir: Optional[Path]):
    app = create_app(
        predictor=fake_predictor,
        test_config={"TESTING": True},
        template_folder=resolved_template_dir,
    )
    return app.test_client()


@pytest.fixture()
def real_client(resolved_template_dir: Optional[Path]):
    """Integration test client wired to the real `MoviePredictor` singleton."""
    app = create_app(
        test_config={"TESTING": True},
        template_folder=resolved_template_dir,
    )
    return app.test_client()


# ---------------------------------------------------------------------------
# Static Routes & Health Checks
# ---------------------------------------------------------------------------


def test_index_route_renders_form(client) -> None:
    """GET / must return 200 and render the movie input form."""
    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'action="/predict"' in html
    assert "Science Fiction" in html
    assert "English" in html


def test_health_endpoint_returns_200_when_healthy(client) -> None:
    """GET /health must return 200 OK with model metadata when healthy."""
    response = client.get("/health")
    data = response.get_json()

    assert response.status_code == 200
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["revenue_model"] == "FakeForest"
    assert data["rating_model"] == "FakeTrees"


def test_health_endpoint_returns_503_when_unhealthy(
    resolved_template_dir: Optional[Path],
) -> None:
    """GET /health must return 503 when the predictor reports unhealthy."""
    app = create_app(
        predictor=FakePredictor(healthy=False),
        test_config={"TESTING": True},
        template_folder=resolved_template_dir,
    )
    response = app.test_client().get("/health")
    data = response.get_json()

    assert response.status_code == 503
    assert data["status"] == "unhealthy"
    assert data["model_loaded"] is False


def test_health_endpoint_returns_503_when_model_missing(
    resolved_template_dir: Optional[Path],
) -> None:
    """GET /health must catch ModelNotFoundError and respond with 503."""
    app = create_app(
        predictor=FakePredictor(fail_with=ModelNotFoundError("model.joblib missing")),
        test_config={"TESTING": True},
        template_folder=resolved_template_dir,
    )
    response = app.test_client().get("/health")
    data = response.get_json()

    assert response.status_code == 503
    assert data["status"] == "unhealthy"
    assert data["model_loaded"] is False
    assert "model.joblib missing" in data["error"]


# ---------------------------------------------------------------------------
# Form Submission & Prediction Flow (`POST /predict` & `GET /predict`)
# ---------------------------------------------------------------------------


def test_get_predict_redirects_to_index(client) -> None:
    """GET /predict should redirect users cleanly back to the input form."""
    response = client.get("/predict", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/")


def test_post_predict_valid_form_renders_result(
    client, fake_predictor: FakePredictor
) -> None:
    """Valid POST /predict must invoke the predictor and render result.html."""
    form_payload = {
        "title": "Galactic Horizon",
        "budget": "150000000",
        "primary_genre": "Science Fiction",
        "secondary_genre": "Action",
        "runtime": "142",
        "release_month": "7",
        "release_year": "2025",
        "original_language": "en",
        "director": "Denis Villeneuve",
        "lead_actors": "Timothée Chalamet, Zendaya",
        "is_franchise": "on",
        "prior_franchise_revenue": "402000000",
    }
    response = client.post("/predict", data=form_payload)
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Galactic Horizon" in html
    assert "$450.00M" in html
    assert "Commercial Hit" in html
    assert "7.45" in html
    assert len(fake_predictor.received_payloads) == 1
    assert fake_predictor.received_payloads[0]["director"] == "Denis Villeneuve"


def test_post_predict_accepts_formatted_budget_and_aliases(client) -> None:
    """Currency-formatted budgets and genre aliases ('sci-fi') must succeed."""
    response = client.post(
        "/predict",
        data={
            "title": "Neon Echoes",
            "budget": "$50,000,000",
            "primary_genre": "sci-fi",
            "runtime": "115",
            "release_month": "11",
            "release_year": "2026",
        },
    )
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Neon Echoes" in html
    assert "$150.00M" in html


@pytest.mark.parametrize(
    "bad_form,expected_snippet",
    [
        ({"title": "No Budget", "primary_genre": "Action"}, "required"),
        ({"title": "Bad Text", "budget": "abc", "primary_genre": "Action"}, "valid number"),
        ({"title": "Negative", "budget": "-10000", "primary_genre": "Action"}, "Budget must be between"),
        ({"title": "Zero", "budget": "0", "primary_genre": "Action"}, "Budget must be between"),
        ({"title": "Huge", "budget": "9000000000", "primary_genre": "Action"}, "Budget must be between"),
        ({"title": "No Genre", "budget": "10000000", "primary_genre": "   "}, "Primary genre cannot be empty"),
        ({"title": "Too Short", "budget": "10000000", "primary_genre": "Drama", "runtime": "15"}, "Runtime must be between"),
        ({"title": "Too Long", "budget": "10000000", "primary_genre": "Drama", "runtime": "500"}, "Runtime must be between"),
        ({"title": "Bad Month", "budget": "10000000", "primary_genre": "Drama", "release_month": "13"}, "Release month must be"),
        ({"title": "Float Month", "budget": "10000000", "primary_genre": "Drama", "release_month": "6.5"}, "whole integer"),
        ({"title": "Old Year", "budget": "10000000", "primary_genre": "Drama", "release_year": "1950"}, "Release year must be"),
        ({"title": "Bad Bool", "budget": "10000000", "primary_genre": "Drama", "is_franchise": "maybe"}, "boolean value"),
    ],
)
def test_post_predict_invalid_input_returns_400_and_preserves_form(
    client, bad_form: dict[str, str], expected_snippet: str
) -> None:
    """Invalid form submissions must return 400 with error banner and sticky input."""
    response = client.post("/predict", data=bad_form)
    html = response.get_data(as_text=True)

    assert response.status_code == 400
    assert expected_snippet in html
    assert bad_form["title"] in html


def test_post_predict_unexpected_error_returns_500(
    resolved_template_dir: Optional[Path],
) -> None:
    """Unexpected backend failures must return 500 without leaking tracebacks."""
    app = create_app(
        predictor=FakePredictor(fail_with=RuntimeError("disk exploded")),
        test_config={"TESTING": True},
        template_folder=resolved_template_dir,
    )
    response = app.test_client().post(
        "/predict",
        data={"title": "Crash Test", "budget": "20000000", "primary_genre": "Action"},
    )
    html = response.get_data(as_text=True)

    assert response.status_code == 500
    assert "unexpected server error" in html.lower()
    assert "disk exploded" not in html


# ---------------------------------------------------------------------------
# Dynamic Benchmark Routes (`GET /movies` & `GET /movies/<slug>`)
# ---------------------------------------------------------------------------


def test_list_benchmark_movies_returns_json(client) -> None:
    """GET /movies must return the list of held-out benchmark films."""
    response = client.get("/movies")
    data = response.get_json()

    assert response.status_code == 200
    assert data["count"] == 2
    slugs = [m["slug"] for m in data["movies"]]
    assert "dune-part-two" in slugs


def test_dynamic_movie_slug_route_returns_200_and_404(client) -> None:
    """GET /movies/<slug> must return 200 for known slugs and 404 otherwise."""
    found = client.get("/movies/dune-part-two")
    assert found.status_code == 200
    assert found.get_json()["title"] == "Dune: Part Two"

    missing = client.get("/movies/non-existent-movie")
    assert missing.status_code == 404
    assert "not found" in missing.get_json()["error"].lower()


# ---------------------------------------------------------------------------
# JSON API (`POST /api/predict`) & Error Handlers
# ---------------------------------------------------------------------------


def test_api_predict_valid_json_returns_prediction_contract(client) -> None:
    """POST /api/predict with valid JSON must return 200 and full result dict."""
    response = client.post(
        "/api/predict",
        json={
            "title": "Starfall",
            "budget": 80_000_000,
            "primary_genre": "Action",
            "runtime": 130,
            "release_month": 6,
            "release_year": 2026,
            "is_franchise": True,
        },
    )
    data = response.get_json()

    assert response.status_code == 200
    assert data["title"] == "Starfall"
    assert data["predicted_revenue"] == 240_000_000.0
    assert data["roi_multiple"] == 3.0
    assert data["success_tier"] == "Commercial Hit"


def test_api_predict_rejects_invalid_json_and_invalid_values(client) -> None:
    """POST /api/predict must return 400 on malformed JSON or invalid fields."""
    bad_body = client.post("/api/predict", data="not-json", content_type="application/json")
    assert bad_body.status_code == 400
    assert "valid json object" in bad_body.get_json()["error"].lower()

    list_body = client.post("/api/predict", json=[1, 2, 3])
    assert list_body.status_code == 400

    bad_fields = client.post(
        "/api/predict",
        json={"budget": -500, "primary_genre": "Drama"},
    )
    assert bad_fields.status_code == 400
    assert "Budget must be between" in bad_fields.get_json()["error"]


def test_unknown_route_and_wrong_method_error_handlers(client) -> None:
    """Unknown paths return 404 JSON and unsupported methods return 405 JSON."""
    res_404 = client.get("/this-route-does-not-exist")
    assert res_404.status_code == 404
    assert "error" in res_404.get_json()

    res_405 = client.delete("/health")
    assert res_405.status_code == 405
    assert "error" in res_405.get_json()


# ---------------------------------------------------------------------------
# End-to-End Integration Tests with Real Trained ML Model (`src/model.joblib`)
# ---------------------------------------------------------------------------


def test_real_ml_integration_health_form_api_and_benchmarks(real_client) -> None:
    """Full end-to-end check connecting Flask routes to the real ML Singleton."""
    health = real_client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["model_loaded"] is True

    form_res = real_client.post(
        "/predict",
        data={
            "title": "Dune: Part Two",
            "budget": "190000000",
            "primary_genre": "Science Fiction",
            "secondary_genre": "Adventure",
            "runtime": "167",
            "release_month": "2",
            "release_year": "2024",
            "original_language": "en",
            "director": "Denis Villeneuve",
            "lead_actors": "Timothée Chalamet, Zendaya",
            "is_franchise": "on",
            "prior_franchise_revenue": "410668500",
        },
    )
    assert form_res.status_code == 200
    assert "Dune: Part Two" in form_res.get_data(as_text=True)

    api_res = real_client.post(
        "/api/predict",
        json={
            "title": "Oppenheimer",
            "budget": 100_000_000,
            "primary_genre": "Drama",
            "secondary_genre": "History",
            "runtime": 181,
            "release_month": 7,
            "release_year": 2023,
            "director": "Christopher Nolan",
        },
    )
    api_data = api_res.get_json()
    assert api_res.status_code == 200
    assert api_data["predicted_revenue"] > 1_000.0
    assert 1.0 <= api_data["predicted_rating"] <= 10.0

    bench_res = real_client.get("/movies/dune-part-two")
    assert bench_res.status_code == 200
    assert bench_res.get_json()["title"] == "Dune: Part Two"
