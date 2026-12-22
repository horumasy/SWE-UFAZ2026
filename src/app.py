"""Flask web application for the Movie Success Predictor (Person 2 — Backend).

Architectural Pattern:
- Application Factory & Dependency Injection (`create_app(predictor=None)`):
  Instantiates and configures the Flask app inside a factory function so
  automated tests can inject lightweight mock predictors and isolated
  configurations without starting a live HTTP server or mutating global state.

Routes:
- `GET /`                : Static landing page & pre-release movie input form.
- `POST /predict`        : Form submission handler returning `result.html` or
                           re-rendering `index.html` with a 400 validation error.
- `GET /predict`         : Redirects back to the main form (`/`).
- `GET /movies`          : Lists held-out benchmark movies (JSON).
- `GET /movies/<slug>`   : Dynamic route returning a single benchmark movie (JSON).
- `POST /api/predict`    : JSON prediction API endpoint.
- `GET /health`          : Service & ML model health check (Render / UptimeRobot).
"""

import logging
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

from flask import Flask, jsonify, redirect, render_template, request, url_for

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from predictor import ModelNotFoundError, get_predictor
from schemas import SUPPORTED_GENRES, SUPPORTED_LANGUAGES, InvalidMovieInputError

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure structured root logging once for local runs and Render Logs."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def _get_form_context(
    predictor: Any,
    form_data: Optional[Mapping[str, Any]] = None,
    error: Optional[str] = None,
) -> dict[str, Any]:
    """Build template context matching `src/templates/index.html`."""
    metadata: dict[str, Any] = {}
    if predictor is not None and hasattr(predictor, "get_metadata"):
        try:
            metadata = predictor.get_metadata() or {}
        except Exception:
            logger.exception("Failed to read predictor metadata; falling back to defaults.")

    genres = metadata.get("supported_genres") or list(SUPPORTED_GENRES)
    languages = metadata.get("supported_languages") or dict(SUPPORTED_LANGUAGES)
    directors = metadata.get("top_directors") or []

    return {
        "genres": genres,
        "languages": languages,
        "directors": directors,
        "form_data": dict(form_data) if form_data else {},
        "error": error,
    }


def create_app(
    predictor: Optional[Any] = None,
    test_config: Optional[dict[str, Any]] = None,
    template_folder: Optional[str | Path] = None,
    static_folder: Optional[str | Path] = None,
) -> Flask:
    """Application Factory creating a configured Flask instance.

    Args:
        predictor: Optional predictor object injected for testing. When omitted,
            the shared Singleton from `get_predictor()` is resolved lazily.
        test_config: Optional Flask config dictionary overrides.
        template_folder: Optional custom Jinja templates directory.
        static_folder: Optional custom static assets directory.
    """
    configure_logging()

    resolved_templates = str(template_folder or (_HERE / "templates"))
    resolved_static = str(static_folder or (_HERE / "static"))

    flask_app = Flask(
        __name__,
        template_folder=resolved_templates,
        static_folder=resolved_static,
    )

    if test_config:
        flask_app.config.update(test_config)

    flask_app.extensions["predictor"] = predictor

    def resolve_predictor() -> Any:
        """Return the injected predictor or lazily load the shared Singleton."""
        active = flask_app.extensions.get("predictor")
        if active is None:
            active = get_predictor()
            flask_app.extensions["predictor"] = active
        return active

    
    @flask_app.route("/", methods=["GET"])
    def index():
        """Render the main movie attributes form."""

        if os.environ.get("DEMO_FAILURE", "false").lower() == "true":
            logger.error("DEMO FAILURE: Homepage temporarily unavailable.")
            return jsonify({
                "status": "error",
                "message": "Temporary service outage"
            }), 503

        active_predictor: Any = None
        try:
            active_predictor = resolve_predictor()
        except ModelNotFoundError:
            logger.exception("ML model bundle could not be loaded while serving '/'.")

        context = _get_form_context(active_predictor)
        return render_template("index.html", **context)

    @flask_app.route("/predict", methods=["GET", "POST"])
    def predict():
        """Validate form input, run the ML predictor, and render the result page."""
        if request.method == "GET":
            return redirect(url_for("index"))

        form_data = request.form.to_dict(flat=True)

        try:
            active_predictor = resolve_predictor()
            prediction = active_predictor.predict(form_data)
            logger.info(
                "Rendered prediction for '%s' (tier=%s, rating=%.2f)",
                prediction.get("title", "Untitled Movie"),
                prediction.get("success_tier", "Unknown"),
                float(prediction.get("predicted_rating", 0.0)),
            )
            return render_template("result.html", result=prediction)
        except InvalidMovieInputError as exc:
            logger.warning("Validation error on POST /predict: %s", exc)
            active_predictor = flask_app.extensions.get("predictor")
            context = _get_form_context(
                active_predictor,
                form_data=form_data,
                error=str(exc),
            )
            return render_template("index.html", **context), 400
        except Exception:
            logger.exception("Unexpected server error on POST /predict.")
            active_predictor = flask_app.extensions.get("predictor")
            context = _get_form_context(
                active_predictor,
                form_data=form_data,
                error=(
                    "An unexpected server error occurred while generating the "
                    "prediction. Please try again later."
                ),
            )
            return render_template("index.html", **context), 500

    @flask_app.route("/movies", methods=["GET"])
    def list_benchmark_movies():
        """Return all held-out recent cinema benchmarks as JSON."""
        try:
            active_predictor = resolve_predictor()
            movies = active_predictor.get_recent_movies()
            return jsonify({"count": len(movies), "movies": movies}), 200
        except Exception:
            logger.exception("Failed to fetch benchmark movie list.")
            return jsonify({"error": "Unable to load benchmark movies."}), 500

    @flask_app.route("/movies/<string:slug>", methods=["GET"])
    def movie_benchmark_detail(slug: str):
        """Dynamic route returning a single held-out benchmark movie by URL slug."""
        try:
            active_predictor = resolve_predictor()
            movie = active_predictor.get_recent_movie_by_slug(slug)
        except Exception:
            logger.exception("Failed to look up benchmark movie slug '%s'.", slug)
            return jsonify({"error": "Unable to load benchmark movie."}), 500

        if movie is None:
            logger.info("Benchmark movie slug not found: '%s'", slug)
            return jsonify({"error": f"Benchmark movie '{slug}' not found."}), 404

        return jsonify(movie), 200

    @flask_app.route("/api/predict", methods=["POST"])
    def api_predict():
        """JSON API endpoint accepting movie features and returning predictions."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            logger.warning("Rejected POST /api/predict: body is not a JSON object.")
            return (
                jsonify({"error": "Request body must be a valid JSON object."}),
                400,
            )

        try:
            active_predictor = resolve_predictor()
            prediction = active_predictor.predict(payload)
            logger.info(
                "API prediction completed for '%s'",
                prediction.get("title", "Untitled Movie"),
            )
            return jsonify(prediction), 200
        except InvalidMovieInputError as exc:
            logger.warning("Validation error on POST /api/predict: %s", exc)
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error on POST /api/predict.")
            return (
                jsonify(
                    {"error": "An unexpected server error occurred during prediction."}
                ),
                500,
            )

    @flask_app.route("/health", methods=["GET"])
    def health():
        """Health check endpoint monitored by Render and UptimeRobot (PW#8)."""
        try:
            active_predictor = resolve_predictor()
            healthy = bool(active_predictor.is_healthy())
            metadata = (
                active_predictor.get_metadata()
                if hasattr(active_predictor, "get_metadata")
                else {}
            )
        except Exception as exc:
            logger.exception("Health check failed while accessing ML predictor.")
            return (
                jsonify(
                    {
                        "status": "unhealthy",
                        "service": "movie-success-predictor",
                        "model_loaded": False,
                        "error": str(exc),
                    }
                ),
                503,
            )

        if not healthy:
            logger.error("Health check reported ML predictor as unhealthy.")
            return (
                jsonify(
                    {
                        "status": "unhealthy",
                        "service": "movie-success-predictor",
                        "model_loaded": False,
                    }
                ),
                503,
            )

        return (
            jsonify(
                {
                    "status": "ok",
                    "service": "movie-success-predictor",
                    "model_loaded": True,
                    "revenue_model": metadata.get("best_revenue_model", "Unknown"),
                    "rating_model": metadata.get("best_rating_model", "Unknown"),
                }
            ),
            200,
        )

    @flask_app.errorhandler(404)
    def not_found(_error):
        """Return a clean JSON 404 response for unknown routes."""
        return jsonify({"error": "The requested resource was not found."}), 404

    @flask_app.errorhandler(405)
    def method_not_allowed(_error):
        """Return a clean JSON 405 response for unsupported HTTP methods."""
        return jsonify({"error": "HTTP method not allowed for this endpoint."}), 405

    return flask_app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    logger.info("Starting Movie Success Predictor Flask server on 0.0.0.0:%d", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
