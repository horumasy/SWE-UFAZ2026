"""Input validation and data structures for Movie Success Prediction.

Defines:
- `InvalidMovieInputError`: Raised when form or API inputs are invalid.
- `MovieInput`: Validated pre-release movie features entered by a user.
- `PredictionResult`: Structured output returned to Flask and HTML templates.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Optional


class InvalidMovieInputError(ValueError):
    """Custom exception raised when user-supplied movie data is invalid."""


SUPPORTED_GENRES = (
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "Thriller",
    "War",
    "Western",
)

GENRE_ALIASES = {
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
    "rom-com": "Romance",
    "animated": "Animation",
    "musical": "Music",
    "tv movie": "Drama",
}

SUPPORTED_LANGUAGES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "ja": "Japanese",
    "ko": "Korean",
    "hi": "Hindi",
    "de": "German",
    "zh": "Chinese",
    "it": "Italian",
    "ru": "Russian",
    "pt": "Portuguese",
}


def format_currency(amount: float) -> str:
    """Format a dollar value into a readable label such as '$150.00M'."""
    sign = "-" if amount < 0 else ""
    value = abs(amount)
    if value >= 1_000_000_000:
        return f"{sign}${value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{sign}${value / 1_000:.1f}K"
    return f"{sign}${value:,.0f}"


def normalize_genre(raw: Any, allow_none: bool = False) -> Optional[str]:
    """Clean a genre string and resolve common shorthands like 'Sci-Fi'."""
    if raw is None or str(raw).strip().lower() in {"", "none", "null", "n/a", "-"}:
        if allow_none:
            return None
        raise InvalidMovieInputError("Primary genre cannot be empty.")

    cleaned = str(raw).strip()
    lowered = cleaned.lower()
    if lowered in GENRE_ALIASES:
        return GENRE_ALIASES[lowered]

    for genre in SUPPORTED_GENRES:
        if lowered == genre.lower():
            return genre

    return cleaned.title()


def _parse_float(value: Any, field_name: str) -> float:
    """Convert raw numbers or formatted strings like '$45,000,000' to float."""
    if value is None or isinstance(value, bool) or str(value).strip() == "":
        raise InvalidMovieInputError(f"'{field_name}' is required and must be a number.")

    cleaned = str(value).strip().replace(",", "").replace("$", "").replace(" ", "")
    try:
        number = float(cleaned)
    except ValueError as exc:
        raise InvalidMovieInputError(
            f"'{field_name}' must be a valid number, got '{value}'."
        ) from exc

    if not math.isfinite(number):
        raise InvalidMovieInputError(f"'{field_name}' must be a finite number.")
    return number


def _parse_int(value: Any, field_name: str) -> int:
    """Convert raw input into an exact whole integer."""
    number = _parse_float(value, field_name)
    if not number.is_integer():
        raise InvalidMovieInputError(
            f"'{field_name}' must be a whole integer, got '{value}'."
        )
    return int(number)


def _parse_bool(value: Any) -> bool:
    """Convert HTML checkbox values ('on', 'true', '1') or booleans to bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)

    cleaned = str(value).strip().lower()
    if cleaned in {"true", "1", "yes", "y", "on"}:
        return True
    if cleaned in {"false", "0", "no", "n", "off", ""}:
        return False
    raise InvalidMovieInputError(
        f"'is_franchise' must be a boolean value, got '{value}'."
    )


def _parse_lead_actors(raw: Any) -> tuple[str, ...]:
    """Parse comma-separated actor names ('Matt Damon, Tom Holland') or a list."""
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
    else:
        items = [part.strip() for part in str(raw).split(",")]
    cleaned = [
        name for name in items if name and name.lower() not in {"none", "unknown", "n/a"}
    ]
    return tuple(cleaned[:3])


@dataclass(frozen=True)  # Makes data immutable once it gets in
class MovieInput:
    """Validated pre-release attributes of a movie."""

    budget: float
    primary_genre: str
    runtime: float = 110.0
    release_month: int = 7
    release_year: int = 2025
    secondary_genre: Optional[str] = None
    original_language: str = "en"
    is_franchise: bool = False
    director: Optional[str] = None
    lead_actors: tuple[str, ...] = ()
    prior_franchise_revenue: Optional[float] = None
    title: str = "Untitled Movie"

    def __post_init__(self) -> None:
        """Checks for impossible/unlikely requests"""
        if not (1_000 <= self.budget <= 1_000_000_000):
            raise InvalidMovieInputError(
                "Budget must be between $1,000 and $1,000,000,000."
            )
        if not (30 <= self.runtime <= 360):
            raise InvalidMovieInputError(
                "Runtime must be between 30 and 360 minutes."
            )
        if not (1 <= self.release_month <= 12):
            raise InvalidMovieInputError(
                "Release month must be an integer between 1 and 12."
            )
        if not (1980 <= self.release_year <= 2035):
            raise InvalidMovieInputError(
                "Release year must be between 1980 and 2035."
            )
        if self.prior_franchise_revenue is not None and not (
            0 <= self.prior_franchise_revenue <= 5_000_000_000
        ):
            raise InvalidMovieInputError(
                "Prior franchise revenue must be between $0 and $5,000,000,000."
            )
        if not self.primary_genre or not self.primary_genre.strip():
            raise InvalidMovieInputError("Primary genre cannot be empty.")
        if not self.original_language or len(self.original_language.strip()) < 2:
            raise InvalidMovieInputError(
                "Original language must be a 2-letter ISO code (e.g., 'en')."
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MovieInput":
        """Build a validated MovieInput from a Flask form or JSON dictionary."""
        if not isinstance(data, dict):
            raise InvalidMovieInputError("Movie input payload must be a dictionary.")

        budget = _parse_float(data.get("budget"), "budget")
        primary_genre = normalize_genre(data.get("primary_genre"), allow_none=False)
        assert primary_genre is not None

        secondary_genre = normalize_genre(data.get("secondary_genre"), allow_none=True)
        if secondary_genre == primary_genre:
            secondary_genre = None

        raw_runtime = data.get("runtime")
        runtime = 110.0 if raw_runtime in (None, "") else _parse_float(raw_runtime, "runtime")

        raw_month = data.get("release_month")
        release_month = 7 if raw_month in (None, "") else _parse_int(raw_month, "release_month")

        raw_year = data.get("release_year")
        release_year = 2025 if raw_year in (None, "") else _parse_int(raw_year, "release_year")

        raw_lang = data.get("original_language")
        original_language = "en" if raw_lang in (None, "") else str(raw_lang).strip().lower()

        raw_director = data.get("director")
        director = (
            None
            if raw_director is None or str(raw_director).strip().lower() in {"", "none", "unknown"}
            else str(raw_director).strip()
        )

        # Accept either 'lead_actors' or singular 'lead_actor' from forms
        raw_actors = (
            data.get("lead_actors")
            if data.get("lead_actors") is not None
            else data.get("lead_actor")
        )
        lead_actors = _parse_lead_actors(raw_actors)

        raw_prior_rev = data.get("prior_franchise_revenue")
        prior_franchise_revenue = (
            None
            if raw_prior_rev in (None, "", "None")
            else _parse_float(raw_prior_rev, "prior_franchise_revenue")
        )

        raw_title = data.get("title")
        title = (
            "Untitled Movie"
            if raw_title is None or not str(raw_title).strip()
            else str(raw_title).strip()
        )

        return cls(
            budget=budget,
            primary_genre=primary_genre,
            runtime=runtime,
            release_month=release_month,
            release_year=release_year,
            secondary_genre=secondary_genre,
            original_language=original_language,
            is_franchise=_parse_bool(data.get("is_franchise", False)),
            director=director,
            lead_actors=lead_actors,
            prior_franchise_revenue=prior_franchise_revenue,
            title=title,
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["lead_actors"] = list(self.lead_actors)
        return result


@dataclass(frozen=True)
class PredictionResult:
    """Complete prediction output returned to the web application."""

    title: str
    predicted_revenue: float
    predicted_revenue_formatted: str
    estimated_profit: float
    estimated_profit_formatted: str
    roi_multiple: float
    roi_percentage: float
    success_tier: str
    predicted_rating: float
    rating_category: str
    overall_verdict: str
    input_summary: dict[str, Any]
    model_info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
