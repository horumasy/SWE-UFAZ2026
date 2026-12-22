# Movie Success Predictor

[![Python CI](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/ci.yml/badge.svg)](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/ci.yml)
[![Continuous Delivery](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/cd.yml/badge.svg)](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/cd.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

Web application built with Flask and scikit-learn for **UE606 Software Engineering (CS/L2S3)**. Given pre-release attributes of a film (budget, genres, runtime, release date, language, director, lead actors, and franchise history), it predicts:

- Worldwide box office revenue
- Estimated profit, ROI multiple, and box office tier
- Audience rating (1–10) and reception category

## Links

- **Live deployment (Render):** https://swe-ufaz2026-movie-success-predictor.onrender.com
- **Video presentation:** https://youtu.be/E6peJJpu-Ic

## Team

| Member | Role | Main Deliverables | Practical Works |
| :--- | :--- | :--- | :--- |
| Rasul Rahimov (`rrrasl`) | Machine Learning | `src/train_model.py`, `src/predictor.py`, `src/features.py`, `src/schemas.py`, `src/model.joblib`, `tests/test_predictor.py` | PW#1, PW#3, Design Patterns |
| Riad Rahimbayov | Backend | `src/app.py`, `tests/test_app.py` | PW#1, PW#2, PW#3, Design Patterns |
| Narmina Rzayeva (`horumasy`) | Frontend | `src/templates/index.html`, `src/templates/result.html`, `src/static/style.css`, User Scenarios, UptimeRobot  | PW#1, PW#2, PW#8, README |
| Raul Ahmadzada | DevOps & Cloud | `Dockerfile`, `.dockerignore`, `ci.yml`, `cd.yml`, Render deploy| PW#4, PW#5, PW#6, PW#7, PW#8 |

---

## Running Locally

### Python Virtual Environment

```bash
git clone https://github.com/horumasy/SWE-UFAZ2026.git
cd SWE-UFAZ2026

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest
python -m src.app
```

Open `http://localhost:5000`.

### Docker

```bash
docker build -t swe-ufaz2026:latest .
docker run --rm -p 5000:5000 swe-ufaz2026:latest
```

#### Running Tests Inside Docker

**Linux / macOS / Git Bash:**

```bash
docker run --rm \
  -v "$PWD:/workspace" \
  -w /workspace \
  swe-ufaz2026:latest pytest -v
```

**Windows PowerShell:**

```powershell
docker run --rm `
  -v "${PWD}:/workspace" `
  -w /workspace `
  swe-ufaz2026:latest pytest -v
```

This runs the test suite inside a Docker container using the dependencies installed in the image, without including test files in the production image.

### Retraining the Model (Optional)

A pre-trained model bundle (`src/model.joblib`, approximately 7.8 MB) is already included in the repository, so downloading the dataset or retraining the model is not required to run the application.

To download the raw TMDB dataset and retrain the models from scratch:

```bash
pip install pyarrow
python -m src.train_model
```

The dataset is downloaded automatically when the required raw files are not available locally. The trained model bundle and evaluation metadata are then saved in `src/`.

---

## HTTP Routes

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Landing page and movie input form (`index.html`). |
| `POST /predict` | Validates form data, runs inference, and renders `result.html` (or re-renders `index.html` with HTTP `400` on invalid input). |
| `GET /predict` | Redirects (`302`) to `/`. |
| `GET /movies` | Returns the list of held-out 2023–2026 benchmark movies as JSON. |
| `GET /movies/<slug>` | Dynamic route returning a single benchmark movie by slug (e.g. `/movies/dune-part-two`), or `404`. |
| `POST /api/predict` | JSON API accepting movie fields and returning the prediction dictionary (`200` / `400`). |
| `GET /health` | Health check returning `200` when the ML pipelines are loaded, or `503` otherwise (monitored by Render and UptimeRobot). |

---

## User Requirements & Usage Scenarios

#### FURPS Requirements Classification

The project requirements are organized according to the five FURPS quality categories:

| Category | Requirement | Project Implementation |
| :--- | :--- | :--- |
| **Functionality** | FR1–FR4: Provide movie input, prediction, benchmarking, and validation. | Flask routes, movie input form, ML prediction pipeline, holdout benchmarks, and input validation. |
| **Usability** | Provide an intuitive interface with clear feedback and error prevention. | HTML5 validation, director autocomplete, inline error messages, active computation state, and responsive layout. |
| **Reliability** | Ensure consistent application behavior and handle invalid inputs and service failures. | Input validation, exception handling, automated tests, and `/health` endpoint. |
| **Performance** | Minimize prediction latency and avoid unnecessary model loading. | Singleton model loading and reuse across requests, with pre-trained models loaded into memory. |
| **Supportability** | Keep the application maintainable, testable, and easy to troubleshoot. | Modular Python architecture, Pytest suite, application logging, and documented project structure. |

#### Functional & Non-Functional UI Requirements (`FURPS`)
- **FR1 — Pre-Release Attribute Entry:** Studio analysts and film enthusiasts can configure 12 pre-release attributes (`title`, `budget`, `runtime`, `primary_genre`, `secondary_genre`, `release_month`, `release_year`, `original_language`, `director`, `lead_actors`, `is_franchise`, and `prior_franchise_revenue`) via `src/templates/index.html`.
- **FR2 — One-Click Holdout Benchmarking:** Users can populate verified 2023–2025 cinema benchmarks (*Dune: Part Two*, *Oppenheimer*, *Zootopia 2*, *The Substance*) in a single click to inspect out-of-sample model behavior.
- **FR3 — Visual Forecast Dashboard:** Submitting the form renders `src/templates/result.html` with headline KPIs (Worldwide Gross, Estimated Net Profit, ROI Multiple), theatrical tier classification, horizontal rating and ROI indicators, and model prediction details.
- **FR4 — Graceful Validation Feedback:** Invalid payloads raise `InvalidMovieInputError` and display an accessible inline error banner while preserving previously entered form values.
- **NFR1 — Usability & Nielsen's Heuristics:** Implements *Error Prevention* (HTML5 numeric bounds + dynamic disabling of `prior_franchise_revenue` for non-franchise films), *Recognition Rather Than Recall* (`<datalist>` autocomplete for historical directors), *Visibility of System Status* (active computation state on submit), and *Aesthetic & Minimalist Design* (high-contrast dark obsidian & crimson-orange hierarchy in `src/static/style.css`).
- **NFR2 — Responsive Cross-Device Layout:** CSS Grid breakpoints adapt seamlessly across desktop (`1120px`), tablet (`860px`), and mobile (`640px`) viewports without external CSS frameworks.

#### Primary UI Usage Scenarios (Use Cases)
1. **Scenario 1 — Tentpole Sequel Greenlight (*Franchise Flow*):** A producer evaluates a `$190M` sci-fi sequel releasing in February, enables **Part of an Existing Franchise**, enters `$410.67M` prior installment revenue, and receives a **Blockbuster** tier projection alongside ROI multiple and audience acclaim bars.
2. **Scenario 2 — Original Mid-Budget Indie Assessment (*Non-Franchise Flow*):** An independent distributor enters an `$17.5M` original horror feature (`is_franchise` unchecked, prior franchise field automatically locked) to verify break-even thresholds and audience rating category before acquiring theatrical rights.
3. **Scenario 3 — Boundary & Error Recovery (*Alternative Flow*):** A user submits an out-of-range budget (`$50`) or malformed value; the UI intercepts invalid bounds on the client or surfaces the backend `InvalidMovieInputError` banner while retaining all other form fields for immediate correction.

---

## Machine Learning Overview

- **Dataset:** [TMDB Movies 2000–2026](https://huggingface.co/datasets/NdeyeAidaNdour/tmdb-movies-2000-2026) — 24,417 raw records joined with genres, people, and credits, filtered to **6,246 theatrical releases** (6,234 modeling + 12 recent holdouts).
- **Features (24 pre-release columns):** `budget`, `log_budget`, `runtime`, `budget_per_minute`, `release_year`, `release_month`, `is_franchise`, chronological `prior_franchise_revenue`, past-only director (`3,076` profiles) and lead-actor (`5,017` profiles) statistics, `is_english`, `primary_genre`, `secondary_genre`, `release_season`, and `language_group`. Post-release fields (`vote_count`, `popularity`) are excluded.
- **Holdout benchmark:** 12 major 2023–2026 releases (*Dune: Part Two*, *Oppenheimer*, *Barbie*, *Inside Out 2*, *Wicked*, *Zootopia 2*, *Alien: Romulus*, *The Substance*, *Civil War*, *Furiosa*, *Joker: Folie à Deux*, *The Odyssey*) held out before training.

### Test Split Results (20% Split)

| Model | Revenue MAE | Revenue RMSE | Revenue R² | Rating MAE | Rating RMSE | Rating R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | `$51.27M` | `$131.92M` | `0.4562` | `0.4965` | `0.6422` | `0.2860` |
| Extra Trees | `$46.37M` | `$103.34M` | `0.6663` | `0.4936` | **`0.6335`** | **`0.3052`** (selected) |
| HistGradientBoosting | `$47.66M` | `$101.65M` | `0.6771` | **`0.4857`** | `0.6354` | `0.3011` |
| Random Forest | **`$45.80M`** | **`$101.13M`** | **`0.6804`** (selected) | `0.4917` | `0.6354` | `0.3010` |

---

## Design Patterns

| Pattern | Location | Purpose |
| :--- | :--- | :--- |
| **Strategy** (Behavioral) | `src/train_model.py` — `ModelTrainingStrategy` (`L125`) and 4 subclasses (`L158–L263`) | Trains and evaluates four scikit-learn algorithms on both targets through a single interface without branching logic. |
| **Singleton** (Creational) | `src/predictor.py` — `MoviePredictor.get_instance()` (`L120`), `get_predictor()` (`L262`) | Loads the 7.8 MB `model.joblib` bundle once into memory and reuses it across requests instead of unpickling per request. |
| **Facade** (Structural) | `src/predictor.py` — `MoviePredictor.predict()` (`L238`), `predict_typed()` (`L165`) | Exposes one `predict(data)` entry point that handles input validation, person/franchise lookup, feature engineering, dual-model inference, and ROI tiering. |
| **Application Factory & Dependency Injection** (Architectural) | `src/app.py` — `create_app(predictor=None)` (`L74`) | Builds Flask apps with an optional injected predictor so `tests/test_app.py` can test routes in isolation without loading `model.joblib` or sharing global state. |

---

## CI/CD & Deployment Pipeline

```mermaid
flowchart LR
    Dev["Feature Branch (PW#1)"] -->|PR| CI["GitHub Actions CI<br/>pytest (PW#3, PW#4)"]
    CI -->|Merge| Main["main Branch"]
    Main --> CD["GitHub Actions CD<br/>Docker image -> GHCR (PW#5, PW#6)"]
    Main --> Render["Render Cloud<br/>Auto-deploy container (PW#7)"]
    Render --> Monitor["Render Logs + UptimeRobot /health<br/>& Rollback (PW#8)"]
```

1. **Feature branches (`PW#1`):** All changes go through `feature/*` branches and Pull Requests.
2. **CI (`PW#4`):** `.github/workflows/ci.yml` installs pinned dependencies and runs `pytest` (`49` tests) on every push and PR targeting `main`.
3. **CD (`PW#5`, `PW#6`):** `.github/workflows/cd.yml` builds the `Dockerfile` on merges to `main` and pushes `:latest` and `:<sha>` tags to `ghcr.io/horumasy/swe-ufaz2026`.
4. **Deployment & Monitoring (`PW#7`, `PW#8`):** Render auto-deploys from `main`, streams structured Python logs, exposes `GET /health` for UptimeRobot (5-minute checks), and supports one-click rollback.

---
## Video Presentation Timestamps


| # | Segment | Covers | Presenter | Timestamp |
| :---: | :--- | :---: | :--- | :---: |
| 0 | Introduction — Team, project overview & pipeline diagram | Overview | Narmina Rzayeva | `00:00` |
| 1 | Repository Tour — Branches, PRs & commit history | PW#1, PW#2 | Riad Rahimbayov | `00:47` |
| 2 | Application — Local Flask app and functionality | PW#2 | Riad Rahimbayov | `01:54` |
| 3 | Docker — `docker build` & `docker run` | PW#5 | Riad Rahimbayov | `04:33` |
| 4 | Unit Tests — Pytest suite, intentional failure & fix | PW#3 | Rasul Rahimov | `06:16` |
| 5 | Design Patterns — Code walkthrough & rationale | Bonus (+2) | Rasul Rahimov | `07:20` |
| 6 | Commit to Production (Uncut) — Branch → PR → CI → Merge → GHCR → Render | PW#4, PW#6, PW#7 | Raul Ahmadzada | `09:34` |
| 7 | Failure and Recovery (Uncut) — Broken deployment, Render logs, UptimeRobot & rollback | PW#8 | Narmina Rzayeva | `12:52` |
| 8 | Wrap-up — Lessons learned & team contributions | Summary | Narmina Rzayeva | `14:27` |

---

## Project Structure

```text
SWE-UFAZ2026/
├── src/
│   ├── __init__.py
│   ├── app.py                # Flask application factory & HTTP routes
│   ├── predictor.py          # Singleton + Facade inference wrapper
│   ├── train_model.py        # Offline dataset pipeline & Strategy trainer
│   ├── features.py           # Shared pre-release feature engineering
│   ├── schemas.py            # Input validation & dataclasses
│   ├── model.joblib          # Trained Random Forest + Extra Trees bundle (7.8 MB)
│   ├── model_metadata.json   # Metrics & 12 holdout movie benchmarks
│   ├── templates/            # index.html & result.html
│   └── static/               # style.css & assets
├── tests/
│   ├── test_predictor.py     # 23 ML & schema unit tests
│   └── test_app.py           # 26 Flask route & integration tests
├── .github/workflows/
│   ├── ci.yml                # Automated pytest CI
│   └── cd.yml                # Docker build & push to GHCR
├── Dockerfile
├── .dockerignore
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```
