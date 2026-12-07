# 🎬 Movie Success Predictor

[![Python CI](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/ci.yml/badge.svg)](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/ci.yml)
[![Continuous Delivery](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/cd.yml/badge.svg)](https://github.com/horumasy/SWE-UFAZ2026/actions/workflows/cd.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

**Movie Success Predictor** is a full-stack Python Flask and Machine Learning web application built for **UE606 Software Engineering (CS/L2S3)**. Given pre-release attributes of a film—production budget, primary and secondary genres, runtime, release month/year, original language, franchise history, and director—the application predicts **Worldwide Box Office Revenue**, **Return on Investment (ROI) & Theatrical Success Tier**, and **Audience Rating (`1–10`)**, packaged inside a complete automated CI/CD, containerization, cloud deployment, and monitoring pipeline (**PW#1–PW#8**).

### 👥 Team Members
- **Rasul Rahimov (`rrrasl`)** — Machine Learning & Data Pipeline (Person 1)
- **[Teammate 2 Name]** — Flask Backend & API Routing (Person 2)
- **Narmina Rzayeva (`horumasy`)** — Frontend UI/UX & User Scenarios (Person 3)
- **[Teammate 4 Name]** — CI/CD, Docker, Cloud Deployment & Monitoring (Person 4)

### 🔗 Essential Links
- 🌐 **Live Application on Render:** `https://YOUR-SERVICE-NAME.onrender.com` *(replace once deployed in PW#7)*
- 🎥 **Video Presentation (Unlisted YouTube / Google Drive):** `https://youtu.be/YOUR_VIDEO_LINK` *(replace before Dec 22 submission)*

---

## ⏱️ Video Presentation Timestamp Table

> Copy this exact table into the YouTube / Google Drive video description as well.

| # | Segment | Covers | Presenter | Timestamp |
| :---: | :--- | :---: | :--- | :---: |
| **0** | **Introduction** — Team, app overview & commit-to-production diagram | Overview | *Narmina Rzayeva* | `00:00` |
| **1** | **Repository Tour** — Branches, pull requests & commit history | **PW#1, PW#2** | *[Person 2]* | `01:00` |
| **2** | **App and Container** — Local Flask run, `docker build` & `docker run` | **PW#2, PW#5** | *[Person 2]* | `03:00` |
| **3** | **Unit Tests** — `pytest` suite, intentional failure & fix | **PW#3** | *Rasul Rahimov* | `05:00` |
| **4** | **Design Patterns** — Code walkthrough & problem each pattern solves | **Bonus (+2)** | *Rasul Rahimov* | `07:00` |
| **5** | **Commit to Production (Uncut)** — Branch → PR → CI → Merge → GHCR → Render | **PW#4, PW#6, PW#7** | *[Person 4]* | `09:00` |
| **6** | **Failure and Recovery (Uncut)** — Broken deploy, Render logs, UptimeRobot & Rollback | **PW#8** | *[Person 4]* | `13:00` |
| **7** | **Wrap-up** — Lessons learned & team contributions | Summary | *Narmina Rzayeva* | `14:30` |

---

## 🔄 End-to-End Pipeline Overview (Commit to Production)

```mermaid
flowchart LR
    Dev["1. Developer<br/>Feature Branch (PW#1)"] -->|git push & Open PR| CI["2. GitHub Actions CI<br/>ci.yml runs pytest (PW#3, PW#4)"]
    CI -->|Checks Pass & Merge| Main["3. main Branch<br/>Protected Repository"]
    Main -->|Triggers cd.yml| CD["4. GitHub Actions CD<br/>Build & Push Image to GHCR (PW#5, PW#6)"]
    Main -->|Webhook Auto-Deploy| Render["5. Render Cloud<br/>Live Docker Container (PW#7)"]
    Render -->|Live Logs & /health| Monitor["6. Observability & Recovery<br/>Render Logs + UptimeRobot + Rollback (PW#8)"]
```

1. **Version Control (`PW#1`):** Every change starts on an isolated `feature/*` branch with `.venv/` and raw datasets excluded via `.gitignore`.
2. **Web App & Unit Tests (`PW#2`, `PW#3`):** Flask serves static and dynamic routes (`src/app.py`), verified by automated `pytest` suites (`tests/test_predictor.py` & `tests/test_app.py`).
3. **Continuous Integration (`PW#4`):** Opening a Pull Request triggers `.github/workflows/ci.yml`, installing pinned dependencies and running `pytest` to block broken merges.
4. **Containerization & Continuous Delivery (`PW#5`, `PW#6`):** Merging into `main` triggers `.github/workflows/cd.yml`, building the `Dockerfile` image and publishing `:latest` and `:${{ github.sha }}` tags to **GitHub Container Registry (`ghcr.io/horumasy/swe-ufaz2026`)**.
5. **Cloud Deployment (`PW#7`):** **Render** detects the new commit on `main`, builds the Docker service, and updates the live public URL automatically.
6. **Monitoring & Rollback (`PW#8`):** Internal health is tracked via structured Python logs in **Render Logs**, external availability is checked every 5 minutes by **UptimeRobot** (`GET /health`), and faulty deployments are reverted via **Render Rollback**.

---

## 🚀 How to Run the App and Tests Locally

### Option A: Run Locally Without Docker (Python Virtual Environment)

```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/horumasy/SWE-UFAZ2026.git
cd SWE-UFAZ2026

# 2. Create and activate a virtual environment (PW#2)
python3 -m venv .venv
source .venv/bin/activate        # On Windows: source .venv/Scripts/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Run the automated unit test suite (PW#3)
pytest

# 5. Start the Flask application locally (PW#2)
python -m src.app
# Open http://localhost:5000 in your browser
```

> **Optional — Retraining the ML Models Offline:**  
> `src/model.joblib` (`7.80 MB`) is already trained and tracked in the repository. To re-download the raw TMDB Parquet dataset and retrain from scratch:
> ```bash
> pip install pyarrow
> python -m src.train_model
> ```

### Option B: Run Locally With Docker (`PW#5`)

```bash
# 1. Build the Docker image from the root directory
docker build -t swe-ufaz2026:latest .

# 2. Run the container and publish port 5000
docker run --rm -p 5000:5000 swe-ufaz2026:latest
# Open http://localhost:5000 in your browser
```

---

## 🧩 Design Patterns Used & Where to Find Them

| Design Pattern | Exact Location in Code | Problem It Solves in Our Project |
| :--- | :--- | :--- |
| **Strategy Pattern** *(Behavioral)* | `src/train_model.py` — `ModelTrainingStrategy` (`L125`) & subclasses `RidgeRegressionStrategy`, `RandomForestStrategy`, `ExtraTreesStrategy`, `GradientBoostingStrategy` (`L158–L263`) | We needed to train and evaluate **4 different ML algorithms** across **2 targets** (Revenue and Rating) using identical preprocessing and `MAE`/`RMSE`/`R²` selection logic. Encapsulating each algorithm as a polymorphic Strategy avoids giant `if/elif` chains and makes adding a new model effortless. |
| **Singleton Pattern** *(Creational)* | `src/predictor.py` — `MoviePredictor.get_instance()` (`L120–L124`) & `get_predictor()` (`L262`) | `src/model.joblib` is `7.80 MB` on disk. Reloading and unpickling two `scikit-learn` ensembles and 7,000+ director/actor profiles on every HTTP request would add latency and spike memory on Render's `512 MB` free container. The Singleton loads the bundle **once** into memory and reuses it across all requests. |
| **Facade Pattern** *(Structural)* | `src/predictor.py` — `MoviePredictor.predict()` (`L238–L240`) & `predict_typed()` (`L165–L236`) | Generating a prediction requires parsing raw HTML form strings, looking up past director, lead-actor & franchise track records, engineering `24` features, calling two distinct pipelines, and computing ROI tiers. The Facade hides all ML internals behind one `predictor.predict(form_dict)` call for Flask (`src/app.py`). |
| **Application Factory & Dependency Injection** *(Architectural)* | `src/app.py` — `create_app(predictor=None)` *(Person 2)* | Instantiating Flask inside a factory function allows `tests/test_app.py` to inject lightweight mock/test configurations without starting a live HTTP server or mutating global state. |

---

## 🤖 Machine Learning Summary & Evaluation

- **Dataset:** [TMDB Movies 2000–2026](https://huggingface.co/datasets/NdeyeAidaNdour/tmdb-movies-2000-2026) (`25,389` raw movies joined with `genres`, `people`, and `credits`, filtered to **6,538 verified theatrical releases**).
- **Leak-Free Pre-Release Features (`24` columns):** `budget`, `log_budget`, `runtime`, `budget_per_minute`, `release_year`, `release_month`, `is_franchise`, chronologically computed `prior_franchise_revenue`, past-only `director` & top-billed `lead_actors` track-record statistics (`5,000+` actors & `2,500+` directors), `is_english`, `primary_genre`, `secondary_genre`, `release_season`, and `language_group`. Post-release signals (`vote_count`, post-release `popularity`) are strictly excluded.
- **Recent Cinema Holdout:** `12` major `2023–2026` releases (*Dune: Part Two*, *Oppenheimer*, *Barbie*, *Inside Out 2*, *Wicked*, *Zootopia 2*, *Alien: Romulus*, *The Substance*, *Civil War*, *Furiosa*, *Joker: Folie à Deux*, *The Odyssey*) were excluded prior to training for out-of-sample benchmarking.

### Model Comparison on 20% Test Split

| Algorithm Strategy | Revenue MAE | Revenue RMSE | Revenue R² | Rating MAE | Rating RMSE | Rating R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | `$51.27M` | `$131.92M` | `0.4562` | `0.4965` | `0.6422` | `0.2860` |
| Extra Trees | `$46.37M` | `$103.34M` | `0.6663` | `0.4936` | **`0.6335`** | **`0.3052`** ✅ |
| HistGradientBoosting | `$47.66M` | `$101.65M` | `0.6771` | **`0.4857`** | `0.6354` | `0.3011` |
| **Random Forest** | **`$45.80M`** | **`$101.13M`** | **`0.6804`** ✅ | `0.4917` | `0.6354` | `0.3010` |

---

## 👥 User Scenarios & Integration Contract

### Flask Backend Integration (`src/app.py`)
```python
from predictor import InvalidMovieInputError, get_predictor

predictor = get_predictor()
result = predictor.predict({
    "title": "Galactic Horizon",
    "budget": "150000000",
    "primary_genre": "Science Fiction",
    "secondary_genre": "Action",
    "runtime": "142",
    "release_month": "7",
    "release_year": "2025",
    "original_language": "en",
    "director": "Denis Villeneuve",                      # Optional!
    "lead_actors": "Timothée Chalamet, Zendaya",         # Optional!
    "is_franchise": "on",
    "prior_franchise_revenue": "402000000"               # Optional!
})
```

> *Narmina Rzayeva (Person 3) adds user requirements and UI usage scenarios here.*

---

## 📊 Contribution Table: Who Did What

| Team Member | Role | Key Files & Deliverables | Practical Works Covered | Video Segments |
| :--- | :--- | :--- | :---: | :---: |
| **Rasul Rahimov (`rrrasl`)** | **Machine Learning (Person 1)** | `src/train_model.py`, `src/predictor.py`, `src/features.py`, `src/schemas.py`, `src/model.joblib`, `tests/test_predictor.py` | **PW#1, PW#3**, Bonus Design Patterns | Segments **3 & 4** |
| **[Teammate 2]** | **Backend (Person 2)** | `src/app.py` (static & dynamic routes, form validation, `/health`), `tests/test_app.py` | **PW#1, PW#2, PW#3** | Segments **1 & 2** |
| **Narmina Rzayeva (`horumasy`)** | **Frontend (Person 3)** | `src/templates/index.html`, `src/templates/result.html`, `src/static/style.css`, UX & user scenarios in `README.md` | **PW#1, PW#2**, `README.md` | Segments **0 & 7** |
| **[Teammate 4]** | **DevOps & Cloud (Person 4)** | `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `.github/workflows/cd.yml`, Render deploy, UptimeRobot monitor | **PW#4, PW#5, PW#6, PW#7, PW#8** | Segments **5 & 6** |

---

## 📂 Project Directory Structure

```text
SWE-UFAZ2026/
├── src/
│   ├── __init__.py
│   ├── app.py                # Person 2: Flask web server (static & dynamic routes)
│   ├── predictor.py          # Person 1: Singleton & Facade ML inference API
│   ├── train_model.py        # Person 1: Dataset pipeline & Strategy trainer
│   ├── features.py           # Person 1: Leak-free feature engineering module
│   ├── schemas.py            # Person 1: Input validation & DTO dataclasses
│   ├── model.joblib          # Person 1: Trained Extra Trees + HGBR + Director Lookup (4.92 MB)
│   ├── model_metadata.json   # Person 1: Evaluation metrics & 12 recent movie benchmarks
│   ├── templates/            # Person 3: index.html & result.html
│   └── static/               # Person 3: style.css
├── tests/
│   ├── test_predictor.py     # Person 1: 23 ML & validation unit tests
│   └── test_app.py           # Person 2: Flask route unit tests
├── .github/workflows/
│   ├── ci.yml                # Person 4: GitHub Actions pytest CI (PW#4)
│   └── cd.yml                # Person 4: GitHub Actions Docker push to GHCR (PW#6)
├── Dockerfile                # Person 4: Python 3.12 container definition (PW#5)
├── .dockerignore
├── .gitignore                # Excludes .venv/ and raw data/ (PW#1, PW#2)
├── pytest.ini
├── requirements.txt
└── README.md
```
