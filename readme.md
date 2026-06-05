# AI-Powered Personalized Video Recommendation System

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Recommendation%20API-009688?style=for-the-badge&logo=fastapi)
![PyTorch](https://img.shields.io/badge/PyTorch-LightGCN-ee4c2c?style=for-the-badge&logo=pytorch)
![NumPy](https://img.shields.io/badge/NumPy-Embeddings-013243?style=for-the-badge&logo=numpy)
![Status](https://img.shields.io/badge/Status-Portfolio%20Project-22c55e?style=for-the-badge)

A premium **offline hybrid movie recommendation system** built with FastAPI, PyTorch, LightGCN embeddings, content vectors, and a responsive browser-based UI.

The system generates personalized movie recommendations from precomputed collaborative filtering signals, content similarity, user feedback, novelty controls, diversity re-ranking, session history, poster assets, and human-readable recommendation explanations.

> **Note:** This project runs locally and does not require external API keys. Model artifacts, metadata, embeddings, ratings data, and poster assets must be available in the `artifacts/` and `posters/` folders.

---

## Preview

### Dashboard

![Project Hero](screenshots/dashboard.png)

### Overview

![Segmentation Overview](screenshots/overview.png)

### Similar Collection

![Overlay Viewer](screenshots/similar.png)

### Multiple Users Selection and Tabular interpretation

![3D Viewer](screenshots/multiple-users.png)

### Explainability

![Tumor Foci](screenshots/explainAI.png)


The FastAPI backend serves the interactive frontend from:

```txt
http://127.0.0.1:8000/
```

The UI includes personalized recommendation cards, poster previews, user tabs, CF/content blending controls, search, similar-title discovery, session controls, and recommendation explanations.

---

## Key Features

* Hybrid LightGCN + content-based recommendation engine
* Personalized movie recommendations by internal user ID
* Collaborative filtering and content contribution scores
* Alpha control for CF vs content weighting
* Poster-aware recommendation display
* Movie search by title
* Similar movie discovery
* Like and skip feedback loop
* Per-user in-memory personalization
* Save and load user sessions locally
* Reset one user or all user sessions
* Novelty boost for long-tail discovery
* MMR-style diversity re-ranking
* Recommendation explanation drawer
* Popularity percentile signals
* Local static web UI served by FastAPI
* Offline artifacts with no external API dependency

---

## Example Queries

```txt
Search: Toy Story
Search: Matrix
Search: Batman
Search: Star Wars
Search: Inception
Similar to a selected movie
Recommend for user 1
Recommend for user 25
Recommend for user 100
Recommend with alpha 0.40
Recommend with alpha 0.70
Recommend with novelty enabled
Recommend with diversified list enabled
```

---

## Project Workflow

```text
User Selects Internal User ID
        |
Recommendation Request
        |
LightGCN Collaborative Filtering Scores
        |
Content-Based Similarity Scores
        |
Alpha-Based Score Fusion
        |
Novelty + Diversity Re-Ranking
        |
Poster + Metadata Enrichment
        |
Explanation Generation
        |
FastAPI JSON Response
        |
Interactive Browser UI
```

---

## Project Structure

```text
new_version_ai-recsys/
|
+-- api/
|   +-- main.py
|
+-- artifacts/
|   +-- best_lightgcn_model.pth
|   +-- movie_content_embeddings.npy
|   +-- movies.csv
|   +-- ratings.csv
|   +-- movie_to_idx.pkl
|   +-- idx_to_movie.pkl
|   +-- user_to_idx.pkl
|   +-- idx_to_user.pkl
|   +-- interaction_graph.npz
|   +-- processed_metadata.pkl
|   +-- poster_lookup.pkl
|   +-- user_history.pkl
|   +-- requirements.txt
|   +-- sessions/
|
+-- posters/
|   +-- movie poster jpg files
|
+-- web/
|   +-- index.html
|
+-- requirements.txt
+-- run.ps1
+-- readme.txt
+-- readme.md
```

---

## API Endpoints

```txt
GET  /health
GET  /recommendations?user_id=1&k=10&alpha=0.7
GET  /search?q=matrix
GET  /similar?item_index=0&user_id=1&k=10
GET  /item/{item_index}
GET  /explain?user_id=1&item_index=0&alpha=0.7
POST /interact
GET  /session/save?user_id=1
GET  /session/load?user_id=1
POST /session/clear?user_id=1
POST /session/clear_all
GET  /_debug_static
```

Example feedback payload:

```json
{
  "user_id": 1,
  "item_index": 25,
  "action": "like"
}
```

---

## Environment Variables

The app works with defaults, but these optional variables are supported:

```txt
RECSYS_ARTIFACTS=./artifacts
RECSYS_AUTO_OPEN=1
```

Use `RECSYS_ARTIFACTS` if the model and metadata artifacts are stored outside the project root.

Use `RECSYS_AUTO_OPEN=0` if you do not want the browser to open automatically on startup.

---

## Setup Instructions

### 1. Clone the Repository

```powershell
git clone https://github.com/noumanshahid-1/new_version_ai-recsys.git
cd new_version_ai-recsys
```
---

### 2. Verify Python 3.11

```powershell
py -3.11 --version
```

---

### 3. Create Virtual Environment

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\activate
```

---

### 4. Upgrade Build Tools

```powershell
python -m pip install --upgrade pip setuptools wheel
```

---

### 5. Install PyTorch

```powershell
pip install torch torchvision torchaudio
```

---

### 6. Install Dependencies

```powershell
pip install -r requirements.txt
```

---

### 7. Run the Application

```powershell
uvicorn api.main:app --reload --port 8000
```

Or use the helper script:

```powershell
.\run.ps1
```

Then open:

```txt
http://127.0.0.1:8000/
```

---

## Requirements

```txt
fastapi
uvicorn
jinja2
numpy
scipy
scikit-learn
pandas
torch
torchvision
torchaudio
python-multipart
pydantic
joblib
tqdm
networkx
```

---

## Model and Data Artifacts

This project depends on local recommendation artifacts:

```txt
artifacts/best_lightgcn_model.pth
artifacts/movie_content_embeddings.npy
artifacts/movies.csv
artifacts/ratings.csv
artifacts/movie_to_idx.pkl
artifacts/idx_to_movie.pkl
artifacts/user_to_idx.pkl
artifacts/idx_to_user.pkl
artifacts/interaction_graph.npz
artifacts/processed_metadata.pkl
artifacts/poster_lookup.pkl
artifacts/user_history.pkl
posters/*.jpg
```

These files can be large. If publishing to GitHub, consider using Git LFS, cloud storage, or a release artifact download process.

---

## Regression Test Queries

Before demo or deployment, test:

```txt
Open /health
Open /
Search for Matrix
Search for Toy Story
Recommend for user 1
Recommend for user 25
Click Like on a recommendation
Click Skip on a recommendation
Open Why? explanation drawer
Find similar titles from a recommendation card
Save a user session
Load a user session
Reset one user session
Toggle novelty mode
Change alpha between 0.40 and 0.70
```

Expected result:

* API starts without artifact loading errors
* `/health` returns status `ok`
* UI loads at `http://127.0.0.1:8000/`
* Posters render for available movie IDs
* Search returns matching movie titles
* Recommendations return up to 10 items
* Like and skip actions update without crashing
* Explanation drawer shows recommendation rationale
* Session save/load writes under `artifacts/sessions`
* Novelty and diversity controls update recommendation lists

---

## Known Limitations

* Recommendations depend on the bundled model artifacts and metadata.
* API user IDs are internal LightGCN user indices, not public account IDs.
* Feedback is stored in memory unless a session is explicitly saved.
* Poster display depends on a matching `posters/{movieId}.jpg` file.
* Large artifact files may be difficult to host directly in a standard GitHub repository.
* The system is designed as an offline recommendation prototype, not a production recommender service.

---

## Disclaimer

This project is for educational, research, and portfolio demonstration purposes only.

Recommendation results are generated from offline datasets and model artifacts, and should be interpreted as prototype outputs.


---

## Author

**Nouman Shahid**

AI-Powered Personalized Video Recommendation System

Hybrid LightGCN Movie Recommendation Project
