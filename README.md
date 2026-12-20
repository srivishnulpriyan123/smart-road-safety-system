# Smart Road Safety System

A modular, multi-user road safety prototype built with **Python, Streamlit, FastAPI, OpenCV, Ultralytics YOLO11n, ByteTrack, PostgreSQL, Redis, and MinIO** to demonstrate AI-assisted traffic monitoring, pedestrian–vehicle risk assessment, citizen hazard reporting, and GPS-based rider proximity alerts.

> **Prototype Disclaimer**
> This software is a college hackathon decision-support prototype for road safety awareness. It is **not** a certified safety system and does **not** guarantee accident prevention. Actual AI detections are strictly separated from upcoming/unimplemented modules.

---

## Features

1. **Road Monitoring (`app.py`, `src/detector.py`, `src/video_processor.py`)**
   - Upload road traffic videos (`MP4`, `AVI`, `MOV`) and process frames forward-only with OpenCV.
   - Real-time **YOLO11n** detection for 6 traffic classes (`Person`, `Bicycle`, `Car`, `Motorcycle`, `Bus`, `Truck`).
   - **ByteTrack** multi-object tracking with persistent IDs, canonical class voting, and session-isolated tracker state.
   - Start, Pause, Resume, and one-click Stop controls with measured processing FPS.

2. **Risk Detection (`src/risk_engine.py`)**
   - Configurable image-based road zones (**Approach Zone**, **Crossing Zone**, **Danger Zone**).
   - Evaluates pedestrian–vehicle conflicts into **SAFE**, **CAUTION**, and **HIGH RISK** with temporal confirmation and hysteresis to reduce flicker.
   - Virtual roadside warning signal synchronized with live monitoring results.
   - Upcoming modules (blind-turn collision, pothole AI, high-beam glare) are clearly marked as *Upcoming / Not Implemented*.

3. **Citizen Hazard Reporting (`backend/main.py`, `src/repository.py`, `src/storage.py`)**
   - Report potholes, damaged roads, fallen objects, and road obstructions with title, description, coordinates, and photo upload (`JPG`/`JPEG`/`PNG`, max 5 MB).
   - EXIF metadata stripping, decompression-bomb protection, and UUID-based storage (MinIO/S3 in Docker or local `data/uploads/` in standalone dev).
   - Interactive Folium hazard map, category/status filters, and moderator/admin status workflow (`Pending`, `Verified`, `Resolved`).

4. **Rider Safety Alerts (`src/geo_utils.py`)**
   - Supports Manual Coordinates, Browser GPS (via client-side geolocation prompt), and Demo Location.
   - Haversine proximity calculation against active (`Pending` / `Verified`) hazards with thresholds:
     - **HIGH ALERT**: within `100 m`
     - **WARNING**: within `300 m`
     - **CAUTION**: within `500 m`
   - Cooldown, severity escalation, and move-away reactivation to prevent duplicate alert spam.

5. **Multi-User Backend & Security (`backend/`, `src/security.py`, `src/worker.py`)**
   - Direct user registration (Full Name, Email, Password, Confirm Password) and login with **Argon2id** password hashing.
   - **JWT** authentication with **Redis-backed token revocation** on logout.
   - Role-based access control (`admin` first-user bootstrap, `citizen` default public registration, `moderator`).
   - **Alembic** database migrations (`alembic/`) supporting PostgreSQL (Docker/production) and SQLite (local development).
   - **RQ background worker** (`src/worker.py`) for asynchronous video analysis jobs.

---

## Technology Stack

- **Frontend:** Streamlit, Folium, `streamlit-folium`, Pillow
- **Backend API:** FastAPI, Uvicorn, Pydantic, SlowAPI
- **AI / Computer Vision:** Ultralytics YOLO11n, ByteTrack (`lap`), OpenCV, NumPy
- **Database & Migrations:** SQLAlchemy 2.x, PostgreSQL 16 (`psycopg`), SQLite (dev), Alembic
- **Queue, Cache & Storage:** Redis 7, RQ (`rq`), MinIO / S3 (`boto3`)
- **Security:** `argon2-cffi`, PyJWT

---

## Project Structure

```text
Smart-Road-Safety/
├── app.py                   # Streamlit multi-page dashboard
├── backend/
│   ├── main.py              # FastAPI application & endpoints
│   └── schemas.py           # Pydantic request/response schemas
├── src/
│   ├── api_client.py        # Typed HTTP client for Streamlit -> FastAPI
│   ├── config.py            # Environment-driven configuration & constants
│   ├── database.py          # Legacy/local SQLite helpers
│   ├── detector.py          # Thread-safe YOLO11n + isolated ByteTrack wrapper
│   ├── geo_utils.py         # Haversine distance, validation & proximity alerts
│   ├── models.py            # SQLAlchemy 2.x ORM models
│   ├── repository.py        # Database repository layer (SQLite & PostgreSQL)
│   ├── risk_engine.py       # Stage 5 zone-based risk assessment engine
│   ├── security.py          # Argon2id, JWT, Redis revocation & RBAC
│   ├── storage.py           # Local & S3/MinIO storage providers
│   ├── ui_components.py     # Reusable dashboard UI & virtual signal components
│   ├── video_processor.py   # Forward-only OpenCV capture & JPEG helpers
│   └── worker.py            # RQ background AI video worker
├── alembic/                 # Database migrations
├── scripts/                 # SQLite-to-PostgreSQL & image migration scripts
├── tests/                   # Stage 1–8.7 & UI regression test scripts
├── docker-compose.yml       # Full multi-service stack (Postgres, Redis, MinIO, API, Streamlit, Worker)
├── Dockerfile.api
├── Dockerfile.streamlit
├── Dockerfile.worker
├── requirements.txt
└── .env.example             # Environment variable template (no real secrets)
```

---

## Obtaining the YOLO11n Model

Model weights (`*.pt`) are excluded from Git via `.gitignore` (Ultralytics YOLO11 weights are licensed under AGPL-3.0). On first run, Ultralytics automatically downloads `yolo11n.pt` into `data/models/yolo11n.pt` when internet access is available, or you can pre-download it manually:

```powershell
python -c "from ultralytics import YOLO; YOLO('data/models/yolo11n.pt')"
```

---

## Setup & Run (Local Standalone Mode — SQLite)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Start the Streamlit dashboard (uses local SQLite by default)
streamlit run app.py
```

---

## Setup & Run (Streamlit Community Cloud)

1. Push this repository to GitHub: `srivishnulpriyan123/smart-road-safety-system` (branch `main`).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **New app** and configure:
   - **Repository:** `srivishnulpriyan123/smart-road-safety-system`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.12` (recommended)
3. **Runtime Modes on Streamlit Cloud:**
   - **Cloud Demo Mode (Zero Configuration):** Works immediately without Docker Compose, PostgreSQL, Redis, or MinIO.
     - YOLO11n loads **lazily** when you upload a video or click **Load YOLO11n Model**.
     - Hazard reports and uploaded photos use **ephemeral container storage** (data resets when the app sleeps or restarts).
     - Multi-user JWT login/registration and background RQ workers are disabled in demo mode.
   - **Persistent Cloud Mode (Recommended for persistent reports & images):** Open **App Settings → Secrets** and add either an external FastAPI backend (`API_BASE_URL`) **or** a managed PostgreSQL database (e.g., Neon/Supabase) + S3-compatible object storage:

```toml
# Option A: Direct Cloud PostgreSQL + S3/R2 Persistence (no FastAPI server needed)
DATABASE_URL = "postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require"
STORAGE_BACKEND = "s3"
S3_BUCKET = "your-hazard-bucket"
S3_REGION = "us-east-1"
S3_ENDPOINT_URL = "https://your-s3-or-r2-endpoint"
S3_ACCESS_KEY_ID = "replace_with_access_key"
S3_SECRET_ACCESS_KEY = "replace_with_secret_key"

# Option B: Connect to an externally hosted FastAPI backend instead
# API_BASE_URL = "https://your-fastapi-backend.example.com"
```

---

## Setup & Run (Full Multi-User Stack — Docker Compose)

```powershell
# 1. Copy the environment template and set strong secrets
Copy-Item .env.example .env
# Edit .env and replace all placeholder passwords and AUTH_SECRET_KEY.
# Generate a strong AUTH_SECRET_KEY with:
# python -c "import secrets; print(secrets.token_urlsafe(48))"

# 2. Build and start all services (PostgreSQL, Redis, MinIO, API, Streamlit, Worker)
docker compose --env-file .env up --build -d

# 3. Check container health
docker compose --env-file .env ps
```

Once running:
- **Streamlit Dashboard:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **API Health / Readiness:** `http://localhost:8000/healthz` and `http://localhost:8000/readyz`

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe tests\check_stage1.py
.\.venv\Scripts\python.exe tests\check_stage2.py
.\.venv\Scripts\python.exe tests\check_stage3.py
.\.venv\Scripts\python.exe tests\check_stage4.py
.\.venv\Scripts\python.exe tests\check_stage5.py
.\.venv\Scripts\python.exe tests\check_stage6.py
.\.venv\Scripts\python.exe tests\check_stage7.py
.\.venv\Scripts\python.exe tests\check_ui_state.py
.\.venv\Scripts\python.exe tests\check_stage8.py
.\.venv\Scripts\python.exe tests\check_stage8_7_api_client.py
```
