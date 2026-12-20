# Deployment Guide — Smart Road Safety System (Stage 8)

This guide covers deploying the decoupled multi-user architecture:

1. **Streamlit Frontend** (`Dockerfile.streamlit`, port `8501`)
2. **FastAPI Backend** (`Dockerfile.api`, port `8000`)
3. **AI Inference Worker** (`Dockerfile.worker`, Redis/RQ queue consumer)
4. **PostgreSQL 16** (managed relational database)
5. **Redis 7** (job queue & worker coordination)
6. **S3-Compatible Object Storage** (AWS S3, Cloudflare R2, or MinIO)

---

## 1. Platform Comparison

| Platform | Strengths | Honest Limitations / Free-Tier Caveats | Best Fit |
| --- | --- | --- | --- |
| **Render** | Simple Git deploys, managed Postgres & Redis, built-in HTTPS, private networking | Free tier spins down services, has **no persistent disk**, **no GPU**, and limited RAM (YOLO11n CPU needs ≥1–2 GB RAM). Paid tiers required for reliable workers. | Fastest hackathon/MVP cloud demo |
| **Railway** | Clean multi-service Docker/Compose workflow, Postgres & Redis plugins, internal DNS | Usage-based pricing after trial credit; **no GPU** on standard plans; persistent volumes cost extra. | Small multi-service production team |
| **AWS** (ECS Fargate / EC2 + RDS + ElastiCache + S3) | Full GPU options (`g4dn`), private VPC, KMS secrets, RDS automated backups, native S3 | Higher ops complexity and ongoing monthly cost; no always-free GPU or high-RAM worker. | Full production / city-scale deployment |
| **Google Cloud** (Cloud Run + Cloud SQL + Memorystore + GCS) | Serverless HTTPS scaling, strong IAM, Cloud SQL HA, optional L4 GPU on Cloud Run | Cold starts on CPU/GPU; Cloud SQL + Memorystore have no always-free production tier. | Scalable managed cloud deployment |
| **Cloudflare R2** *(storage)* | S3-compatible API, zero egress fees, private buckets, presigned URLs | Object storage only (no DB or compute). | Best cost-effective image/video storage |
| **AWS S3** *(storage)* | Industry standard ACLs, lifecycle rules, SSE-KMS encryption | Egress fees apply at scale. | Best choice when already on AWS |

> **Important:** Do **not** assume any free hosting tier provides persistent disks, GPU inference, always-on Redis workers, or production SLA guarantees.

---

## 2. Local Multi-Service Docker Run

```bash
cp .env.example .env
# Generate a strong AUTH_SECRET_KEY:
python -c "import secrets; print(secrets.token_urlsafe(48))"
# Paste into .env, set strong POSTGRES_PASSWORD and S3_SECRET_ACCESS_KEY

docker compose --env-file .env up --build
```

Services started:
- Streamlit Dashboard: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`
- Health / Readiness: `http://localhost:8000/healthz` and `http://localhost:8000/readyz`
- S3-Compatible Console (`pgsty/silo`, drop-in MinIO fork bound to localhost): `http://127.0.0.1:9001`

> **Note:** Official `minio/minio` and `minio/mc` images were removed from Docker Hub, so `docker-compose.yml` uses the drop-in S3-compatible community images `pgsty/silo:latest` and `pgsty/mc:latest`. For external browser-facing presigned URLs in cloud deployments, configure `S3_ENDPOINT_URL` to a publicly reachable S3/R2 endpoint or reverse proxy.

---

## 3. Migrating Existing Local Data

> Both migration scripts are **read-only on your source** and **idempotent**.

1. **Schema migration via Alembic:**
   ```bash
   export DATABASE_URL="postgresql+psycopg://USER:PASS@HOST:5432/DBNAME"
   alembic upgrade head
   ```
2. **Copy existing SQLite hazards to PostgreSQL:**
   ```bash
   python scripts/migrate_sqlite_to_postgres.py --source data/road_safety.db --dry-run
   python scripts/migrate_sqlite_to_postgres.py --source data/road_safety.db --target "$DATABASE_URL"
   ```
3. **Copy existing local hazard photos to S3 / R2 / MinIO:**
   ```bash
   python scripts/migrate_images_to_s3.py --dry-run
   python scripts/migrate_images_to_s3.py
   ```

---

## 4. Production Security Checklist

- [ ] Set `APP_ENV=production` (refuses to start without an explicit `AUTH_SECRET_KEY`).
- [ ] Set `AUTH_SECRET_KEY` to a CSPRNG secret (≥ 32–48 random bytes) in your cloud secret manager.
- [ ] Set `FORCE_HTTPS=true` behind a TLS-terminating reverse proxy/load balancer (enables HSTS header).
- [ ] Restrict `CORS_ORIGINS` strictly to your deployed Streamlit/frontend origin(s) — never `*`.
- [ ] Keep S3/R2/MinIO buckets **private**; serve photos via short-lived presigned URLs (`/api/hazards/{id}/photo-url`).
- [ ] Confirm EXIF stripping is active on all uploaded photos (`src/storage.py:sanitize_hazard_image`).
- [ ] Enable automated daily PostgreSQL backups and test restore procedures.
- [ ] Run `uvicorn` and `streamlit` as non-root (`appuser` configured in all Dockerfiles).
- [ ] Configure log forwarding and uptime alerts against `/healthz` and `/readyz`.
- [ ] Keep `.env` and `.streamlit/secrets.toml` out of version control.

---

## 5. Scaling & Monitoring Notes

- **Streamlit replicas:** Keep stateless; never store hazard photos or SQLite DBs on container disk.
- **ByteTrack isolation:** Both Streamlit (`YOLOTrafficDetector.create_session_tracker()`) and the AI worker (`process_video_job()`) allocate an independent `IsolatedByteTracker` per session/job while protecting the shared YOLO forward pass with a lock.
- **Worker scaling:** Increase worker replicas or switch to GPU-backed instances for high-throughput video queues; tune `WORKER_MAX_CONCURRENT_JOBS` to avoid CPU/VRAM thrashing.
- **Disk hygiene:** `cleanup_stale_temp_videos()` removes inactive temp videos older than `TEMP_VIDEO_TTL_SECONDS`; `cleanup_expired_jobs()` removes completed/failed job records older than `JOB_TTL_SECONDS`.
