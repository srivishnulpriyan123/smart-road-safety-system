"""Decoupled asynchronous AI video inference worker using Redis + RQ (Stage 8.6).

Each job runs with:
- Its own `IsolatedByteTracker` instance (NEVER shares ByteTrack state with another job)
- Its own `TrackSessionStats` and `RoadRiskEngine`
- Shared read-only YOLO11n weights protected by `YOLOTrafficDetector._infer_lock`
- Persistent progress, results, failure messages, and TTL cleanup

In Docker/Linux production, run with:
    python -m src.worker
In local dev/tests without Redis, `run_local_fallback()` executes jobs cleanly in a
bounded thread pool (`WORKER_MAX_CONCURRENT_JOBS`).
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import time
from typing import Dict, Optional
from uuid import uuid4

from src.config import (
    DATABASE_URL,
    JOB_TTL_SECONDS,
    JOB_VIDEOS_DIR,
    PRIMARY_MODEL_PATH,
    REDIS_URL,
    RQ_QUEUE_NAME,
    WORKER_MAX_CONCURRENT_JOBS,
    YOLO_CONFIDENCE_THRESHOLD,
)
from src.detector import DetectionError, TrackSessionStats, YOLOTrafficDetector
from src.repository import DatabaseManager, VideoJobRepository
from src.risk_engine import RoadRiskEngine
from src.video_processor import (
    VideoProcessingError,
    inspect_video,
    open_video_capture,
    register_active_video,
    unregister_active_video,
)

_MODEL_LOCK = threading.Lock()
_SHARED_DETECTOR: Optional[YOLOTrafficDetector] = None
_LOCAL_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(1, WORKER_MAX_CONCURRENT_JOBS),
    thread_name_prefix="srs_worker",
)
_ACTIVE_JOBS_SEM = threading.BoundedSemaphore(max(1, WORKER_MAX_CONCURRENT_JOBS))


def get_worker_detector(allow_download: bool = False) -> Optional[YOLOTrafficDetector]:
    """Load the read-only YOLO weights once per worker process."""
    global _SHARED_DETECTOR
    with _MODEL_LOCK:
        if _SHARED_DETECTOR is not None and _SHARED_DETECTOR.is_loaded:
            return _SHARED_DETECTOR
        det = YOLOTrafficDetector(model_path=PRIMARY_MODEL_PATH)
        try:
            det.load_model(allow_download=allow_download)
            _SHARED_DETECTOR = det
            return det
        except DetectionError:
            return None


def worker_health_status(redis_url: str = REDIS_URL) -> Dict[str, object]:
    """Return Redis connectivity and model readiness without raising."""
    redis_ok = False
    try:
        import redis

        client = redis.from_url(redis_url, socket_connect_timeout=1.5, socket_timeout=1.5)
        redis_ok = bool(client.ping())
    except Exception:
        redis_ok = False

    return {
        "redis_connected": redis_ok,
        "queue_name": RQ_QUEUE_NAME,
        "max_concurrent_jobs": WORKER_MAX_CONCURRENT_JOBS,
        "model_loaded": bool(_SHARED_DETECTOR and _SHARED_DETECTOR.is_loaded),
    }


def process_video_job(
    job_id: str,
    video_path_str: str,
    database_url: Optional[str] = None,
    frame_step: int = 2,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    detector: Optional[YOLOTrafficDetector] = None,
    allow_model_download: bool = False,
) -> Dict[str, object]:
    """Execute one video-monitoring job with completely isolated ByteTrack & risk state."""
    db_manager = DatabaseManager(database_url or DATABASE_URL)
    db_manager.create_schema()
    jobs = VideoJobRepository(db_manager)

    video_path = Path(video_path_str)
    register_active_video(video_path)
    tracker = None
    cap = None

    with _ACTIVE_JOBS_SEM:
        try:
            meta = inspect_video(video_path)
            total_frames = int(meta.frame_count or 0)
            jobs.update(job_id, status="processing", progress_pct=1, total_frames=total_frames)

            active_detector = detector or get_worker_detector(allow_download=allow_model_download)
            stats = TrackSessionStats()
            risk_engine = RoadRiskEngine()
            step = max(1, int(frame_step))

            if active_detector is not None and active_detector.is_loaded:
                tracker = active_detector.create_session_tracker()
                mode = "YOLO11n + Isolated ByteTrack"
            else:
                mode = "OpenCV Only (YOLO model unavailable)"

            cap = open_video_capture(video_path)
            frame_idx = 0
            last_assessment = None
            t_start = time.perf_counter()

            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if frame_idx % step == 0:
                    if active_detector is not None and tracker is not None:
                        dets = active_detector.track_with_session(
                            frame_bgr,
                            session_tracker=tracker,
                            conf_threshold=conf_threshold,
                        )
                        h, w = frame_bgr.shape[:2]
                        last_assessment = risk_engine.evaluate(dets, w, h)
                    else:
                        dets = []
                    stats.update(dets)

                    if total_frames > 0 and (stats.frames_processed % 10 == 0):
                        pct = min(99, int(round((frame_idx + 1) * 100 / total_frames)))
                        jobs.update(
                            job_id,
                            progress_pct=pct,
                            frames_processed=stats.frames_processed,
                        )
                frame_idx += 1

            elapsed_s = max(0.001, time.perf_counter() - t_start)
            summary = {
                "processor_mode": mode,
                "frames_processed": stats.frames_processed,
                "total_frames": total_frames or frame_idx,
                "elapsed_seconds": round(elapsed_s, 3),
                "processing_fps": round(stats.frames_processed / elapsed_s, 2),
                "raw_detection_events": stats.raw_detection_events,
                "unique_track_count": stats.unique_track_count,
                "unique_by_class": stats.unique_counts_by_class(),
                "final_risk_level": last_assessment.level if last_assessment else "SAFE",
                "final_risk_reason": (
                    last_assessment.reason
                    if last_assessment
                    else "No pedestrian-vehicle detections evaluated."
                ),
                "risk_event_count": last_assessment.risk_event_count if last_assessment else 0,
            }
            jobs.update(
                job_id,
                status="completed",
                progress_pct=100,
                frames_processed=stats.frames_processed,
                total_frames=total_frames or frame_idx,
                result=summary,
            )
            return summary

        except Exception as exc:
            jobs.update(job_id, status="failed", error_message=str(exc))
            return {"status": "failed", "error": str(exc)}
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if tracker is not None:
                tracker.close()
            db_manager.dispose()
            unregister_active_video(video_path)
            # Clean up job staging file inside JOB_VIDEOS_DIR once processing finishes.
            try:
                job_dir = JOB_VIDEOS_DIR.resolve()
                if video_path.resolve().parent == job_dir and video_path.is_file():
                    video_path.unlink()
            except OSError:
                pass


def enqueue_video_job(
    video_path: Path,
    filename: str,
    database_url: str = DATABASE_URL,
    owner_user_id: Optional[int] = None,
    frame_step: int = 2,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    redis_url: str = REDIS_URL,
    queue_name: str = RQ_QUEUE_NAME,
    allow_local_fallback: bool = True,
) -> Dict[str, object]:
    """Create a job row and dispatch to Redis/RQ (with optional local fallback)."""
    job_id = f"job_{uuid4().hex}"
    db_manager = DatabaseManager(database_url)
    try:
        db_manager.create_schema()
        jobs = VideoJobRepository(db_manager)
        record = jobs.create(
            job_id=job_id,
            filename=filename,
            video_key=str(video_path),
            owner_user_id=owner_user_id,
        )

        try:
            import redis
            from rq import Queue

            conn = redis.from_url(redis_url, socket_connect_timeout=1.5, socket_timeout=1.5)
            conn.ping()
            queue = Queue(queue_name, connection=conn)
            # Do NOT pass database_url over Redis/RQ payloads or worker logs;
            # workers read DATABASE_URL from their own secure environment.
            queue.enqueue(
                process_video_job,
                job_id,
                str(video_path),
                None,
                int(frame_step),
                float(conf_threshold),
                job_id=job_id,
                job_timeout=600,
            )
            record["dispatch_mode"] = "redis_rq"
            return record
        except Exception:
            if not allow_local_fallback:
                jobs.update(job_id, status="failed", error_message="Redis queue unavailable.")
                raise RuntimeError("Redis queue is unavailable and local fallback is disabled.")
            _LOCAL_EXECUTOR.submit(
                process_video_job,
                job_id,
                str(video_path),
                database_url,
                int(frame_step),
                float(conf_threshold),
            )
            record["dispatch_mode"] = "local_threadpool"
            return record
    finally:
        db_manager.dispose()


def cleanup_expired_jobs(
    database_url: str = DATABASE_URL,
    ttl_seconds: int = JOB_TTL_SECONDS,
) -> int:
    """Remove completed/failed job records older than `ttl_seconds`."""
    db_manager = DatabaseManager(database_url)
    try:
        db_manager.create_schema()
        jobs = VideoJobRepository(db_manager)
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max(60, int(ttl_seconds)))
        removed = 0
        for item in jobs.list(limit=500):
            if item["status"] not in ("completed", "failed"):
                continue
            try:
                updated = datetime.fromisoformat(item["updated_at"])
                if updated.tzinfo is None:
                    updated = updated.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if updated < cutoff:
                if jobs.delete(item["id"]):
                    removed += 1
        return removed
    finally:
        db_manager.dispose()


def run_rq_worker() -> None:
    """CLI entrypoint for the containerized Redis/RQ AI worker."""
    import redis
    from rq import SimpleWorker, Worker

    conn = redis.from_url(REDIS_URL)
    worker_cls = SimpleWorker if hasattr(SimpleWorker, "execute_job") and not hasattr(__import__("os"), "fork") else Worker
    worker = worker_cls([RQ_QUEUE_NAME], connection=conn)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    run_rq_worker()
