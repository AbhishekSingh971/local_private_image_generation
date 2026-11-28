import base64
from datetime import datetime, timezone
import gc
import hmac
import secrets
import io
import json
import os
import platform
import re
import subprocess
import shutil
import tempfile
import sys
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

# Keep basic CPU inference conservative; model download telemetry is disabled.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")

import requests
import importlib
from importlib import metadata as package_metadata
from flask import Flask, request, send_from_directory, send_file, jsonify, render_template, redirect, url_for, session
from PIL import Image, ImageOps, UnidentifiedImageError
import pipeline_orchestration
from compute_routing import select_compute_backend, select_generation_backend
from image_generation import build_generation_prompts, infer_reference_strength, resolve_generation_seed, resolve_image_dimensions, resolve_image_inference_steps, validate_image_preset
from image_upscaling import resolve_upscale_options, upscale_image
from face_restoration import resolve_face_restoration_options, restore_faces
from identity_evaluation import evaluate_identity_similarity
from identity_prompt import ensure_face_identity_trigger
from video_quality import evaluate_video_identity
from model_artifacts import safe_extract_lora_bundle, sha256_bytes
from private_data_crypto import encryption_configured
from model_registry import model_configuration, resolve_model_family, supports_face_lora
from prompt_compiler import build_structured_prompt
from instruction_policy import build_instruction_guidance
from scene_validation import evaluate_scene_integrity
from regional_inpainting import normalize_edit_mask, run_sd15_regional_inpainting
from generation_contracts import preserve_generation_text
from geometry_analysis import analyze_geometry
from face_profiles import (
    DATA_DIR,
    LORA_DIR,
    PROFILES_DIR,
    GLOBAL_BODY_PROFILE_ID,
    GLOBAL_BODY_PROFILE_NAME,
    GLOBAL_BODY_PROFILE_TOKEN,
    ensure_global_body_profile,
    is_global_body_profile,
    create_profile,
    delete_profile,
    dataset_images,
    dataset_dir,
    get_profile,
    list_profiles,
    model_path,
    full_finetune_model_path,
    ensure_full_finetune_model_cached,
    profile_model_training_mode,
    set_profile_model_training_mode,
    profile_ready_for_backend,
    save_profile_image,
    update_profile,
    validate_profile_id,
)
from pose_validation import assess_face_geometry, build_pose_control_image, estimate_head_pose, validate_pose_target
from training_generation import targets_for_dataset_type
from image_quality import assess_image_quality
from safe_diagnostics import format_exception_detail
from training_modes import (
    TRAINING_MODE_FULL_FINETUNE,
    TRAINING_MODE_LORA,
    FULL_FINETUNE_MIN_VRAM_GB,
    resolve_training_mode,
    validate_training_settings,
    validate_training_vram,
)

from studio_db import (
    count_assets,
    create_asset,
    database_status,
    database_url_configured,
    ensure_schema,
    private_data_encryption_status,
    create_face_dataset_group,
    delete_face_dataset_group,
    delete_face_photo,
    get_face_dataset_group,
    get_face_photo_bytes,
    list_face_dataset_group_photo_records,
    get_face_profile_record,
    insert_face_profile_record,
    list_face_dataset_groups,
    list_face_profile_records,
    update_face_dataset_group,
    update_face_photo,
    update_face_dataset_job,
    get_face_dataset_job,
    create_face_dataset_job,
    list_face_dataset_jobs,
    update_face_photo_validation,
    update_face_photo_approval,
    list_face_photo_records,
    get_face_model_bundle,
    get_face_model_version,
    list_face_model_versions,
    save_face_model_version,
    list_asset_filenames,
    save_face_model_bundle,
    delete_asset,
    get_asset,
    list_assets,
    update_asset,
)

INPUT_DIR = DATA_DIR / "inputs"
OUTPUT_DIR = DATA_DIR / "outputs"
VIDEO_OUTPUT_DIR = DATA_DIR / "videos"
MODEL_DIR = APP_DIR / "models" / "stable-diffusion-v1-5"
MOTION_DIR = APP_DIR / "models" / "animatediff-motion-adapter-v1-5-2"
for folder in (INPUT_DIR, OUTPUT_DIR, VIDEO_OUTPUT_DIR, MODEL_DIR, LORA_DIR):
    folder.mkdir(parents=True, exist_ok=True)

class _LazyTorch:
    """Load PyTorch only when an inference/training endpoint actually needs it.

    Lightweight web hosting (for example Render's small instances) can serve the
    dashboard and database-backed library without importing the large ML runtime
    during Gunicorn worker startup.
    """
    def __getattr__(self, name):
        module = importlib.import_module("torch")
        globals()["torch"] = module
        return getattr(module, name)


torch = _LazyTorch()

Image.MAX_IMAGE_PIXELS = 40_000_000
app = Flask(__name__)
APP_ENV = (os.environ.get("APP_ENV") or "development").strip().lower()
APP_ACCESS_PASSWORD = os.environ.get("APP_ACCESS_PASSWORD", "")
APP_ACCESS_PASSWORD_HASH = os.environ.get("APP_ACCESS_PASSWORD_HASH", "")
APP_ACCESS_GATE_ENABLED = bool(APP_ACCESS_PASSWORD or APP_ACCESS_PASSWORD_HASH)
APP_SECRET_KEY = os.environ.get("APP_SECRET_KEY") or os.environ.get("SECRET_KEY") or ""
_PRIVATE_DATA_ENCRYPTION_CHECKED = False
_PRIVATE_DATA_ENCRYPTION_READY = False
_PRIVATE_DATA_ENCRYPTION_ERROR = ""
app.secret_key = APP_SECRET_KEY or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=(APP_ENV == "production"),
    PERMANENT_SESSION_LIFETIME=60 * 60 * 12,
)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
MODEL_ID = os.environ.get("SD_MODEL_ID", "").strip() or "stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_PATH_OVERRIDE = os.environ.get("SD_MODEL_PATH", "").strip()

pipe = None
pipeline_mode = None
pipeline_device = None
pipeline_family = None
pipeline_profile_key = None
active_lora = None
model_error = None
video_pipe = None
active_video_lora = None
video_model_error = None
model_lock = threading.RLock()
generation_lock = threading.Lock()
TRAINING_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-lora-train")
LOCAL_TRAIN_JOBS = {}
LOCAL_TRAIN_JOBS_LOCK = threading.Lock()
LEGACY_MEDIA_MIGRATION_LOCK = threading.Lock()
LEGACY_MEDIA_MIGRATED = False
GENERATION_PROGRESS = {}
GENERATION_PROGRESS_LOCK = threading.RLock()
FACE_DATASET_JOB_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-dataset-generation")
FACE_DATASET_JOB_LOCK = threading.RLock()
FACE_DATASET_JOB_EVENTS: dict[str, threading.Event] = {}
FACE_DATASET_JOB_FUTURES = {}
FACE_DATASET_STARTING = False
REGIONAL_INPAINT_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="regional-inpaint")
REGIONAL_INPAINT_JOBS = {}
REGIONAL_INPAINT_JOBS_LOCK = threading.RLock()


def _set_generation_progress(task_id, *, asset_type, backend, status, progress, current_step=0, total_steps=0, stage="", message=""):
    if backend in {"runpod", "cloud_gpu"}:
        backend = "cloud_gpu"
    if not re.fullmatch(r"[a-f0-9]{32}", str(task_id or "")):
        return
    now = time.time()
    record = {
        "task_id": task_id, "asset_type": asset_type, "backend": backend,
        "status": status, "progress": max(0, min(100, int(progress))),
        "current_step": max(0, int(current_step or 0)),
        "total_steps": max(0, int(total_steps or 0)),
        "stage": str(stage or "")[:80], "message": str(message or "")[:300],
        "updated_at": now,
    }
    with GENERATION_PROGRESS_LOCK:
        previous = GENERATION_PROGRESS.get(task_id, {})
        record["created_at"] = previous.get("created_at", now)
        GENERATION_PROGRESS[task_id] = record
        while len(GENERATION_PROGRESS) > 200:
            oldest = next(iter(GENERATION_PROGRESS))
            if oldest == task_id and len(GENERATION_PROGRESS) > 1:
                oldest = next(key for key in GENERATION_PROGRESS if key != task_id)
            GENERATION_PROGRESS.pop(oldest, None)


def _get_generation_progress(task_id):
    with GENERATION_PROGRESS_LOCK:
        progress = GENERATION_PROGRESS.get(task_id)
        return dict(progress) if progress else None


@app.get("/api/generation-progress/<task_id>")
def api_generation_progress(task_id):
    if not re.fullmatch(r"[a-f0-9]{32}", task_id or ""):
        return jsonify(error="Invalid generation task ID."), 400
    progress = _get_generation_progress(task_id)
    if not progress:
        return jsonify(task_id=task_id, status="starting", progress=0, current_step=0,
                       total_steps=0, stage="starting", message="Waiting for the generation worker…")
    if progress.get("backend") == "cloud_gpu" and progress.get("status") not in {"completed", "failed", "cancelled"}:
        try:
            response = cloud_worker_request(
                "GET", f"/api/remote/generation-progress/{task_id}", timeout=(3, 5)
            )
            remote_progress = response.json()
            if remote_progress.get("task_id") == task_id:
                # Remote completion means the GPU finished; the local app still needs
                # to persist the returned bytes in PostgreSQL before the task is complete.
                remote_status = remote_progress.get("status", "running")
                remote_percent = remote_progress.get("progress", 0)
                remote_stage = remote_progress.get("stage", "")
                remote_message = remote_progress.get("message", "")
                if remote_status == "completed":
                    # The worker finished rendering, but the HTTP response body may
                    # still be transferring to this app instance. Do not move backwards
                    # if the local app has already advanced to database persistence.
                    remote_status = "running"
                    if progress.get("stage") == "saving":
                        remote_percent = progress.get("progress", 96)
                        remote_stage = "saving"
                        remote_message = progress.get("message", "Saving media to the library…")
                    else:
                        remote_percent = max(93, int(progress.get("progress", 0)))
                        remote_stage = "transferring"
                        remote_message = "GPU work finished; receiving the rendered file from the cloud worker…"
                _set_generation_progress(
                    task_id, asset_type=progress["asset_type"], backend="cloud_gpu",
                    status=remote_status, progress=remote_percent,
                    current_step=remote_progress.get("current_step", 0),
                    total_steps=remote_progress.get("total_steps", 0),
                    stage=remote_stage, message=remote_message,
                )
                progress = _get_generation_progress(task_id) or progress
        except Exception:
            # Generation remains active even if a status poll fails momentarily.
            pass
    return jsonify(progress)


def _truthy(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _cloud_worker_token() -> str:
    """Read the worker token using the current name or the documented alias."""
    return (
        os.environ.get("REMOTE_API_TOKEN", "").strip()
        or os.environ.get("GPU_WORKER_TOKEN", "").strip()
    )


def cloud_worker_configured() -> bool:
    """Whether the generic cloud GPU worker URL and token are configured."""
    return bool(os.environ.get("GPU_WORKER_URL", "").strip() and _cloud_worker_token())


def cloud_worker_url(path: str) -> str:
    base_url = (
        os.environ.get("GPU_WORKER_URL", "").strip()
    ).rstrip("/")
    if not base_url:
        raise RuntimeError(
            "Cloud GPU worker is not configured. Set GPU_WORKER_URL and either REMOTE_API_TOKEN "
            "or GPU_WORKER_TOKEN in .env, then restart the app."
        )
    parsed = urlparse(base_url)
    if parsed.scheme != "https" and parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise RuntimeError("The cloud GPU worker URL must use HTTPS.")
    return f"{base_url}{path}"


def cloud_worker_request(method: str, path: str, *, data=None, files=None, timeout=(15, 90)):
    url = cloud_worker_url(path)
    token = _cloud_worker_token()
    try:
        response = requests.request(
            method, url, headers={"Authorization": f"Bearer {token}"},
            data=data, files=files, timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach the configured cloud GPU worker at {urlparse(url).netloc}: {exc}"
        ) from exc
    if not response.ok:
        try:
            body = response.json()
            detail = body.get("error") or body.get("message") or response.text
        except (ValueError, AttributeError):
            detail = response.text
        raise RuntimeError(f"Cloud GPU worker returned HTTP {response.status_code}: {detail[:1200]}")
    return response

def cloud_worker_generate_image_async(*, data, files, task_id, cancelled=None):
    """Submit image work without holding a Cloudflare request open during GPU inference."""
    response = cloud_worker_request(
        "POST", "/api/remote/generate-async", data=data, files=files, timeout=(20, 45)
    )
    payload = response.json()
    remote_job_id = payload.get("job_id")
    if not remote_job_id:
        raise RuntimeError("Cloud GPU worker did not return an asynchronous generation job ID.")
    deadline = time.monotonic() + max(300, int(os.environ.get("CLOUD_GPU_JOB_TIMEOUT_SECONDS", "2400")))
    while time.monotonic() < deadline:
        if cancelled and cancelled():
            try:
                cloud_worker_request(
                    "POST", f"/api/remote/generation-cancel/{task_id}", timeout=(5, 10)
                )
            finally:
                raise RuntimeError("Face dataset generation was cancelled.")
        status_response = cloud_worker_request(
            "GET", f"/api/remote/generation-jobs/{remote_job_id}", timeout=(5, 12)
        )
        status_payload = status_response.json()
        state = status_payload.get("status", "queued")
        if state == "failed":
            raise RuntimeError(status_payload.get("error") or "Remote GPU image generation failed.")
        if state == "cancelled":
            raise RuntimeError("Remote GPU image generation was cancelled.")
        if state == "completed":
            return cloud_worker_request(
                "GET", f"/api/remote/generation-jobs/{remote_job_id}/result", timeout=(20, 90)
            )
        time.sleep(1.5)
    raise RuntimeError(
        "Cloud GPU generation exceeded the configured job wait limit. The remote job may still be running; "
        "check its worker status before retrying to avoid duplicate GPU work."
    )



def cloud_worker_regional_inpaint_async(*, data, files, task_id, progress_callback=None):
    """Submit regional inpainting as a worker job and poll without a long proxy request."""
    response = cloud_worker_request(
        "POST", "/api/remote/regional-inpaint-async",
        data=data, files=files, timeout=(20, 45),
    )
    payload = response.json()
    remote_job_id = payload.get("job_id")
    if not remote_job_id:
        raise RuntimeError("Cloud GPU worker did not return a regional repair job ID.")
    if remote_job_id != task_id:
        raise RuntimeError("Cloud GPU worker returned a mismatched regional repair job ID.")
    deadline = time.monotonic() + max(300, int(os.environ.get("CLOUD_GPU_JOB_TIMEOUT_SECONDS", "2400")))
    while time.monotonic() < deadline:
        status_response = cloud_worker_request(
            "GET", f"/api/remote/generation-jobs/{remote_job_id}", timeout=(5, 12)
        )
        status_payload = status_response.json()
        remote_progress = status_payload.get("progress") or {}
        if progress_callback and isinstance(remote_progress, dict):
            try:
                progress_callback(
                    int(remote_progress.get("current_step") or 0),
                    int(remote_progress.get("total_steps") or data.get("steps") or 24),
                    str(remote_progress.get("message") or "Regional repair running on the cloud GPU."),
                )
            except (TypeError, ValueError):
                pass
        state = status_payload.get("status", "queued")
        if state == "failed":
            raise RuntimeError(status_payload.get("error") or "Remote GPU regional inpainting failed.")
        if state == "cancelled":
            raise RuntimeError("Remote GPU regional inpainting was cancelled.")
        if state == "completed":
            return cloud_worker_request(
                "GET", f"/api/remote/generation-jobs/{remote_job_id}/result", timeout=(20, 90)
            )
        time.sleep(1.5)
    raise RuntimeError(
        "Cloud GPU regional repair exceeded the configured job wait limit. The remote job may still be running; "
        "check its worker status before submitting another repair."
    )


# Compatibility aliases keep older routes and integrations working.
runpod_configured = cloud_worker_configured
_runpod_url = cloud_worker_url
runpod_request = cloud_worker_request


def _local_gpu_details() -> dict:
    """Report GPUs actually usable by this PyTorch installation (CUDA).

    Render web services do not expose a local CUDA GPU. Avoid loading PyTorch
    just to answer a GPU-status request there; the configured cloud worker is
    checked independently.
    """
    details = {"available": False, "name": None, "vram_gb": None}
    if os.environ.get("RENDER") and not _truthy(os.environ.get("ALLOW_LOCAL_TORCH_ON_RENDER")):
        details["message"] = "Local CUDA probing is disabled on Render; use the configured cloud GPU worker."
        return details
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            details.update({
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            })
    except Exception as exc:
        details["error"] = str(exc)
    return details


def _compute_options(probe_cloud: bool = False) -> dict:
    local = _local_gpu_details()
    configured = cloud_worker_configured()
    cloud = {"available": False, "name": None, "vram_gb": None}
    cloud_error = None
    if probe_cloud and configured:
        try:
            response = cloud_worker_request("GET", "/api/remote/health", timeout=(8, 12))
            payload = response.json()
            if payload.get("cuda_available") is True:
                cloud.update({
                    "available": True,
                    "name": payload.get("gpu_name") or "Cloud GPU",
                    "vram_gb": payload.get("vram_gb"),
                })
            else:
                cloud_error = payload.get("error") or "Cloud worker reports no CUDA GPU."
        except (RuntimeError, ValueError) as exc:
            cloud_error = str(exc)

    available = ["cpu"]
    if local["available"]:
        available.append("local_gpu")
    if cloud["available"]:
        available.append("cloud_gpu")
    auto_backend = "local_gpu" if local["available"] else ("cloud_gpu" if cloud["available"] else "cpu")
    return {
        "local_gpu": local,
        "cloud_gpu": cloud,
        "gpu_worker_configured": configured,
        "cloud_worker_configured": configured,
        "available_backends": available,
        "auto_backend": auto_backend,
        "cloud_error": cloud_error,
        "message": (
            f"Using local GPU: {local['name']}."
            if auto_backend == "local_gpu" else
            f"Local CUDA GPU not detected; cloud GPU available: {cloud['name']}."
            if auto_backend == "cloud_gpu" else
            "No usable GPU detected. CPU is available; configure a running cloud GPU worker for acceleration."
        ),
    }


def _resolve_compute_backend(form, *, generation: bool = False) -> str:
    """Resolve compute for generation or other workflows.

    Image/video generation intentionally prefers the GHive worker and falls
    back to local CPU. Other workflows retain the existing local-CUDA-first
    policy so training and utilities are not silently rerouted.
    """
    gpu_enabled = _truthy(form.get("use_gpu", form.get("use_runpod")))
    if not gpu_enabled:
        return "cpu"
    requested = (form.get("compute_backend") or "auto").strip().lower()

    if generation:
        # Always probe GHive in Auto mode, even if this machine has CUDA.
        options = _compute_options(
            probe_cloud=requested in {"auto", "runpod", "cloud_gpu"}
        )
        return select_generation_backend(
            True, requested,
            cloud_gpu_available=options["cloud_gpu"]["available"],
        )

    local_available = bool(torch.cuda.is_available())
    probe_cloud = requested in {"runpod", "cloud_gpu"} or (requested == "auto" and not local_available)
    options = _compute_options(probe_cloud=probe_cloud)
    selected = select_compute_backend(
        True, requested,
        local_gpu_available=options["local_gpu"]["available"],
        cloud_gpu_available=options["cloud_gpu"]["available"],
    )
    return "cloud_gpu" if selected == "runpod" else selected


def _clean_generation_text(value: str, field_name: str) -> str:
    """Preserve the entire prompt; no application-level character truncation."""
    return preserve_generation_text(value, field_name)


def _clean_prompt(value: str, field_name: str, limit: int) -> str:
    value = (value or "").strip()
    if len(value) > limit:
        raise ValueError(f"{field_name} must be {limit} characters or fewer.")
    return value


def _parse_uploads(file_storages, *, max_files=30):
    selected = [item for item in file_storages if item and item.filename]
    if len(selected) > max_files:
        raise ValueError(f"Upload at most {max_files} photos at a time.")
    prepared = []
    for item in selected:
        raw = item.stream.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("Each photo must be 8 MB or smaller.")
        try:
            with Image.open(io.BytesIO(raw)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise ValueError("One file is not a valid PNG, JPG or WEBP image.")
        if image.width < 128 or image.height < 128:
            raise ValueError("Each photo must be at least 128 × 128 pixels.")
        prepared.append(image.copy())
    return prepared


OUTPUT_RESOLUTIONS = {"native": None, "hd": 1280, "1080p": 1920, "4k": 3840}

def _parse_output_resolution(value: str) -> tuple[str, int | None]:
    key = (value or "native").strip().lower()
    if key not in OUTPUT_RESOLUTIONS:
        raise ValueError("Choose Native, HD, Full HD 1080p, or 4K output.")
    return key, OUTPUT_RESOLUTIONS[key]

def _resize_image_file(path: Path, max_edge: int | None) -> None:
    """Lanczos resize changes pixel dimensions, not generated detail."""
    if not max_edge:
        return
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        edge = max(image.size)
        if edge >= max_edge:
            return
        ratio = max_edge / edge
        size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
        image.resize(size, Image.Resampling.LANCZOS).save(path, format="PNG", optimize=True)

def _resize_video_file(path: Path, max_edge: int | None) -> None:
    """Resize video with bundled imageio-ffmpeg while preserving aspect ratio."""
    if not max_edge:
        return
    import imageio_ffmpeg
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    temp_path = path.with_name(path.stem + "_resized.mp4")
    scale_filter = (
        f"scale='if(gte(iw,ih),{max_edge},-2)':"
        f"'if(gte(iw,ih),-2,{max_edge})':flags=lanczos"
    )
    try:
        completed = subprocess.run(
            [executable, "-y", "-i", str(path), "-vf", scale_filter,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
             "-pix_fmt", "yuv420p", "-c:a", "copy", str(temp_path)],
            capture_output=True, text=True, timeout=900, check=False,
        )
        if completed.returncode != 0 or not temp_path.is_file() or temp_path.stat().st_size == 0:
            detail = (completed.stderr or "FFmpeg did not create a valid resized video.")[-1200:]
            raise RuntimeError("Video resizing failed: " + detail)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

def _save_generated_png(image) -> str:
    filename = f"{uuid.uuid4().hex}.png"
    image.save(OUTPUT_DIR / filename, format="PNG", optimize=True)
    return filename


def _migrate_legacy_output_files():
    """Import output files from earlier versions into the persistent asset library once."""
    global LEGACY_MEDIA_MIGRATED
    if LEGACY_MEDIA_MIGRATED:
        return
    with LEGACY_MEDIA_MIGRATION_LOCK:
        if LEGACY_MEDIA_MIGRATED:
            return
        try:
            for asset_type, folder, extensions, mime_type in (
                ("image", OUTPUT_DIR, {".png", ".jpg", ".jpeg", ".webp"}, None),
                ("video", VIDEO_OUTPUT_DIR, {".mp4", ".webm", ".mov"}, None),
            ):
                known = list_asset_filenames(asset_type)
                for path in sorted(folder.iterdir()):
                    if not path.is_file() or path.suffix.lower() not in extensions or path.name in known:
                        continue
                    if path.stat().st_size <= 0 or path.stat().st_size > 512 * 1024 * 1024:
                        app.logger.warning("Skipped legacy media file outside the supported size range: %s", path.name)
                        continue
                    detected_mime = (
                        "image/png" if path.suffix.lower() == ".png" else
                        "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else
                        "image/webp" if path.suffix.lower() == ".webp" else
                        "video/mp4" if path.suffix.lower() == ".mp4" else
                        "video/webm" if path.suffix.lower() == ".webm" else
                        "video/quicktime"
                    )
                    try:
                        create_asset(
                            asset_type=asset_type,
                            title=f"Imported {asset_type} · {path.stem[:80]}",
                            filename=path.name, mime_type=detected_mime,
                            media_data=path.read_bytes(),
                            prompt="", negative_prompt="", profile_id=None, profile_name=None,
                            backend="legacy_import", generation_mode="legacy",
                        )
                        known.add(path.name)
                    except Exception:
                        app.logger.exception("Could not import legacy media file %s", path.name)
                        return
            LEGACY_MEDIA_MIGRATED = True
        except Exception:
            app.logger.exception("Could not inspect legacy output folders for database migration")


def _safe_list_assets(asset_type=None, limit=200):
    try:
        _migrate_legacy_output_files()
        return list_assets(asset_type, limit)
    except Exception:
        app.logger.exception("Media library is unavailable")
        return []


def _safe_asset_count(asset_type):
    try:
        _migrate_legacy_output_files()
        return count_assets(asset_type)
    except Exception:
        app.logger.exception("Media count is unavailable")
        return 0


def _safe_profile_count():
    try:
        return len(list_profiles())
    except Exception:
        app.logger.exception("Face profile store is unavailable")
        return 0


def _persist_generated_asset(asset_type, filename, *, title, prompt, negative_prompt, profile, backend, generation_mode, original_prompt=None, upsampled_prompt="", model_family="sd15", generation_metadata=None):
    folder = OUTPUT_DIR if asset_type == "image" else VIDEO_OUTPUT_DIR
    path = folder / Path(filename).name
    try:
        return create_asset(
            asset_type=asset_type,
            title=title or prompt[:100] or ("Generated image" if asset_type == "image" else "Generated video"),
            filename=path.name,
            mime_type="image/png" if asset_type == "image" else "video/mp4",
            media_data=path.read_bytes(),
            prompt=prompt,
            negative_prompt=negative_prompt,
            original_prompt=original_prompt if original_prompt is not None else prompt,
            upsampled_prompt=upsampled_prompt,
            model_family=model_family,
            profile_id=profile["id"] if profile else None,
            profile_name=profile["name"] if profile else None,
            backend=backend,
            generation_mode=generation_mode,
            generation_metadata=generation_metadata or {},
        )
    except Exception as exc:
        app.logger.exception("Could not persist generated media to the database")
        raise RuntimeError(
            "The media was generated but could not be saved to the database. Check DATABASE_URL and database permissions. The local output copy remains in " + str(path)
        ) from exc


def _approved_profile_reference_images(profile_id: str):
    if not database_url_configured():
        return []
    records = list_face_photo_records(profile_id)
    approved = [
        record for record in records
        if record.get("training_approval_status") == "approved" and record.get("image_data")
    ][:20]
    images = []
    for record in approved:
        with Image.open(io.BytesIO(record["image_data"])) as source:
            images.append(ImageOps.exif_transpose(source).convert("RGB").copy())
    return images


def _evaluate_profile_identity(profile_id: str, generated_image) -> dict:
    """Compare generated output against only human-approved profile references."""
    if not os.environ.get("FACE_IDENTITY_ONNX_MODEL", "").strip():
        return {"status": "not_configured", "reason": "No licensed ArcFace-compatible ONNX model is configured."}
    try:
        references = _approved_profile_reference_images(profile_id)
        return evaluate_identity_similarity(references, generated_image)
    except Exception:
        app.logger.warning("Identity similarity evaluation unavailable for profile %s", profile_id, exc_info=True)
        return {"status": "not_assessed", "reason": "Could not load approved reference photos for identity comparison."}


def _evaluate_profile_video_identity(profile_id: str, video_path: Path) -> dict:
    if not os.environ.get("FACE_IDENTITY_ONNX_MODEL", "").strip():
        return {"status": "not_configured", "reason": "No licensed ArcFace-compatible ONNX model is configured."}
    try:
        references = _approved_profile_reference_images(profile_id)
        return evaluate_video_identity(video_path, references)
    except Exception:
        app.logger.warning("Video identity consistency evaluation unavailable for profile %s", profile_id, exc_info=True)
        return {"status": "not_assessed", "reason": "Could not load approved reference photos for video comparison."}



def _generation_metadata(
    *, model_family, backend, seed, steps, width, height, output_width, output_height,
    aspect_ratio, generation_mode, strength, ai_upscale, upscale_options,
    upscale_warning="", quality_report=None, prompt_token_count=None, profile=None,
    identity_conditioning=None, face_restore_options=None, face_restore_warning="", face_restore_status="not_requested",
):
    """Capture enough provenance to reproduce or compare a generated asset."""
    config = model_configuration(model_family)
    try:
        diffusers_version = package_metadata.version("diffusers")
    except package_metadata.PackageNotFoundError:
        diffusers_version = None
    upscale_status = (
        "failed_fallback" if upscale_warning else
        "completed" if ai_upscale else "not_requested"
    )
    return {
        "schema_version": 1,
        "model": {
            "family": model_family,
            "model_id": config.get("model_id"),
            "source": str(config.get("source") or ""),
            "diffusers_version": diffusers_version,
        },
        "compute": {"backend": backend},
        "sampling": {
            "seed": int(seed),
            "steps": int(steps),
            "guidance_scale": 1.0 if model_family == "flux2_klein" else 7.5,
            "strength": float(strength) if generation_mode == "img2img" else None,
        },
        "canvas": {
            "aspect_ratio": aspect_ratio,
            "requested_width": int(width),
            "requested_height": int(height),
            "output_width": int(output_width),
            "output_height": int(output_height),
        },
        "generation_mode": generation_mode,
        "identity_profile_id": profile.get("id") if profile else None,
        "identity_conditioning": identity_conditioning or {
            "face_profile_selected": bool(profile),
            "face_adapter_loaded": None,
            "body_adapter_loaded": None,
            "trigger_token_applied": None,
            "note": "Runtime adapter details were not reported by this generation path.",
        },
        "prompt_token_count": prompt_token_count,
        "prompt_contract_version": 1,
        "upscaling": {
            "enabled": bool(ai_upscale),
            "status": upscale_status,
            "model_id": upscale_options.get("model_id") if ai_upscale else None,
            "steps": upscale_options.get("steps") if ai_upscale else None,
            "warning": upscale_warning[:500] if upscale_warning else None,
        },
        "quality": quality_report or {"status": "not_assessed", "reasons": []},
        "face_restoration": {
            "enabled": bool((face_restore_options or {}).get("enabled")),
            "status": "failed_fallback" if face_restore_warning else face_restore_status,
            "weight": (face_restore_options or {}).get("weight") if (face_restore_options or {}).get("enabled") else None,
            "warning": face_restore_warning[:500] if face_restore_warning else None,
        },
    }


def _persist_face_model_bundle(profile_id: str, backend: str, bundle_data: bytes | None = None, file_count: int | None = None):
    """Back up a trained LoRA into PostgreSQL when DATABASE_URL is configured."""
    if not database_url_configured():
        return None
    if bundle_data is None:
        folder = model_path(profile_id)
        if not folder.is_dir():
            raise RuntimeError("Trained LoRA output folder is missing.")
        files = [item for item in folder.rglob("*") if item.is_file()]
        if not files:
            raise RuntimeError("No trained LoRA files were produced.")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for item in files:
                archive.write(item, arcname=item.relative_to(folder).as_posix())
        bundle_data = buffer.getvalue()
        file_count = len(files)
    filename = f"{profile_id}-{backend}-lora.zip"
    approved_count = sum(
        1 for record in list_face_photo_records(profile_id)
        if record.get("training_approval_status") == "approved"
    )
    version = save_face_model_version(
        profile_id, backend, filename, bundle_data, int(file_count or 1),
        metadata={
            "model_family": "sd15",
            "trainer": "train_face_lora.py",
            "approved_photo_count": approved_count,
        },
    )
    latest = save_face_model_bundle(
        profile_id, backend, filename, bundle_data, int(file_count or 1),
    )
    return {"latest": latest, "version": version}


def _approved_profile_training_paths(profile_id: str) -> list[Path]:
    """Return only database-backed photos explicitly approved by a human reviewer."""
    records = list_face_photo_records(profile_id)
    approved_names = {
        Path(str(record.get("filename") or "")).name
        for record in records
        if record.get("training_approval_status") == "approved"
    }
    return [path for path in dataset_images(profile_id) if path.name in approved_names]


def _run_local_training(
    profile_id: str, steps: int, resolution: int, job_id: str,
    approved_filenames: list[str], training_mode: str = TRAINING_MODE_LORA,
) -> None:
    profile = get_profile(profile_id)
    if not profile:
        return
    training_mode = resolve_training_mode(training_mode)
    script_name = (
        "train_face_finetune.py"
        if training_mode == TRAINING_MODE_FULL_FINETUNE else "train_face_lora.py"
    )
    args = [
        sys.executable, str(APP_DIR / script_name),
        "--profile-id", profile_id,
        "--steps", str(steps),
        "--resolution", str(resolution),
        "--mixed-precision", "fp16",
    ]
    if training_mode == TRAINING_MODE_LORA:
        args.extend(["--output-name", profile_id, "--token", profile["token"]])
    for name in approved_filenames:
        args.extend(["--approved-filename", name])
    with LOCAL_TRAIN_JOBS_LOCK:
        LOCAL_TRAIN_JOBS[job_id] = {
            "status": "running", "profile_id": profile_id, "training_mode": training_mode,
        }
    try:
        completed = subprocess.run(
            args, cwd=APP_DIR, capture_output=True, text=True, timeout=8 * 60 * 60,
            check=False,
        )
        logs = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
        if training_mode == TRAINING_MODE_FULL_FINETUNE:
            artifact_ready = (
                (full_finetune_model_path(profile_id) / "config.json").is_file()
                and (full_finetune_model_path(profile_id) / "diffusion_pytorch_model.safetensors").is_file()
            )
        else:
            artifact_ready = (
                (model_path(profile_id) / "pytorch_lora_weights.safetensors").is_file()
                or (model_path(profile_id) / "pytorch_lora_weights.bin").is_file()
            )
        if completed.returncode != 0 or not artifact_ready:
            error = logs[-3500:] or f"Trainer exited with code {completed.returncode} or did not save its model artifact."
            update_profile(
                profile_id, local_training_state="failed",
                local_training_error=error, local_model_ready=False,
            )
            with LOCAL_TRAIN_JOBS_LOCK:
                LOCAL_TRAIN_JOBS[job_id] = {
                    "status": "failed", "error": error, "logs": logs[-5000:],
                    "training_mode": training_mode,
                }
            return

        set_profile_model_training_mode(profile_id, training_mode)
        if training_mode == TRAINING_MODE_LORA:
            _persist_face_model_bundle(profile_id, "local")
        update_profile(
            profile_id, local_training_state="completed",
            local_training_error=None, local_model_ready=True,
        )
        message = (
            "Full SD 1.5 U-Net fine-tuning completed locally."
            if training_mode == TRAINING_MODE_FULL_FINETUNE
            else "Face LoRA trained locally."
        )
        with LOCAL_TRAIN_JOBS_LOCK:
            LOCAL_TRAIN_JOBS[job_id] = {
                "status": "completed", "message": message,
                "training_mode": training_mode, "logs": logs[-5000:],
            }
    except Exception as exc:
        error = str(exc)
        update_profile(
            profile_id, local_training_state="failed",
            local_training_error=error, local_model_ready=False,
        )
        with LOCAL_TRAIN_JOBS_LOCK:
            LOCAL_TRAIN_JOBS[job_id] = {
                "status": "failed", "error": error, "training_mode": training_mode,
            }


def _request_is_same_origin() -> bool:
    origin = (request.headers.get("Origin") or "").strip()
    if origin:
        try:
            return urlparse(origin).netloc.lower() == request.host.lower()
        except ValueError:
            return False
    return (request.headers.get("Sec-Fetch-Site") or "").lower() != "cross-site"


def _production_private_data_ready() -> tuple[bool, str]:
    global _PRIVATE_DATA_ENCRYPTION_CHECKED, _PRIVATE_DATA_ENCRYPTION_READY, _PRIVATE_DATA_ENCRYPTION_ERROR
    if _PRIVATE_DATA_ENCRYPTION_CHECKED:
        return _PRIVATE_DATA_ENCRYPTION_READY, _PRIVATE_DATA_ENCRYPTION_ERROR
    _PRIVATE_DATA_ENCRYPTION_CHECKED = True
    if not database_url_configured():
        _PRIVATE_DATA_ENCRYPTION_READY = True
        return True, ""
    if not encryption_configured():
        _PRIVATE_DATA_ENCRYPTION_ERROR = (
            "FACE_DATA_ENCRYPTION_KEY is required for production PostgreSQL storage. "
            "Configure it, back up the database, then run encrypt_private_data.py --confirm-encryption."
        )
        return False, _PRIVATE_DATA_ENCRYPTION_ERROR
    try:
        status = private_data_encryption_status()
        plaintext = {
            table: details["plaintext"]
            for table, details in status.items()
            if details["plaintext"]
        }
        if plaintext:
            _PRIVATE_DATA_ENCRYPTION_ERROR = (
                "Private database blobs are not fully encrypted. Keep the app in maintenance mode and run "
                "encrypt_private_data.py --confirm-encryption after taking an encrypted backup. "
                + json.dumps(plaintext)
            )
            return False, _PRIVATE_DATA_ENCRYPTION_ERROR
    except Exception:
        app.logger.exception("Could not verify private-data encryption status")
        _PRIVATE_DATA_ENCRYPTION_ERROR = "Could not verify private-data encryption. Check PostgreSQL and encryption-key configuration."
        return False, _PRIVATE_DATA_ENCRYPTION_ERROR
    _PRIVATE_DATA_ENCRYPTION_READY = True
    return True, ""


@app.before_request
def _protect_private_workspace():
    if request.endpoint in {"login", "health", "static"}:
        return None
    if APP_ENV == "production" and (not APP_ACCESS_GATE_ENABLED or not APP_SECRET_KEY):
        return jsonify(
            error="Production access is disabled until APP_ACCESS_PASSWORD (or APP_ACCESS_PASSWORD_HASH) and APP_SECRET_KEY are configured."
        ), 503
    if APP_ENV == "production":
        private_data_ready, private_data_error = _production_private_data_ready()
        if not private_data_ready:
            return jsonify(error=private_data_error), 503
    if not APP_ACCESS_GATE_ENABLED:
        return None
    if not session.get("private_workspace_authenticated"):
        if request.path.startswith("/api/") or request.is_json or request.method not in {"GET", "HEAD"}:
            return jsonify(error="Authentication required. Sign in to the private workspace."), 401
        return redirect(url_for("login", next=request.full_path.rstrip("?")))
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not _request_is_same_origin():
        return jsonify(error="Cross-origin state-changing requests are not allowed."), 403
    return None


@app.route("/login", methods=["GET", "POST"])
def login():
    if not APP_ACCESS_GATE_ENABLED:
        return redirect(url_for("dashboard"))
    if APP_ENV == "production" and not APP_SECRET_KEY:
        return "APP_SECRET_KEY must be configured before sign-in is available.", 503
    if "login_csrf" not in session:
        session["login_csrf"] = secrets.token_urlsafe(32)
    error = None
    if request.method == "POST":
        supplied_csrf = request.form.get("csrf_token") or ""
        if not hmac.compare_digest(supplied_csrf, str(session.get("login_csrf") or "")):
            error = "The sign-in form expired. Refresh and try again."
        else:
            supplied = request.form.get("password") or ""
            valid = False
            if APP_ACCESS_PASSWORD_HASH:
                try:
                    from werkzeug.security import check_password_hash
                    valid = check_password_hash(APP_ACCESS_PASSWORD_HASH, supplied)
                except (ValueError, TypeError):
                    valid = False
            elif APP_ACCESS_PASSWORD:
                valid = hmac.compare_digest(supplied, APP_ACCESS_PASSWORD)
            if valid:
                next_path = request.form.get("next") or request.args.get("next") or url_for("dashboard")
                if not next_path.startswith("/") or next_path.startswith("//"):
                    next_path = url_for("dashboard")
                session.clear()
                session["private_workspace_authenticated"] = True
                session.permanent = True
                return redirect(next_path)
            error = "The password is incorrect."
    return render_template(
        "login.html", csrf_token=session["login_csrf"], error=error,
        next_path=request.args.get("next") or url_for("dashboard"),
    )


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(error="Upload too large. Keep the combined request under 64 MB."), 413


@app.context_processor
def inject_storage_status():
    return {
        "storage_status": database_status(),
        "access_gate_enabled": APP_ACCESS_GATE_ENABLED,
        "workspace_authenticated": bool(session.get("private_workspace_authenticated")),
    }


@app.get("/")
def index():
    return redirect(url_for("dashboard"))


@app.get("/dashboard")
def dashboard():
    _migrate_legacy_output_files()
    return render_template(
        "dashboard.html", page_key="dashboard", active_page="dashboard",
        image_count=_safe_asset_count("image"), video_count=_safe_asset_count("video"),
        profile_count=_safe_profile_count(), recent_assets=_safe_list_assets(limit=8),
    )

def _safe_body_profiles():
    try:
        profile = ensure_global_body_profile()
        return [profile] if profile else []
    except Exception:
        return []
        
@app.get("/generate/image")
def generate_image_page():
    return render_template("generate_image.html", page_key="image", active_page="image", body_profiles=_safe_body_profiles())


@app.get("/generate/video")
def generate_video_page():
    return render_template("generate_video.html", page_key="video", active_page="video", body_profiles=_safe_body_profiles())


@app.get("/faces")
def faces_page():
    return render_template("faces.html", page_key="faces", active_page="faces")


@app.get("/library/images")
def library_images_page():
    return render_template("library.html", page_key="images", active_page="images", asset_type="image")


@app.get("/library/videos")
def library_videos_page():
    return render_template("library.html", page_key="videos", active_page="videos", asset_type="video")


@app.get("/training-data")
def training_data_page():
    return render_template("training_data.html", page_key="training-data", active_page="training-data")


@app.get("/api/assets")
def api_list_assets():
    asset_type = (request.args.get("type") or "").strip().lower()
    if asset_type and asset_type not in {"image", "video"}:
        return jsonify(error="Asset type must be image or video."), 400
    try:
        limit = int(request.args.get("limit", "30"))
        offset = int(request.args.get("offset", "0"))
        sort = (request.args.get("sort") or "newest").strip().lower()
        search = (request.args.get("q") or "").strip()[:160]
        if not 1 <= limit <= 500:
            return jsonify(error="Limit must be between 1 and 500."), 400
        if offset < 0:
            return jsonify(error="Offset must be zero or greater."), 400
        if sort not in {"newest", "oldest", "title"}:
            return jsonify(error="Sort must be newest, oldest or title."), 400
        _migrate_legacy_output_files()
        assets = list_assets(asset_type or None, limit, offset, search, sort)
        total = count_assets(asset_type or None, search)
        for asset in assets:
            asset["content_url"] = url_for("asset_content", asset_id=asset["id"])
        return jsonify(
            assets=assets, total=total, limit=limit, offset=offset,
            has_more=offset + len(assets) < total,
        )
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not list media from the database")
        return jsonify(error="Could not read the media library. Check DATABASE_URL and database connectivity."), 503


@app.get("/assets/<asset_id>/content")
def asset_content(asset_id):
    if not re.fullmatch(r"[a-f0-9]{32}", asset_id or ""):
        return jsonify(error="Invalid media ID."), 400
    try:
        asset = get_asset(asset_id, include_content=True)
    except Exception:
        app.logger.exception("Could not read media from the database")
        return jsonify(error="Could not read saved media. Check DATABASE_URL and database connectivity."), 503
    if not asset:
        return jsonify(error="Saved media not found."), 404
    return send_file(
        io.BytesIO(asset["media_data"]), mimetype=asset["mime_type"],
        as_attachment=_truthy(request.args.get("download")),
        download_name=Path(asset["filename"]).name, max_age=0,
    )


@app.route("/api/assets/<asset_id>", methods=["PATCH", "DELETE"])
def api_asset_detail(asset_id):
    if not re.fullmatch(r"[a-f0-9]{32}", asset_id or ""):
        return jsonify(error="Invalid media ID."), 400
    if request.method == "PATCH":
        payload = request.get_json(silent=True) or {}
        try:
            asset = update_asset(asset_id, payload)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception("Could not update media metadata")
            return jsonify(error="Could not update media metadata in the database."), 503
        if not asset:
            return jsonify(error="Saved media not found."), 404
        return jsonify(status="updated", asset=asset)
    try:
        existing = get_asset(asset_id)
    except Exception:
        app.logger.exception("Could not read media before deletion")
        return jsonify(error="Could not read the media record from the database."), 503
    if not existing:
        return jsonify(error="Saved media not found."), 404
    folder = OUTPUT_DIR if existing["asset_type"] == "image" else VIDEO_OUTPUT_DIR
    local_copy = folder / Path(existing["filename"]).name
    try:
        if local_copy.is_file():
            local_copy.unlink()
    except OSError:
        app.logger.exception("Could not remove local copy of media before deletion")
        return jsonify(error="Could not remove the local media copy. The database record was not deleted."), 500
    try:
        asset = delete_asset(asset_id)
    except Exception:
        app.logger.exception("Could not delete media from database")
        return jsonify(error="The local copy was removed, but database deletion failed. The saved media remains in the database."), 503
    if not asset:
        return jsonify(error="Saved media not found."), 404
    return jsonify(status="deleted", id=asset_id)


def _face_profile_has_active_training(profile: dict) -> bool:
    """Verify persisted training locks against the live local/remote job state.

    A stale database 'running' flag must not permanently prevent profile deletion.
    Unknown remote-worker failures remain locked conservatively because the job may
    still be writing model files.
    """
    profile_id = profile.get("id")

    if profile.get("local_training_state") == "running":
        local_job_id = profile.get("local_training_job_id")
        with LOCAL_TRAIN_JOBS_LOCK:
            local_job = LOCAL_TRAIN_JOBS.get(local_job_id, {}) if local_job_id else {}
        local_status = str(local_job.get("status") or "").lower()
        if local_status in {"queued", "running"}:
            return True

        # The local job is no longer present in this app process, or has reached
        # a terminal state. Keep any previously saved model-ready flag untouched.
        update_profile(
            profile_id,
            local_training_state="failed",
            local_training_error=(
                local_job.get("error")
                or "Training was interrupted or its worker restarted before completion."
            )[:3500],
        )
        profile["local_training_state"] = "failed"

    if profile.get("runpod_training_state") == "running":
        remote_job_id = profile.get("runpod_training_job_id")
        if not remote_job_id:
            update_profile(
                profile_id, runpod_training_state="failed",
                runpod_training_error="Remote training job ID is missing; the persisted running state was stale.",
            )
            profile["runpod_training_state"] = "failed"
        else:
            try:
                payload = cloud_worker_request(
                    "GET", f"/api/remote/jobs/{remote_job_id}", timeout=(5, 8)
                ).json()
                remote_status = str(payload.get("status") or "running").lower()
            except RuntimeError as exc:
                # A 404 means the worker has no such in-memory job (commonly after
                # a worker restart). Network/auth/5xx errors are ambiguous, so keep
                # the deletion lock rather than risk deleting files mid-training.
                if "HTTP 404" not in str(exc):
                    return True
                remote_status = "interrupted"
                payload = {"error": "Remote worker no longer has this job; training was interrupted."}

            if remote_status in {"queued", "running", "in_progress"}:
                return True
            if remote_status in {"completed", "failed", "cancelled", "canceled", "interrupted"}:
                completed = remote_status == "completed"
                update_profile(
                    profile_id,
                    runpod_training_state="completed" if completed else "failed",
                    runpod_training_error=None if completed else (
                        payload.get("error") or f"Remote training ended with status: {remote_status}."
                    )[:3500],
                    runpod_model_ready=True if completed else profile.get("runpod_model_ready", False),
                )
                profile["runpod_training_state"] = "completed" if completed else "failed"
            else:
                # Unknown worker states are treated as active until verified.
                return True

    return False


@app.delete("/api/face-profiles/<profile_id>")
def api_delete_face_profile(profile_id):
    try:
        profile_id = validate_profile_id(profile_id)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if is_global_body_profile(profile_id):
        return jsonify(error="The shared body model is global and cannot be deleted as a face profile."), 409
    profile = get_profile(profile_id)
    if not profile:
        return jsonify(error="Face profile not found."), 404
    if _face_profile_has_active_training(profile):
        return jsonify(error="This face profile is actively training. Wait for the job to finish before deleting it."), 409
    try:
        deleted = delete_profile(profile_id)
    except Exception:
        app.logger.exception("Could not delete face profile")
        return jsonify(error="Could not delete the face profile. Check the database connection."), 503
    if not deleted:
        return jsonify(error="Face profile not found."), 404
    return jsonify(status="deleted", id=profile_id)


@app.post("/api/face-profiles/<profile_id>/dataset-groups")
def api_create_face_dataset_group(profile_id):
    group_id = None
    try:
        profile_id = validate_profile_id(profile_id)
        profile = get_profile(profile_id)
        if not profile:
            return jsonify(error="Face profile not found."), 404
        title = _clean_prompt(request.form.get("title"), "Dataset group title", 120)
        dataset_type = (request.form.get("dataset_type") or "face_angles").strip().lower()
        if dataset_type not in {"face_angles", "expressions", "body_angles"}:
            return jsonify(error="Choose face_angles or expressions for a face-specific dataset."), 400
        uploads = request.files.getlist("source_image")
        if not uploads or not uploads[0] or not uploads[0].filename:
            return jsonify(error="Choose one source image from your computer."), 400
        images = _parse_uploads(uploads[:1])
        if not images:
            return jsonify(error="The source image could not be read."), 400
        # In local development mode profiles are still in the legacy JSON registry.
        # Mirror profile metadata into SQLite so grouped photos can be browsed too.
        ensure_schema()
        if not get_face_profile_record(profile_id):
            insert_face_profile_record(profile)
        group = create_face_dataset_group(
            profile_id, title, expected_count=5, dataset_type=dataset_type
        )
        group_id = group["id"]
        image = images[0]
        if image.width < 128 or image.height < 128:
            raise ValueError("The source image must be at least 128 × 128 pixels.")
        save_profile_image(profile_id, image, group_id=group_id, angle_label="Original source", photo_kind="source")
        return jsonify(status="created", group=get_face_dataset_group(group_id)), 201
    except ValueError as exc:
        if group_id:
            update_face_dataset_group(group_id, status="failed", error=str(exc))
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not create grouped face-training dataset")
        if group_id:
            try:
                update_face_dataset_group(group_id, status="failed", error="Could not save the source image.")
            except Exception:
                pass
        return jsonify(error="Could not create the training-data group. Check database connectivity and profile storage."), 503


@app.post("/api/global-body/dataset-groups")
def api_create_global_body_dataset_group():
    """Create a prompt-only dataset group for the reusable global body-type LoRA."""
    payload = request.get_json(silent=True) or {}
    try:
        profile = ensure_global_body_profile()
        ensure_schema()
        if not get_face_profile_record(GLOBAL_BODY_PROFILE_ID):
            insert_face_profile_record(profile)
        title = _clean_prompt(payload.get("title"), "Dataset group title", 120)
        prompt = _clean_prompt(payload.get("prompt"), "Body-type prompt", 1200)
        if not prompt:
            return jsonify(error="Describe the adult body type or figure you want to train."), 400
        group = create_face_dataset_group(
            GLOBAL_BODY_PROFILE_ID, title, expected_count=5,
            dataset_type="body_type", prompt=prompt,
        )
        return jsonify(status="created", group=group, profile_name=GLOBAL_BODY_PROFILE_NAME), 201
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not create shared body-type dataset group")
        return jsonify(error="Could not create the shared body dataset. Check database connectivity."), 503


@app.get("/api/global-body/status")
def api_global_body_status():
    """Return global body-model readiness without exposing it as a user face identity."""
    try:
        profile = ensure_global_body_profile()
        ensure_schema()
        if not get_face_profile_record(GLOBAL_BODY_PROFILE_ID):
            insert_face_profile_record(profile)
        profile = get_profile(GLOBAL_BODY_PROFILE_ID) or profile
        groups = list_face_dataset_groups(profile_id=GLOBAL_BODY_PROFILE_ID)
        return jsonify(
            profile_id=GLOBAL_BODY_PROFILE_ID, token=GLOBAL_BODY_PROFILE_TOKEN,
            name=GLOBAL_BODY_PROFILE_NAME, image_count=profile.get("image_count", 0),
            local_model_ready=bool(profile.get("local_model_ready")),
            runpod_model_ready=bool(profile.get("runpod_model_ready")),
            local_training_state=profile.get("local_training_state", "not_trained"),
            runpod_training_state=profile.get("runpod_training_state", "not_trained"),
            groups_count=len(groups),
        )
    except Exception:
        app.logger.exception("Could not read shared body model status")
        return jsonify(error="Could not read the shared body model status."), 503


@app.get("/api/face-dataset-groups")
def api_list_face_dataset_groups():
    try:
        profile_id = request.args.get("profile_id", "").strip() or None
        if profile_id:
            profile_id = validate_profile_id(profile_id)
            if not get_profile(profile_id):
                return jsonify(error="Face profile not found."), 404
        groups = list_face_dataset_groups(profile_id=profile_id)
        for group in groups:
            for photo in group["photos"]:
                photo["content_url"] = url_for("face_photo_content", photo_id=photo["id"])
        return jsonify(groups=groups, count=len(groups))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not list face-training dataset groups")
        return jsonify(error="Could not read dataset groups. Check the database connection."), 503



class FaceDatasetJobCancelled(RuntimeError):
    """Raised to unwind denoising as soon as a dataset job is cancelled."""


def _face_dataset_job_cancelled(job_id: str) -> bool:
    with FACE_DATASET_JOB_LOCK:
        event = FACE_DATASET_JOB_EVENTS.get(job_id)
        if event is not None:
            return event.is_set()
    try:
        job = get_face_dataset_job(job_id)
        return bool(job and job.get("cancel_requested"))
    except Exception:
        app.logger.exception("Could not check dataset-job cancellation state")
        return False


def _reconcile_orphaned_face_dataset_jobs() -> None:
    """Mark in-flight rows interrupted after a server restart instead of showing phantom activity."""
    try:
        jobs = list_face_dataset_jobs(active_only=True, limit=100)
    except Exception:
        return
    for job in jobs:
        with FACE_DATASET_JOB_LOCK:
            running_here = job["id"] in FACE_DATASET_JOB_EVENTS
        if running_here:
            continue
        # Avoid racing the tiny gap between the DB insert and thread registration.
        try:
            updated_at = datetime.fromisoformat(job["updated_at"]) if job.get("updated_at") else None
            if updated_at and updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            if updated_at and (datetime.now(timezone.utc) - updated_at).total_seconds() < 120:
                continue
        except (TypeError, ValueError):
            continue
        final_state = "interrupted"
        final_error = "The app process stopped while this job was active. Completed photos were preserved; start a new dataset job to continue."
        try:
            update_face_dataset_job(job["id"], status=final_state, current_task_id=None, error=final_error)
            group = get_face_dataset_group(job["group_id"])
            if group:
                update_face_dataset_group(
                    group["id"],
                    status="partial" if job["generated_count"] else "failed",
                    generated_count=job["generated_count"],
                    error=final_error,
                )
        except Exception:
            app.logger.exception("Could not reconcile an interrupted face dataset job")


def _create_face_dataset_job_payload(job: dict) -> dict:
    result = dict(job)
    group = get_face_dataset_group(result.get("group_id")) if result.get("group_id") else None
    result["title"] = (group or {}).get("title", "Face dataset")
    task_id = result.get("current_task_id")
    result["generation_progress"] = _get_generation_progress(task_id) if task_id else None
    result["progress_percent"] = round(
        100 * min(int(result.get("generated_count") or 0), int(result.get("expected_count") or 1))
        / max(1, int(result.get("expected_count") or 1))
    )
    return result


@app.post("/api/face-profiles/<profile_id>/dataset-jobs")
def api_start_face_dataset_job(profile_id):
    """Create a durable dataset group and start its target sequence on a server worker thread."""
    global FACE_DATASET_STARTING
    with FACE_DATASET_JOB_LOCK:
        if FACE_DATASET_STARTING or FACE_DATASET_JOB_EVENTS:
            return jsonify(error="A face-angle or expression batch is already running. Cancel or finish it first."), 409
        FACE_DATASET_STARTING = True
    group_id = None
    job_id = None
    try:
        profile_id = validate_profile_id(profile_id)
        profile = get_profile(profile_id)
        if not profile:
            return jsonify(error="Face profile not found."), 404
        dataset_type = (request.form.get("dataset_type") or "face_angles").strip().lower()
        all_targets = targets_for_dataset_type(dataset_type)
        selected_targets_raw = (request.form.get("selected_targets") or "").strip()
        if selected_targets_raw:
            try:
                selected_labels = json.loads(selected_targets_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("Selected targets must be a valid JSON list.") from exc
            if not isinstance(selected_labels, list) or not selected_labels:
                raise ValueError("Select at least one face angle or expression.")
            if any(not isinstance(label, str) for label in selected_labels):
                raise ValueError("Each selected target must be a target label.")
            available = {target["label"]: target for target in all_targets}
            unknown = [label for label in selected_labels if label not in available]
            if unknown:
                raise ValueError("Unsupported target selection: " + ", ".join(unknown[:3]))
            # Preserve the manifest's canonical order regardless of checkbox order.
            selected_set = set(selected_labels)
            targets = [dict(target) for target in all_targets if target["label"] in selected_set]
        else:
            targets = all_targets
        title = _clean_prompt(request.form.get("title"), "Dataset group title", 120)
        backend = _resolve_compute_backend(request.form)
        source_asset_id = (request.form.get("source_asset_id") or "").strip()
        uploads = request.files.getlist("source_image")
        if source_asset_id:
            if not re.fullmatch(r"[a-f0-9]{32}", source_asset_id):
                return jsonify(error="Invalid saved source image ID."), 400
            if uploads and uploads[0] and uploads[0].filename:
                return jsonify(error="Choose either a local photo or a saved generated image, not both."), 400
            source_asset = get_asset(source_asset_id, include_content=True)
            if not source_asset:
                return jsonify(error="The selected generated image was not found in your saved library."), 404
            if source_asset.get("asset_type") != "image":
                return jsonify(error="Only saved images can be used as a face-angle source."), 400
            try:
                with Image.open(io.BytesIO(source_asset["media_data"])) as source_file:
                    image = ImageOps.exif_transpose(source_file).convert("RGB")
                    image.load()
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                raise ValueError("The selected saved image is not a valid image.") from exc
            image = image.copy()
        else:
            if not uploads or not uploads[0] or not uploads[0].filename:
                return jsonify(error="Choose a local source photo or select a saved generated image."), 400
            images = _parse_uploads(uploads[:1], max_files=1)
            if not images:
                return jsonify(error="The source photo could not be decoded."), 400
            image = images[0]
        if image.width < 128 or image.height < 128:
            return jsonify(error="The source image must be at least 128 × 128 pixels."), 400
        if backend == "cloud_gpu" and not cloud_worker_configured():
            return jsonify(error="Cloud GPU worker is not configured. Set GPU_WORKER_URL and REMOTE_API_TOKEN first."), 400

        ensure_schema()
        if not get_face_profile_record(profile_id):
            insert_face_profile_record(profile)
        group = create_face_dataset_group(
            profile_id, title, expected_count=len(targets),
            dataset_type=dataset_type,
            prompt=("Explicit target yaw/pitch and identity-preservation conditioning" if dataset_type == "face_angles"
                    else "Vary expression only while retaining the source head pose."),
        )
        group_id = group["id"]
        source_path = save_profile_image(
            profile_id, image, group_id=group_id, angle_label="Original source",
            photo_kind="source", validation_status="not_applicable",
            validation_message="Original user-provided reference; never overwritten by this generation job.",
        )
        source_records = list_face_dataset_group_photo_records(group_id)
        source_record = next((item for item in source_records if item["filename"] == source_path.name), None)
        if not source_record:
            raise RuntimeError("The source photo was written but its database record could not be found.")
        job_id = uuid.uuid4().hex
        job = create_face_dataset_job(
            job_id=job_id, group_id=group_id, profile_id=profile_id,
            dataset_type=dataset_type, backend=backend, expected_count=len(targets),
            source_photo_id=source_record["id"], target_manifest=targets, group_count_base=0,
        )
        # Resolve the durable response payload before starting the worker. This avoids
        # returning a 503 after generation has already begun just because a follow-up
        # database read failed.
        group_payload = get_face_dataset_group(group_id)
        if not group_payload:
            raise RuntimeError("The dataset group was created but could not be read back.")
        job_payload = _create_face_dataset_job_payload(job)
        cancel_event = threading.Event()
        with FACE_DATASET_JOB_LOCK:
            # Register the job before returning so polling and cancellation work immediately.
            FACE_DATASET_JOB_EVENTS[job_id] = cancel_event
            try:
                future = FACE_DATASET_JOB_POOL.submit(_run_face_dataset_generation_job, job_id)
            except Exception:
                FACE_DATASET_JOB_EVENTS.pop(job_id, None)
                FACE_DATASET_JOB_FUTURES.pop(job_id, None)
                raise
            FACE_DATASET_JOB_FUTURES[job_id] = future
        return jsonify(status="queued", job=job_payload, group=group_payload), 202
    except ValueError as exc:
        if job_id:
            try:
                update_face_dataset_job(job_id, status="failed", error=str(exc))
            except Exception:
                app.logger.exception("Could not mark invalid face dataset job %s as failed", job_id)
            with FACE_DATASET_JOB_LOCK:
                FACE_DATASET_JOB_EVENTS.pop(job_id, None)
                FACE_DATASET_JOB_FUTURES.pop(job_id, None)
        if group_id:
            try:
                update_face_dataset_group(group_id, status="failed", error=str(exc))
            except Exception:
                app.logger.exception("Could not mark invalid face dataset group %s as failed", group_id)
        return jsonify(error=str(exc)), 400
    except Exception as exc:
        app.logger.exception("Could not start a face dataset generation job")
        # A job row can exist before executor submission succeeds. Do not leave it
        # permanently queued if startup fails before the worker takes ownership.
        detail = format_exception_detail(exc, limit=500)
        failure_message = "Could not start the background generation job. " + detail
        if job_id:
            try:
                update_face_dataset_job(job_id, status="failed", error=failure_message)
            except Exception:
                app.logger.exception("Could not mark failed face dataset job %s", job_id)
            with FACE_DATASET_JOB_LOCK:
                FACE_DATASET_JOB_EVENTS.pop(job_id, None)
                FACE_DATASET_JOB_FUTURES.pop(job_id, None)
        if group_id:
            try:
                update_face_dataset_group(group_id, status="failed", error=failure_message)
            except Exception:
                app.logger.exception("Could not mark failed face dataset group %s", group_id)
        return jsonify(error=failure_message), 503
    finally:
        with FACE_DATASET_JOB_LOCK:
            FACE_DATASET_STARTING = False


def _render_face_dataset_target(job: dict, target: dict, source_image, source_image_bytes: bytes, task_id: str, target_index: int):
    """Render one target using the configured local or cloud GPU backend."""
    backend = job["backend"]
    profile = get_profile(job["profile_id"])
    lora_backend = "runpod" if backend in {"runpod", "cloud_gpu"} else "local"
    use_face_lora = bool(profile and profile_ready_for_backend(job["profile_id"], lora_backend))
    profile_id_for_generation = job["profile_id"] if use_face_lora else None
    dataset_type = job["dataset_type"]
    identity_instruction = (
        "Preserve the exact recognizable identity from the input photo: same adult person, facial proportions, eye spacing, nose, lips, jawline, skin tone, apparent age, and hairstyle. Keep natural photorealistic skin texture and lighting. Do not change gender presentation, ethnicity, makeup style, hair, or background unnecessarily. "
    )
    if dataset_type == "face_angles":
        yaw = float(target["yaw"])
        pitch = float(target["pitch"])
        pose_instruction = (
            f"MANDATORY VISIBLE HEAD ROTATION: yaw {yaw:+.0f} degrees and pitch {pitch:+.0f} degrees. "
            + target["prompt"] + ". "
            + "This must be a genuinely different head pose, not a frontal face with eyes looking sideways. Rotate the skull, nose, mouth, chin, and both ears together. "
            + "For a left turn, the nose points toward the subject's own left; for a right turn, it points toward the subject's own right. "
            + "At 30 degrees show clear facial asymmetry; at 55 degrees the far eye is only partly visible; at 90 degrees show a true side silhouette with only one eye visible. "
            + "Keep the same recognizable person, but do not preserve the source's frontal head direction when it conflicts with this target. "
        )
        strength = float(target["strength"])
    else:
        yaw = pitch = None
        pose_instruction = (
            "Keep the source head direction, camera angle, head tilt, hair, face shape, and lighting unchanged. "
            "Change the facial expression only: " + target["prompt"] + ". "
        )
        strength = float(target["strength"])
    prompt = identity_instruction + pose_instruction + "Photorealistic close head-and-shoulders DSLR portrait, realistic anatomy, no illustration."
    if use_face_lora and profile:
        prompt = ensure_face_identity_trigger(prompt, profile["token"])
    negative_prompt = (
        "different person, identity drift, changed face shape, different eyes, different nose, different lips, changed hairstyle, "
        "frontal face when a side profile is requested, wrong head direction, looking only with the eyes, duplicate face, "
        "child, elderly face, cartoon, anime, illustration, CGI, 3D render, plastic skin, distorted features, asymmetrical eyes, "
        "blur, watermark, logo, text, frame"
    )
    if len(prompt) > 1200:
        prompt = prompt[:1190]
    width, height = resolve_image_dimensions("square")
    init_image = ImageOps.fit(source_image.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
    seed = (int(task_id[:8], 16) + (target_index + 1) * 7919) % (2**31 - 1)

    pose_control_image = None
    if dataset_type == "face_angles":
        pose_control_image = build_pose_control_image(
            yaw, pitch, width, height, source_image=source_image
        )

    if backend in {"runpod", "cloud_gpu"}:
        while not generation_lock.acquire(timeout=0.5):
            if _face_dataset_job_cancelled(job["id"]):
                raise FaceDatasetJobCancelled("Cancellation requested while waiting for the cloud GPU.")
        try:
            if _face_dataset_job_cancelled(job["id"]):
                raise FaceDatasetJobCancelled("Cancellation requested.")
            upload = io.BytesIO()
            init_image.save(upload, format="PNG")
            upload.seek(0)
            data = {
                "prompt": prompt, "negative_prompt": negative_prompt, "steps": "22",
                "strength": str(strength), "seed": str(seed), "task_id": task_id,
                "aspect_ratio": "square", "image_preset": "photorealistic",
                "use_global_body_model": "false",
            }
            if profile_id_for_generation:
                data["face_profile_id"] = profile_id_for_generation
            remote_files = {"image": ("source-face.png", upload, "image/png")}
            if pose_control_image is not None:
                pose_buffer = io.BytesIO()
                pose_control_image.save(pose_buffer, format="PNG")
                pose_buffer.seek(0)
                remote_files["pose_control_image"] = ("target-face-pose.png", pose_buffer, "image/png")
            response = cloud_worker_generate_image_async(
                data=data, files=remote_files, task_id=task_id,
                cancelled=lambda: _face_dataset_job_cancelled(job["id"]),
            )
            if _face_dataset_job_cancelled(job["id"]):
                raise FaceDatasetJobCancelled("Cancellation requested.")
            try:
                with Image.open(io.BytesIO(response.content)) as remote_image:
                    result = ImageOps.exif_transpose(remote_image).convert("RGB")
                    result.load()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise RuntimeError("Cloud GPU returned an invalid image for " + target["label"] + ".") from exc
            return result, "runpod", prompt, negative_prompt, yaw, pitch
        finally:
            generation_lock.release()

    if backend == "local_gpu" and not torch.cuda.is_available():
        raise RuntimeError("System GPU was selected, but CUDA is not available in this Python environment.")
    while not generation_lock.acquire(timeout=0.5):
        if _face_dataset_job_cancelled(job["id"]):
            raise FaceDatasetJobCancelled("Cancellation requested while waiting for the image pipeline.")
    try:
        if _face_dataset_job_cancelled(job["id"]):
            raise FaceDatasetJobCancelled("Cancellation requested.")
        pipeline_mode_for_target = "pose_img2img" if pose_control_image is not None else "img2img"
        pipeline = def _load_cpu_or_gpu_pipeline(pipeline_mode_for_target, profile_id_for_generation, backend)
        generator_device = "cuda" if backend == "local_gpu" else "cpu"
        effective_prompt, effective_negative = build_generation_prompts(prompt, negative_prompt, "photorealistic", has_reference_image=True)
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="running", progress=4,
            total_steps=22, stage="denoising", message="Generating " + target["label"] + " with explicit pose targets…",
        )
        def on_step_end(active_pipeline, step_index, _timestep, callback_kwargs):
            if _face_dataset_job_cancelled(job["id"]):
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="cancelling",
                    progress=round(100 * step_index / 22), current_step=step_index + 1,
                    total_steps=22, stage="cancelling", message="Stopping at the next denoising step…",
                )
                raise FaceDatasetJobCancelled("Cancellation requested.")
            steps_total = len(getattr(active_pipeline.scheduler, "timesteps", [])) or 22
            current = min(step_index + 1, steps_total)
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="running",
                progress=min(94, 4 + round(90 * current / max(steps_total, 1))),
                current_step=current, total_steps=steps_total, stage="denoising",
                message=f"Generating {target['label']} · step {current} of {steps_total}",
            )
            return callback_kwargs
        pipeline_kwargs = {
            "prompt": effective_prompt,
            "negative_prompt": effective_negative or None,
            "image": init_image,
            "strength": strength,
            "width": width, "height": height,
            "num_inference_steps": 22, "guidance_scale": 7.5,
            "generator": torch.Generator(device=generator_device).manual_seed(seed),
            "callback_on_step_end": on_step_end,
        }
        if pose_control_image is not None:
            pipeline_kwargs["control_image"] = pose_control_image
            # Stronger geometric guidance is essential for profile views. The
            # previous default let img2img and the frontal identity reference
            # dominate the requested 90-degree rotation.
            default_pose_scale = 1.35 if yaw is not None and abs(yaw) >= 55 else 1.15
            pipeline_kwargs["controlnet_conditioning_scale"] = float(
                os.environ.get("FACE_POSE_CONTROLNET_SCALE", str(default_pose_scale))
            )
            if getattr(pipeline, "_private_face_ip_adapter_loaded", False):
                pipeline_kwargs["ip_adapter_image"] = init_image
                # A frontal identity adapter can pull a profile back toward the
                # source pose. Reduce its pose influence as the requested turn
                # increases; the source image and adapter still provide identity.
                default_identity_scale = (
                    0.28 if yaw is not None and abs(yaw) >= 80
                    else 0.42 if yaw is not None and abs(yaw) >= 50
                    else 0.58 if yaw is not None and abs(yaw) >= 25
                    else 0.75
                )
                identity_scale = float(os.environ.get(
                    "FACE_IDENTITY_IP_ADAPTER_SCALE",
                    str(default_identity_scale),
                ))
                pipeline.set_ip_adapter_scale(max(0.0, min(1.0, identity_scale)))
        result = pipeline(**pipeline_kwargs).images[0].convert("RGB")
        if _face_dataset_job_cancelled(job["id"]):
            raise FaceDatasetJobCancelled("Cancellation requested.")
        return result, backend, prompt, negative_prompt, yaw, pitch
    finally:
        generation_lock.release()


def _run_face_dataset_generation_job(job_id: str) -> None:
    """Generate each requested target sequentially, persisting it before moving to the next."""
    try:
        job = get_face_dataset_job(job_id)
        if not job:
            return
        update_face_dataset_job(job_id, status="running", error="")
        source = get_face_photo_bytes(job["source_photo_id"])
        if not source:
            raise RuntimeError("The original source photo is missing from the database.")
        _source_metadata, source_bytes = source
        try:
            with Image.open(io.BytesIO(source_bytes)) as image_file:
                source_image = ImageOps.exif_transpose(image_file).convert("RGB")
                source_image.load()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise RuntimeError("The original source photo is no longer a valid image.") from exc
        source_pose, source_pose_error = estimate_head_pose(source_image)
        targets = job.get("target_manifest") or targets_for_dataset_type(job["dataset_type"])
        # A new job starts with a clean failure list; failed targets from an earlier job
        # are kept in that job's history and only selected targets are re-enqueued.
        failed_targets = []
        existing_photos = list_face_dataset_group_photo_records(job["group_id"])
        review_targets = [
            {
                "label": photo.get("angle_label") or "Training photo",
                "photo_id": photo["id"],
                "reason": photo.get("validation_message") or "This photo needs manual review.",
            }
            for photo in existing_photos
            if photo.get("validation_status") == "needs_review"
        ]
        generated_count = int(job.get("generated_count") or 0)
        group_count_base = int(job.get("group_count_base") or 0)

        for index, target in enumerate(targets):
            if _face_dataset_job_cancelled(job_id):
                break
            current_task_id = uuid.uuid4().hex
            update_face_dataset_job(
                job_id, status="running", current_index=index + 1,
                current_label=target["label"], current_task_id=current_task_id,
                error="",
            )
            if job["backend"] == "cpu":
                startup_message = (
                    "CPU mode selected. Loading the diffusion/pose pipeline can take several minutes and each target may be slow; "
                    "the job continues in the background. Progress updates resume during denoising, then the image is pose-checked and saved."
                )
            elif job["backend"] == "local_gpu":
                startup_message = (
                    "System CUDA GPU selected. Loading the diffusion/pose pipeline; the first target may take several minutes. "
                    "Denoising progress will update step by step, then the image is pose-checked and saved."
                )
            else:
                startup_message = (
                    "Cloud GPU selected. Connecting to the configured worker and preparing the pipeline; progress will update while "
                    "the image is generated, transferred back, pose-checked, and saved."
                )
            _set_generation_progress(
                current_task_id, asset_type="image", backend=job["backend"], status="running",
                progress=1, total_steps=22, stage="model_loading",
                message=("Preparing " + target["label"] + " (" + str(index + 1) + "/" + str(len(targets)) + "). " + startup_message),
            )
            try:
                result, backend, prompt, negative_prompt, target_yaw, target_pitch = _render_face_dataset_target(
                    job, target, source_image, source_bytes, current_task_id, index
                )
                if _face_dataset_job_cancelled(job_id):
                    _set_generation_progress(
                        current_task_id, asset_type="image", backend=backend, status="cancelled",
                        progress=0, total_steps=22, stage="cancelled", message="Generation was cancelled before saving this image.",
                    )
                    break

                actual_pose, actual_pose_error = estimate_head_pose(result)
                if job["dataset_type"] == "face_angles":
                    validation_status, validation_message = validate_pose_target(
                        actual_pose, target_yaw, target_pitch
                    )
                elif source_pose is not None:
                    validation_status, validation_message = validate_pose_target(
                        actual_pose, source_pose.yaw, source_pose.pitch,
                        yaw_tolerance=20.0, pitch_tolerance=15.0,
                    )
                    if validation_status == "passed":
                        validation_message = "Expression image retained approximately the source head pose. " + validation_message
                else:
                    validation_status = "needs_review"
                    validation_message = source_pose_error or actual_pose_error or "Could not verify that the expression output preserved the source head pose."

                quality_report = assess_image_quality(result)
                if quality_report.status != "technical_checks_passed":
                    validation_status = "needs_review"
                    quality_reasons = "; ".join(quality_report.reasons)
                    validation_message = (validation_message + " " + quality_reasons).strip()
                else:
                    validation_message = (validation_message + " Technical image checks passed; identity and anatomy still require visual review.").strip()

                filename = _save_generated_png(result)
                profile = get_profile(job["profile_id"])
                asset = _persist_generated_asset(
                    "image", filename,
                    title=(get_face_dataset_group(job["group_id"]) or {}).get("title", "Face dataset") + " - " + target["label"],
                    prompt=prompt, negative_prompt=negative_prompt, profile=profile,
                    backend=backend, generation_mode="img2img",
                )
                photo_kind = "angle" if job["dataset_type"] == "face_angles" else "expression"
                target_label = target["label"] + (" · Needs review" if validation_status == "needs_review" else "")
                if job["dataset_type"] == "face_angles":
                    caption = f"head pose: yaw {target_yaw:+.0f} degrees, pitch {target_pitch:+.0f} degrees; {target['prompt']}"
                else:
                    if source_pose:
                        caption = f"facial expression: {target['label']}; preserve source head pose yaw {source_pose.yaw:+.0f} degrees, pitch {source_pose.pitch:+.0f} degrees; {target['prompt']}"
                    else:
                        caption = f"facial expression: {target['label']}; preserve the source head pose; {target['prompt']}"
                photo_path = save_profile_image(
                    job["profile_id"], result, group_id=job["group_id"],
                    angle_label=target_label, photo_kind=photo_kind,
                    validation_status=validation_status, validation_message=validation_message,
                    target_yaw=target_yaw if target_yaw is not None else (source_pose.yaw if source_pose else None),
                    target_pitch=target_pitch if target_pitch is not None else (source_pose.pitch if source_pose else None),
                    actual_yaw=actual_pose.yaw if actual_pose else None,
                    actual_pitch=actual_pose.pitch if actual_pose else None,
                    training_caption=caption,
                )
                records = list_face_dataset_group_photo_records(job["group_id"])
                photo_record = next((item for item in records if item["filename"] == photo_path.name), None)
                if not photo_record:
                    raise RuntimeError("Image was generated, but its training photo record could not be located.")
                generated_count += 1
                if validation_status == "needs_review":
                    review_targets.append({
                        "label": target["label"], "photo_id": photo_record["id"],
                        "asset_id": asset["id"], "reason": validation_message,
                    })
                update_face_dataset_job(
                    job_id, generated_count=generated_count, current_task_id=None,
                    failed_targets=failed_targets, review_targets=review_targets, error="",
                )
                update_face_dataset_group(
                    job["group_id"], status="generating",
                    generated_count=group_count_base + generated_count, error="",
                )
                _set_generation_progress(
                    current_task_id, asset_type="image", backend=backend, status="completed",
                    progress=100, current_step=22, total_steps=22, stage="saved",
                    message=("Saved " + target["label"] + " to the library and dataset. "
                             + ("Needs review: " if validation_status == "needs_review" else "")
                             + validation_message),
                )
            except FaceDatasetJobCancelled:
                _set_generation_progress(
                    current_task_id, asset_type="image", backend=job["backend"], status="cancelled",
                    progress=0, total_steps=22, stage="cancelled", message="Generation was cancelled.",
                )
                break
            except Exception as exc:
                if _face_dataset_job_cancelled(job_id):
                    _set_generation_progress(
                        current_task_id, asset_type="image", backend=job["backend"], status="cancelled",
                        progress=0, total_steps=22, stage="cancelled", message="Generation was cancelled.",
                    )
                    break
                message = str(exc)[:900] or "Unknown generation error."
                app.logger.exception("Target %s failed for face dataset job %s", target["label"], job_id)
                failed_targets.append({"label": target["label"], "error": message})
                update_face_dataset_job(
                    job_id, current_task_id=None, generated_count=generated_count,
                    failed_targets=failed_targets, error=target["label"] + ": " + message,
                )
                _set_generation_progress(
                    current_task_id, asset_type="image", backend=job["backend"], status="failed",
                    progress=0, total_steps=22, stage="failed",
                    message=target["label"] + " failed. Moving to the next target.",
                )
            # Small state refresh between targets prevents stale cancel decisions.
            job = get_face_dataset_job(job_id) or job
            if _face_dataset_job_cancelled(job_id):
                break

        job = get_face_dataset_job(job_id) or job
        cancelled = _face_dataset_job_cancelled(job_id)
        if cancelled:
            final_status = "cancelled"
            group_status = "cancelled"
            final_message = "Cancelled by the user. All previously completed photos remain saved."
        elif failed_targets:
            final_status = "partial" if (group_count_base + generated_count) else "failed"
            group_status = final_status
            final_message = "Some targets failed. Successful photos remain saved; failed targets are listed for retry."
        else:
            group_total = group_count_base + generated_count
            group_record = get_face_dataset_group(job["group_id"]) or {}
            if group_total >= int(group_record.get("expected_count") or job["expected_count"]):
                final_status = "completed"
                group_status = "completed"
            else:
                final_status = "partial"
                group_status = "partial"
            final_message = (
                "All scheduled targets were generated and saved."
                if not review_targets else
                f"Scheduled targets were saved; {len(review_targets)} target(s) need visual review because the pose could not be verified or did not match."
            )
        update_face_dataset_job(
            job_id, status=final_status, generated_count=generated_count,
            current_task_id=None, failed_targets=failed_targets,
            review_targets=review_targets, error=final_message if final_status != "completed" or review_targets else "",
        )
        update_face_dataset_group(
            job["group_id"], status=group_status,
            generated_count=group_count_base + generated_count,
            error=final_message if final_status != "completed" or review_targets else "",
        )
    except Exception as exc:
        app.logger.exception("Background face dataset job %s crashed", job_id)
        try:
            job = get_face_dataset_job(job_id)
            if job:
                failed_status = "partial" if job["generated_count"] else "failed"
                update_face_dataset_job(job_id, status=failed_status, current_task_id=None, error=str(exc)[:1500])
                update_face_dataset_group(
                    job["group_id"], status=failed_status,
                    generated_count=job["generated_count"], error=str(exc)[:1200],
                )
        except Exception:
            app.logger.exception("Could not persist a failed dataset job state")
    finally:
        with FACE_DATASET_JOB_LOCK:
            FACE_DATASET_JOB_EVENTS.pop(job_id, None)
            FACE_DATASET_JOB_FUTURES.pop(job_id, None)


@app.get("/api/training-generation-jobs/active")
def api_active_face_dataset_jobs():
    _reconcile_orphaned_face_dataset_jobs()
    try:
        jobs = list_face_dataset_jobs(active_only=True, limit=20)
        return jsonify(jobs=[_create_face_dataset_job_payload(job) for job in jobs])
    except Exception:
        app.logger.exception("Could not list active face dataset jobs")
        return jsonify(error="Could not read active background jobs."), 503


@app.get("/api/training-generation-jobs/<job_id>")
def api_face_dataset_job_status(job_id):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id or ""):
        return jsonify(error="Invalid dataset job ID."), 400
    _reconcile_orphaned_face_dataset_jobs()
    try:
        job = get_face_dataset_job(job_id)
        if not job:
            return jsonify(error="Dataset generation job not found."), 404
        return jsonify(job=_create_face_dataset_job_payload(job))
    except Exception:
        app.logger.exception("Could not read face dataset job status")
        return jsonify(error="Could not read this background job."), 503


@app.post("/api/training-generation-jobs/<job_id>/cancel")
def api_cancel_face_dataset_job(job_id):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id or ""):
        return jsonify(error="Invalid dataset job ID."), 400
    try:
        job = get_face_dataset_job(job_id)
        if not job:
            return jsonify(error="Dataset generation job not found."), 404
        if job["status"] not in {"queued", "running", "cancelling"}:
            return jsonify(job=_create_face_dataset_job_payload(job), message="This job has already finished."), 200
        update_face_dataset_job(job_id, cancel_requested=True, status="cancelling")
        with FACE_DATASET_JOB_LOCK:
            event = FACE_DATASET_JOB_EVENTS.get(job_id)
            if event is not None:
                event.set()
        current_task_id = job.get("current_task_id")
        if current_task_id and job.get("backend") in {"runpod", "cloud_gpu"}:
            try:
                cloud_worker_request("POST", f"/api/remote/generation-cancel/{current_task_id}", timeout=(5, 8))
            except Exception as exc:
                app.logger.warning("Cloud GPU cancel request could not be confirmed for dataset job %s: %s", job_id, str(exc)[:300])
        return jsonify(status="cancelling", job_id=job_id, message="Cancellation requested. Any completed images are preserved.")
    except Exception:
        app.logger.exception("Could not request cancellation for face dataset job")
        return jsonify(error="Could not request cancellation. Check the database connection."), 503


@app.post("/api/training-generation-jobs/<job_id>/retry-failed")
def api_retry_failed_face_dataset_targets(job_id):
    """Queue only failed targets; already saved targets are never regenerated."""
    global FACE_DATASET_STARTING
    if not re.fullmatch(r"[a-f0-9]{32}", job_id or ""):
        return jsonify(error="Invalid dataset job ID."), 400
    with FACE_DATASET_JOB_LOCK:
        if FACE_DATASET_STARTING or FACE_DATASET_JOB_EVENTS:
            return jsonify(error="Another face dataset batch is active. Cancel or finish it first."), 409
        FACE_DATASET_STARTING = True
    try:
        existing = get_face_dataset_job(job_id)
        if not existing:
            return jsonify(error="Dataset generation job not found."), 404
        if existing["status"] in {"queued", "running", "cancelling"}:
            return jsonify(error="This batch is still active."), 409
        failed = existing.get("failed_targets") or []
        if not failed:
            return jsonify(error="This batch has no failed targets to retry."), 400
        group = get_face_dataset_group(existing["group_id"])
        if not group:
            return jsonify(error="The original dataset group no longer exists."), 404
        all_targets = existing.get("target_manifest") or targets_for_dataset_type(existing["dataset_type"])
        by_label = {target.get("label"): target for target in all_targets if isinstance(target, dict)}
        retry_targets = [
            dict(by_label[item.get("label")])
            for item in failed if isinstance(item, dict) and item.get("label") in by_label
        ]
        # Maintain order from the original manifest and de-duplicate failures.
        failed_labels = {item.get("label") for item in failed if isinstance(item, dict)}
        retry_targets = [dict(target) for target in all_targets if target.get("label") in failed_labels]
        if not retry_targets:
            return jsonify(error="The failed target list no longer matches this dataset manifest."), 409
        source_id = existing["source_photo_id"]
        source = get_face_photo_bytes(source_id)
        if not source:
            return jsonify(error="The original source photo is missing; failed targets cannot be retried."), 409
        next_id = uuid.uuid4().hex
        job = create_face_dataset_job(
            job_id=next_id, group_id=group["id"], profile_id=existing["profile_id"],
            dataset_type=existing["dataset_type"], backend=existing["backend"],
            expected_count=len(retry_targets), source_photo_id=source_id,
            target_manifest=retry_targets,
            group_count_base=int(group.get("generated_count") or 0),
        )
        update_face_dataset_group(
            group["id"], status="generating", generated_count=int(group.get("generated_count") or 0), error=""
        )
        cancel_event = threading.Event()
        with FACE_DATASET_JOB_LOCK:
            FACE_DATASET_JOB_EVENTS[next_id] = cancel_event
            future = FACE_DATASET_JOB_POOL.submit(_run_face_dataset_generation_job, next_id)
            FACE_DATASET_JOB_FUTURES[next_id] = future
        return jsonify(
            status="queued", job=_create_face_dataset_job_payload(job),
            group=get_face_dataset_group(group["id"]),
            message=f"Retrying {len(retry_targets)} failed target(s) only. Previously saved images will be retained.",
        ), 202
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not retry failed face dataset targets")
        return jsonify(error="Could not queue failed-target retry."), 503
    finally:
        with FACE_DATASET_JOB_LOCK:
            FACE_DATASET_STARTING = False


def _stage_profile_dataset_files(profile_id: str, filenames: list[str]) -> list[tuple[Path, Path]]:
    """Move dataset photos out of the training scan path until a DB delete commits."""
    folder = dataset_dir(validate_profile_id(profile_id)).resolve()
    staged: list[tuple[Path, Path]] = []
    try:
        for filename in filenames:
            name = Path(str(filename or "")).name
            if not name or name in {".", ".."}:
                continue
            for companion_name in (name, name + ".caption.txt"):
                source = folder / companion_name
                if source.parent.resolve() != folder or not source.is_file():
                    continue
                temporary = folder / ("." + companion_name + "." + uuid.uuid4().hex + ".delete")
                source.replace(temporary)
                staged.append((source, temporary))
        return staged
    except Exception:
        for source, temporary in reversed(staged):
            try:
                if temporary.exists() and not source.exists():
                    temporary.replace(source)
            except OSError:
                app.logger.exception("Could not restore a staged training photo after deletion preparation failed")
        raise


def _restore_staged_profile_files(staged: list[tuple[Path, Path]]) -> None:
    for source, temporary in reversed(staged):
        try:
            if temporary.exists() and not source.exists():
                temporary.replace(source)
        except OSError:
            app.logger.exception("Could not restore a staged training photo after a database failure")


def _discard_staged_profile_files(staged: list[tuple[Path, Path]]) -> None:
    for _source, temporary in staged:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            # The temporary extension is not recognized as a training image.
            app.logger.exception("Could not remove a staged training photo after successful database deletion")


@app.patch("/api/face-dataset-groups/<group_id>")
def api_update_face_dataset_group(group_id):
    if not re.fullmatch(r"[a-f0-9]{32}", group_id or ""):
        return jsonify(error="Invalid dataset group ID."), 400
    payload = request.get_json(silent=True) or {}
    try:
        existing_group = get_face_dataset_group(group_id)
        if not existing_group:
            return jsonify(error="Dataset group not found."), 404
        if "title" in payload and existing_group.get("status") == "generating":
            return jsonify(error="Wait for generation to finish before renaming this group."), 409
        group = update_face_dataset_group(
            group_id,
            title=payload.get("title") if "title" in payload else None,
            status=payload.get("status"),
            generated_count=payload.get("generated_count"),
            expected_count=payload.get("expected_count"),
            error=payload.get("error") if "error" in payload else None,
        )
        if not group:
            return jsonify(error="Dataset group not found."), 404
        return jsonify(group=group)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not update dataset group status")
        return jsonify(error="Could not update dataset group status."), 503


@app.delete("/api/face-dataset-groups/<group_id>")
def api_delete_face_dataset_group(group_id):
    if not re.fullmatch(r"[a-f0-9]{32}", group_id or ""):
        return jsonify(error="Invalid dataset group ID."), 400
    existing_group = get_face_dataset_group(group_id)
    if not existing_group:
        return jsonify(error="Dataset group not found."), 404
    if existing_group.get("status") == "generating":
        return jsonify(error="This dataset group is still generating. Wait for it to finish before deleting it."), 409
    profile = get_profile(existing_group["profile_id"])
    if profile and (
        profile.get("local_training_state") == "running"
        or profile.get("runpod_training_state") == "running"
    ):
        return jsonify(error="Face-model training is running. Dataset groups are locked until the training snapshot finishes."), 409
    try:
        photo_records = list_face_dataset_group_photo_records(group_id)
        staged = _stage_profile_dataset_files(
            existing_group["profile_id"],
            [photo["filename"] for photo in photo_records],
        )
    except Exception:
        app.logger.exception("Could not stage local photo files for dataset-group deletion")
        return jsonify(error="Could not prepare the group's local training photos for deletion."), 500
    try:
        deleted = delete_face_dataset_group(group_id)
    except Exception:
        _restore_staged_profile_files(staged)
        app.logger.exception("Could not delete dataset group from the database")
        return jsonify(error="Could not delete the dataset group from the database."), 503
    if not deleted:
        _restore_staged_profile_files(staged)
        return jsonify(error="Dataset group not found."), 404
    _discard_staged_profile_files(staged)
    return jsonify(status="deleted", id=group_id, deleted_photos=len(deleted.get("photos") or []))


@app.route("/api/face-photos/<photo_id>", methods=["PATCH", "PUT", "DELETE"])
def api_face_photo_detail(photo_id):
    if not re.fullmatch(r"[a-f0-9]{32}", photo_id or ""):
        return jsonify(error="Invalid face photo ID."), 400
    try:
        stored = get_face_photo_bytes(photo_id)
    except Exception:
        app.logger.exception("Could not read grouped face photo before update")
        return jsonify(error="Could not read the photo record from storage."), 503
    if not stored:
        return jsonify(error="Training photo not found."), 404
    metadata, _old_bytes = stored
    group_id = metadata.get("group_id")
    if not group_id:
        return jsonify(error="Only photos inside a named training group can be managed here."), 400
    group = get_face_dataset_group(group_id)
    if not group:
        return jsonify(error="The photo's dataset group no longer exists."), 404
    if group.get("status") == "generating":
        return jsonify(error="This group is still generating. Wait before editing its photos."), 409
    profile = get_profile(metadata["profile_id"])
    if profile and (
        profile.get("local_training_state") == "running"
        or profile.get("runpod_training_state") == "running"
    ):
        return jsonify(error="Face-model training is running. Photo approval and edits are locked until the training snapshot finishes."), 409

    if request.method == "PATCH":
        payload = request.get_json(silent=True) or {}
        if not ({"angle_label", "training_approval_status"} & set(payload)):
            return jsonify(error="Supply angle_label and/or training_approval_status."), 400
        try:
            photo = metadata
            if "angle_label" in payload:
                next_label = str(payload.get("angle_label") or "").strip()
                photo = update_face_photo(photo_id, angle_label=next_label, training_caption=next_label)
                if not photo:
                    return jsonify(error="Training photo not found."), 404
                caption_path = dataset_dir(metadata["profile_id"]) / (Path(metadata["filename"]).name + ".caption.txt")
                if metadata.get("photo_kind") in {"angle", "expression", "body"}:
                    caption_path.write_text(next_label[:1200], encoding="utf-8")
                else:
                    caption_path.unlink(missing_ok=True)
            if "training_approval_status" in payload:
                approval = update_face_photo_approval(
                    photo_id, approval_status=str(payload.get("training_approval_status") or "").strip().lower()
                )
                if not approval:
                    return jsonify(error="Training photo not found."), 404
                photo = dict(photo, training_approval_status=approval["training_approval_status"])
            return jsonify(status="updated", photo=photo)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception("Could not update training photo label")
            return jsonify(error="Could not update the training photo label."), 503

    if request.method == "PUT":
        upload = request.files.get("photo")
        try:
            images = _parse_uploads([upload] if upload and upload.filename else [], max_files=1)
            if not images:
                return jsonify(error="Choose a replacement photo file."), 400
            buffer = io.BytesIO()
            images[0].save(buffer, format="JPEG", quality=95, optimize=True)
            image_data = buffer.getvalue()
            destination = dataset_dir(metadata["profile_id"]) / Path(metadata["filename"]).name
            if destination.parent.resolve() != dataset_dir(metadata["profile_id"]).resolve():
                return jsonify(error="Invalid training photo path."), 400
            temporary = destination.with_name("." + destination.name + "." + uuid.uuid4().hex + ".tmp")
            temporary.write_bytes(image_data)
            try:
                photo = update_face_photo(photo_id, image_data=image_data, mime_type="image/jpeg")
                if not photo:
                    raise ValueError("Training photo not found.")
                temporary.replace(destination)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            return jsonify(status="replaced", photo=photo)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception("Could not replace a training photo")
            return jsonify(error="Could not replace the training photo in storage."), 503

    try:
        staged = _stage_profile_dataset_files(metadata["profile_id"], [metadata["filename"]])
    except Exception:
        app.logger.exception("Could not stage training photo for deletion")
        return jsonify(error="Could not prepare the local training photo for deletion."), 500
    try:
        deleted = delete_face_photo(photo_id)
    except Exception:
        _restore_staged_profile_files(staged)
        app.logger.exception("Could not delete training photo from the database")
        return jsonify(error="Could not delete the training photo from storage."), 503
    if not deleted:
        _restore_staged_profile_files(staged)
        return jsonify(error="Training photo not found."), 404
    _discard_staged_profile_files(staged)
    if metadata.get("photo_kind") in {"angle", "expression", "body"}:
        new_count = max(0, int(group.get("generated_count") or 0) - 1)
        next_status = "partial" if new_count < int(group.get("expected_count") or 5) else group.get("status")
        try:
            update_face_dataset_group(
                group_id, generated_count=new_count, status=next_status, error=""
            )
        except Exception:
            app.logger.exception("Could not recalculate grouped photo count after deletion")
    return jsonify(status="deleted", id=photo_id, group_id=group_id)


@app.get("/api/face-photos/<photo_id>/content")
def face_photo_content(photo_id):
    if not re.fullmatch(r"[a-f0-9]{32}", photo_id or ""):
        return jsonify(error="Invalid face photo ID."), 400
    try:
        stored = get_face_photo_bytes(photo_id)
    except Exception:
        app.logger.exception("Could not read grouped face photo")
        return jsonify(error="Could not read the grouped photo from storage."), 503
    if not stored:
        return jsonify(error="Grouped face photo not found."), 404
    metadata, image_data = stored
    return send_file(io.BytesIO(image_data), mimetype=metadata["mime_type"], max_age=0)


@app.post("/api/face-photos/<photo_id>/edit-preview")
def api_preview_face_photo_edit(photo_id):
    """Generate a non-persistent img2img preview for a single grouped photo."""
    if not re.fullmatch(r"[a-f0-9]{32}", photo_id or ""):
        return jsonify(error="Invalid training photo ID."), 400
    try:
        stored = get_face_photo_bytes(photo_id)
    except Exception:
        app.logger.exception("Could not read training photo for edit preview")
        return jsonify(error="Could not read the source photo."), 503
    if not stored:
        return jsonify(error="Training photo not found."), 404
    metadata, image_bytes = stored
    group = get_face_dataset_group(metadata.get("group_id")) if metadata.get("group_id") else None
    if not group:
        return jsonify(error="The training photo is not inside a named dataset group."), 400
    if group.get("status") == "generating":
        return jsonify(error="Wait for this dataset group to finish generating before editing a photo."), 409
    try:
        prompt = _clean_prompt(request.form.get("prompt"), "Edit prompt", 1200)
        negative_prompt = _clean_prompt(request.form.get("negative_prompt", ""), "Negative prompt", 600)
        strength = float(request.form.get("strength", "0.35"))
        steps = resolve_image_inference_steps(request.form.get("steps"), "sd15")
        backend = _resolve_compute_backend(request.form)
        use_global_body_model = _truthy(request.form.get("use_global_body_model"))
        seed = resolve_generation_seed(request.form.get("seed"))
        task_id = (request.form.get("task_id") or uuid.uuid4().hex).strip().lower()
        if not re.fullmatch(r"[a-f0-9]{32}", task_id):
            raise ValueError("Invalid generation task ID.")
        if not 0.2 <= strength <= 0.95:
            raise ValueError("Edit strength must be 0.20–0.95.")
        if not prompt:
            raise ValueError("Describe the change you want to preview.")
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400

    profile_id = metadata.get("profile_id")
    if is_global_body_profile(profile_id):
        profile_id = None
    profile = get_profile(profile_id) if profile_id else None
    if profile_id and (not profile or not profile_ready_for_backend(profile_id, "runpod" if backend in {"runpod", "cloud_gpu"} else "local")):
        # The source photo itself still conditions img2img; avoid forcing an untrained profile LoRA.
        profile_id = None
    if use_global_body_model:
        body_profile = ensure_global_body_profile()
        body_backend = "runpod" if backend in {"runpod", "cloud_gpu"} else "local"
        if not profile_ready_for_backend(GLOBAL_BODY_PROFILE_ID, body_backend):
            return jsonify(error="The shared body model is not trained for this backend yet."), 400
        if backend not in {"runpod", "cloud_gpu"}:
            prompt = GLOBAL_BODY_PROFILE_TOKEN + ", " + prompt

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            init_image = ImageOps.exif_transpose(source).convert("RGB")
            init_image.load()
        edit_aspect_ratio = "portrait" if group.get("dataset_type") == "body_type" else "square"
        width, height = resolve_image_dimensions(edit_aspect_ratio)
        init_image = ImageOps.fit(init_image, (width, height), method=Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="The saved training photo cannot be read as an image."), 400

    if not generation_lock.acquire(blocking=False):
        return jsonify(error="Another generation is running. Please wait, then retry the preview."), 429
    try:
        if backend in {"runpod", "cloud_gpu"}:
            data = {
                "prompt": prompt, "negative_prompt": negative_prompt, "steps": str(steps),
                "strength": str(strength), "seed": str(seed), "task_id": task_id,
                "aspect_ratio": edit_aspect_ratio, "image_preset": "full_body_photo" if edit_aspect_ratio == "portrait" else "photorealistic",
                "use_global_body_model": "true" if use_global_body_model else "false",
            }
            if profile_id:
                data["face_profile_id"] = profile_id
            buffer = io.BytesIO()
            init_image.save(buffer, format="PNG")
            buffer.seek(0)
            response = cloud_worker_request(
                "POST", "/api/remote/generate", data=data,
                files={"image": ("training-photo.png", buffer, "image/png")}, timeout=(20, 600),
            )
            image_data = response.content
        else:
            if backend == "local_gpu" and not torch.cuda.is_available():
                return jsonify(error="System GPU is unavailable in this Python environment. select the cloud GPU or local CPU."), 400
            pipeline = _load_cpu_or_gpu_pipeline(
                "img2img", profile_id, backend, use_global_body_model=use_global_body_model
            )
            effective_prompt, effective_negative = build_generation_prompts(
                prompt, negative_prompt, "full_body_photo" if edit_aspect_ratio == "portrait" else "photorealistic",
                has_reference_image=True,
            )
            generator_device = "cuda" if backend == "local_gpu" else "cpu"
            result = pipeline(
                prompt=effective_prompt, negative_prompt=effective_negative or None,
                image=init_image, strength=strength, width=width, height=height,
                num_inference_steps=steps, guidance_scale=7.5,
                generator=torch.Generator(device=generator_device).manual_seed(seed),
            ).images[0]
            buffer = io.BytesIO()
            result.save(buffer, format="PNG")
            image_data = buffer.getvalue()
        if not image_data:
            return jsonify(error="The model returned an empty preview image."), 502
        return jsonify(
            status="preview_ready", photo_id=photo_id,
            image_data_url="data:image/png;base64," + base64.b64encode(image_data).decode("ascii"),
            message="Preview generated only. The saved training photo has not been changed.",
        )
    except (RuntimeError, ValueError) as exc:
        app.logger.warning("Photo edit preview failed: %s", str(exc)[:500])
        message = str(exc)
        if "out of memory" in message.lower() or "memory" in message.lower():
            message = "The selected device ran out of memory. Try fewer steps or local CPU or the cloud GPU."
        return jsonify(error="Preview generation failed: " + message), 502
    except Exception as exc:
        app.logger.exception("Unexpected photo edit preview failure")
        message = str(exc)
        if "out of memory" in message.lower() or "memory" in message.lower():
            message = "The selected device ran out of memory. Try fewer steps or local CPU or the cloud GPU."
        return jsonify(error="Preview generation failed: " + message), 500
    finally:
        generation_lock.release()


@app.post("/api/face-profiles/<profile_id>/photos/from-assets")
def api_add_generated_photos(profile_id):
    try:
        profile_id = validate_profile_id(profile_id)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    profile = get_profile(profile_id)
    if not profile:
        return jsonify(error="Face profile not found."), 404
    payload = request.get_json(silent=True) or {}
    asset_ids = payload.get("asset_ids")
    group_id = str(payload.get("group_id") or "").strip() or None
    angle_labels = payload.get("angle_labels") or []
    if not isinstance(asset_ids, list) or not asset_ids:
        return jsonify(error="Select one or more generated images."), 400
    if group_id:
        if not re.fullmatch(r"[a-f0-9]{32}", group_id):
            return jsonify(error="Invalid dataset group ID."), 400
        group = get_face_dataset_group(group_id)
        if not group or group["profile_id"] != profile_id:
            return jsonify(error="Dataset group not found for this face profile."), 404
        if not isinstance(angle_labels, list) or len(angle_labels) != len(asset_ids):
            return jsonify(error="Supply one angle label for each generated image."), 400
    if len(asset_ids) > 30:
        return jsonify(error="Add at most 30 generated images per request."), 400
    if len(set(map(str, asset_ids))) != len(asset_ids):
        return jsonify(error="The selection contains duplicate image IDs."), 400
    added = 0
    try:
        for asset_id in asset_ids:
            asset_id = str(asset_id)
            if not re.fullmatch(r"[a-f0-9]{32}", asset_id):
                return jsonify(error="One selected image ID is invalid."), 400
            asset = get_asset(asset_id, include_content=True)
            if not asset or asset["asset_type"] != "image":
                return jsonify(error="One selected item is not a saved image."), 400
            with Image.open(io.BytesIO(asset["media_data"])) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
            if image.width < 128 or image.height < 128:
                return jsonify(error="Every selected image must be at least 128 × 128 pixels."), 400
            label = str(angle_labels[added] or "")[:80] if group_id else None
            group_type = group.get("dataset_type", "face_angles") if group_id else "face_angles"
            if group_type == "body_type":
                photo_kind = "body"
            elif group_type == "expressions":
                photo_kind = "expression"
            elif label in {
                "Front view", "Three-quarter left", "Three-quarter right", "Left profile", "Right profile"
            }:
                photo_kind = "angle"
            else:
                photo_kind = "manual"
            save_profile_image(
                profile_id, image, group_id=group_id, angle_label=label, photo_kind=photo_kind
            )
            added += 1
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        return jsonify(error="A selected media item is not a valid image: " + str(exc)), 400
    except Exception:
        app.logger.exception("Could not copy selected generated images to face dataset")
        return jsonify(error="Could not save selected images to the database or local dataset."), 503
    return jsonify(status="saved", added=added, profile=get_profile(profile_id))



@app.get("/diagnostics")
def diagnostics_page():
    return render_template("diagnostics.html", active_page="diagnostics")


@app.get("/geometry")
def geometry_page():
    return render_template("geometry.html", active_page="geometry")


@app.post("/api/geometry/analyze")
def api_geometry_analyze():
    upload = request.files.get("image")
    if not upload or not upload.filename:
        return jsonify(error="Upload an image to analyze face and body geometry."), 400
    try:
        raw = upload.stream.read(8 * 1024 * 1024 + 1)
        if not raw or len(raw) > 8 * 1024 * 1024:
            return jsonify(error="Geometry analysis images must be non-empty and 8 MB or smaller."), 413
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
        return jsonify(analysis=analyze_geometry(image))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify(error="Upload a valid PNG, JPG or WEBP image."), 400


@app.get("/api/system/diagnostics")
def system_diagnostics():
    """Sanitized operational diagnostics for authenticated workspace administrators."""
    db = database_status()
    storage = {}
    for name, folder in {
        "outputs": OUTPUT_DIR,
        "videos": VIDEO_OUTPUT_DIR,
        "face_models": LORA_DIR,
    }.items():
        try:
            usage = shutil.disk_usage(folder)
            storage[name] = {
                "writable": os.access(folder, os.W_OK),
                "free_gb": round(usage.free / (1024 ** 3), 2),
            }
        except OSError:
            storage[name] = {"writable": False, "free_gb": None}
    gpu = {"available": False, "name": None, "vram_total_gb": None, "error": None}
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu = {
                "available": True, "name": torch.cuda.get_device_name(0),
                "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
                "error": None,
            }
    except Exception as exc:
        gpu["error"] = type(exc).__name__
    worker = {"configured": cloud_worker_configured(), "reachable": None, "message": "Not configured."}
    if worker["configured"]:
        try:
            response = runpod_request("GET", "/api/remote/health", timeout=(3, 5))
            payload = response.json() if hasattr(response, "json") else {}
            worker.update(reachable=True, message="Remote GPU worker responded.", health=payload.get("status", "unknown"))
        except Exception as exc:
            worker.update(reachable=False, message="Remote GPU worker health probe failed.", error=type(exc).__name__)
    components = {
        "database": {"status": "ok" if db.get("connected") else "degraded", "configured": db.get("configured_postgresql", False)},
        "local_gpu": {"status": "available" if gpu["available"] else "unavailable", **gpu},
        "remote_worker": {"status": "available" if worker.get("reachable") else ("unavailable" if worker["configured"] else "not_configured"), **worker},
        "storage": {
            "status": "ok" if all(item["writable"] for item in storage.values()) else "degraded",
            "directories": storage,
        },
        "models": {
            "sd15_available": (MODEL_DIR / "model_index.json").is_file(),
            "animatediff_adapter_available": (MOTION_DIR / "config.json").is_file(),
            "face_model_profiles": len(list_profiles()),
        },
        "jobs": {
            "generation_lock_busy": generation_lock.locked(),
            "training_threads": TRAINING_POOL._max_workers,
            "training_queue_depth": TRAINING_POOL._work_queue.qsize(),
        },
    }
    critical = [name for name in ("database", "storage") if components[name]["status"] != "ok"]
    return jsonify(
        status="degraded" if critical else "ok",
        app_version=os.environ.get("APP_VERSION", "development"),
        python_version=platform.python_version(),
        platform=platform.system(),
        components=components,
        note="Diagnostics omit secrets, prompts, profile names, face data and filesystem paths.",
    )


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        storage=database_status(),
        image_model_loaded=pipe is not None,
        image_model_error=model_error,
        face_profiles=len(list_profiles()),
        video_model_loaded=video_pipe is not None,
        video_adapter_ready=(MOTION_DIR / "config.json").is_file(),
        gpu_worker_configured=cloud_worker_configured(),
        # Keep the health endpoint lightweight on small hosted instances.
        # The detailed probe remains available through /api/gpu-status.
        local_gpu={"available": False, "name": None, "vram_gb": None, "probe": "deferred"},
        note="GPU toggle off means local CPU. When on, available GPU backends can be selected.",
    )


@app.get("/api/gpu-status")
def gpu_status():
    probe_cloud = _truthy(request.args.get("probe"))
    result = _compute_options(probe_cloud=probe_cloud)
    result["configured"] = result["gpu_worker_configured"]
    result["connected"] = result["cloud_gpu"]["available"]
    result["worker"] = {
        "cuda_available": result["cloud_gpu"]["available"],
        "gpu_name": result["cloud_gpu"]["name"],
        "vram_gb": result["cloud_gpu"]["vram_gb"],
    }
    if result["cloud_error"]:
        result["message"] = result["cloud_error"]
    return jsonify(result)


@app.get("/api/face-profiles")
def api_face_profiles():
    profiles = []
    if database_url_configured():
        # Read the configured database even if a legacy-cache migration has a problem.
        # A migration/cache error must not hide profiles that already exist in Supabase.
        try:
            list_profiles()
        except Exception:
            app.logger.exception("Legacy profile migration/cache read failed; continuing with database records")
        try:
            database_profiles = list_face_profile_records()
            cached_profiles = {}
            try:
                cached_profiles = {profile["id"]: profile for profile in list_profiles()}
            except Exception:
                app.logger.exception("Could not enrich database profiles from the compatibility layer")
            for record in database_profiles:
                if record.get("id") == GLOBAL_BODY_PROFILE_ID:
                    continue
                existing = cached_profiles.get(record["id"], {})
                profiles.append({
                    **record,
                    **existing,
                    "image_count": int(record.get("image_count", 0) or 0),
                })
            profiles.sort(key=lambda item: item.get("created_at", ""))
        except Exception:
            app.logger.exception("Could not read face profiles from the configured database")
            return jsonify(error="Could not load face profiles. Check the database connection and server logs."), 503
    else:
        try:
            profiles = list_profiles()
        except Exception:
            app.logger.exception("Could not load local face profiles")
            return jsonify(error="Could not load face profiles. Check the application logs."), 503

    response = jsonify(profiles=profiles, count=len(profiles))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.post("/api/face-profiles")
def api_create_face_profile():
    # Browser fetch requests receive JSON; ordinary HTML form submissions should
    # return to the Face Models page rather than rendering a JSON document.
    wants_json = (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or "application/json" in request.headers.get("Accept", "").lower()
    )
    try:
        name = _clean_prompt(request.form.get("name"), "Profile name", 80)
        token = (request.form.get("token") or "").strip() or None
        description = request.form.get("description") or ""
        uploads = request.files.getlist("photos")
        images = _parse_uploads(uploads) if any(item and item.filename for item in uploads) else []
        profile = create_profile(name, token=token, description=description)
        for image in images:
            save_profile_image(profile["id"], image)
        profile = get_profile(profile["id"])
    except ValueError as exc:
        if not wants_json:
            return redirect(url_for("faces_page", profile_error=str(exc)), code=303)
        return jsonify(error=str(exc)), 400
    except RuntimeError as exc:
        app.logger.exception("Could not create face profile")
        if not wants_json:
            return redirect(url_for("faces_page", profile_error="Could not save the face profile. Check database connectivity."), code=303)
        return jsonify(error=str(exc)), 500

    if not wants_json:
        return redirect(url_for("faces_page", profile_created=profile["name"]), code=303)
    return jsonify(status="created", profile=profile), 201


@app.post("/api/face-profiles/<profile_id>/photos")
def api_add_face_photos(profile_id):
    try:
        profile_id = validate_profile_id(profile_id)
        if not get_profile(profile_id):
            return jsonify(error="Face profile not found."), 404
        group_id = (request.form.get("group_id") or "").strip() or None
        if not database_url_configured():
            return jsonify(error="Face-photo review and training approval require the configured PostgreSQL database. Configure DATABASE_URL before uploading training photos."), 503
        if group_id:
            group = get_face_dataset_group(group_id)
            if not group or group["profile_id"] != profile_id:
                return jsonify(error="Dataset group not found for this profile."), 404
            if group.get("status") == "generating":
                return jsonify(error="Wait for angle generation to finish before adding more photos to this group."), 409
        uploads = [item for item in request.files.getlist("photos") if item and item.filename]
        images = _parse_uploads(uploads)
        if not images:
            return jsonify(error="Choose one or more photos to upload."), 400
        labels = request.form.getlist("labels")
        if not group_id:
            group = create_face_dataset_group(
                profile_id, "Manual uploads " + datetime.now().strftime("%Y-%m-%d %H:%M"),
                expected_count=min(max(len(images), 1), 30), dataset_type="face_angles",
            )
            group_id = group["id"]
        for index, image in enumerate(images):
            label = (labels[index].strip() if index < len(labels) else "") or f"Additional photo {index + 1}"
            group_type = group.get("dataset_type", "face_angles")
            if group_type == "body_type":
                photo_kind = "body"
            elif group_type == "expressions":
                photo_kind = "expression"
            elif label in {
                "Front view", "Three-quarter left", "Three-quarter right", "Left profile", "Right profile"
            }:
                photo_kind = "angle"
            else:
                photo_kind = "manual"
            save_profile_image(
                profile_id, image, group_id=group_id, angle_label=label, photo_kind=photo_kind
            )
        if group_id:
            update_face_dataset_group(
                group_id, status="completed" if group.get("status") == "generating" else None,
                generated_count=(group.get("generated_count", 0) + len(images)) if group.get("status") == "generating" else None,
                error="",
            )
        return jsonify(status="saved", profile=get_profile(profile_id), added=len(images), group_id=group_id)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/face-profiles/<profile_id>/train")
def api_train_face_profile(profile_id):
    try:
        profile_id = validate_profile_id(profile_id)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    profile = get_profile(profile_id)
    if not profile:
        return jsonify(error="Face profile not found."), 404
    try:
        approved_paths = _approved_profile_training_paths(profile_id)
    except Exception:
        app.logger.exception("Could not load human-approved face training photos")
        return jsonify(error="Could not verify photo approvals. Check the database connection before training."), 503
    if len(approved_paths) < 5:
        return jsonify(
            error=f"At least 5 photos must be explicitly approved for training. Approved: {len(approved_paths)}. "
                  "Review the photos in Training datasets and approve the usable images first."
        ), 400
    try:
        training_mode = resolve_training_mode(request.form.get("training_mode"))
        steps, resolution = validate_training_settings(
            training_mode, request.form.get("steps", "400" if training_mode == TRAINING_MODE_FULL_FINETUNE else "800"),
            request.form.get("resolution", "512"),
        )
        backend = _resolve_compute_backend(request.form)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    if backend == "cpu":
        return jsonify(error=(
            "Face-model training requires a CUDA GPU. Enable GPU acceleration and select an available "
            "System GPU or cloud GPU. CPU fallback is not supported for training."
        )), 400

    if backend == "cloud_gpu":
        if not cloud_worker_configured():
            return jsonify(error=(
                "Cloud GPU worker is not configured. Set GPU_WORKER_URL and REMOTE_API_TOKEN in .env, "
                "start the configured remote GPU worker and its HTTPS endpoint, then restart the app."
            )), 400
        if training_mode == TRAINING_MODE_FULL_FINETUNE:
            try:
                health = cloud_worker_request("GET", "/api/remote/health", timeout=(8, 12)).json()
                validate_training_vram(training_mode, health.get("vram_gb"))
            except (RuntimeError, ValueError) as exc:
                return jsonify(error=str(exc)), 400

        opened_files = []
        try:
            files = []
            for path in approved_paths:
                handle = path.open("rb")
                opened_files.append(handle)
                files.append(("photos", (path.name, handle, "image/jpeg")))
                caption_path = path.with_name(path.name + ".caption.txt")
                if caption_path.is_file():
                    caption_handle = caption_path.open("rb")
                    opened_files.append(caption_handle)
                    files.append(("captions", (path.name, caption_handle, "text/plain")))

            response = cloud_worker_request(
                "POST", "/api/remote/train-profile",
                data={
                    "profile_id": profile_id,
                    "name": profile["name"],
                    "token": profile["token"],
                    "description": profile.get("description", ""),
                    "steps": str(steps),
                    "resolution": str(resolution),
                    "training_mode": training_mode,
                },
                files=files, timeout=(15, 90),
            )
            job = response.json()
        except (RuntimeError, ValueError) as exc:
            return jsonify(error=str(exc)), 502
        finally:
            for handle in opened_files:
                handle.close()
        job_id = job.get("job_id")
        if not job_id:
            return jsonify(error="Cloud GPU worker did not return a training job ID."), 502
        update_profile(
            profile_id, runpod_training_state="running", runpod_training_job_id=job_id,
            runpod_training_error=None,
        )
        method_label = "Full SD 1.5 U-Net fine-tuning" if training_mode == TRAINING_MODE_FULL_FINETUNE else "LoRA training"
        return jsonify(
            status="running", backend="runpod", job_id=job_id, training_mode=training_mode,
            message=f"Cloud GPU {method_label} has started.",
        ), 202

    if not torch.cuda.is_available():
        return jsonify(error=(
            "System GPU was selected, but this Python environment cannot access a CUDA GPU. "
            "Choose cloud GPU or install a compatible CUDA-enabled PyTorch build."
        )), 400
    if training_mode == TRAINING_MODE_FULL_FINETUNE:
        try:
            local_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            validate_training_vram(training_mode, local_vram_gb)
        except (RuntimeError, ValueError) as exc:
            return jsonify(error=str(exc)), 400

    job_id = uuid.uuid4().hex
    update_profile(
        profile_id, local_training_state="running", local_training_job_id=job_id,
        local_training_error=None, local_model_ready=False,
    )
    with LOCAL_TRAIN_JOBS_LOCK:
        LOCAL_TRAIN_JOBS[job_id] = {
            "status": "running", "profile_id": profile_id, "training_mode": training_mode,
        }
    TRAINING_POOL.submit(
        _run_local_training, profile_id, steps, resolution, job_id,
        [path.name for path in approved_paths], training_mode,
    )
    method_label = "Full SD 1.5 U-Net fine-tuning" if training_mode == TRAINING_MODE_FULL_FINETUNE else "LoRA training"
    return jsonify(
        status="running", backend="local", job_id=job_id, training_mode=training_mode,
        message=f"Local {method_label} has started.",
    ), 202


@app.get("/api/face-profiles/<profile_id>/model-versions")
def api_face_model_versions(profile_id):
    try:
        profile_id = validate_profile_id(profile_id)
        if not get_profile(profile_id):
            return jsonify(error="Face profile not found."), 404
        backend = (request.args.get("backend") or "").strip().lower() or None
        versions = list_face_model_versions(profile_id, backend=backend)
        return jsonify(profile_id=profile_id, versions=versions)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not list face-model versions")
        return jsonify(error="Face-model version history is unavailable. Check PostgreSQL connectivity."), 503


@app.post("/api/face-profiles/<profile_id>/model-versions/<version_id>/restore")
def api_restore_face_model_version(profile_id, version_id):
    try:
        profile_id = validate_profile_id(profile_id)
        profile = get_profile(profile_id)
        if not profile:
            return jsonify(error="Face profile not found."), 404
        if (
            profile.get("local_training_state") == "running"
            or profile.get("runpod_training_state") == "running"
        ):
            return jsonify(error="Cannot restore a model while face training is running."), 409
        version = get_face_model_version(profile_id, version_id)
        if not version:
            return jsonify(error="Face-model version not found."), 404
        bundle_data = version.get("bundle_data") or b""
        if sha256_bytes(bundle_data) != version.get("sha256"):
            return jsonify(error="Stored model bundle checksum failed. The current model was not changed."), 409
        if version.get("backend") == "runpod":
            if not cloud_worker_configured():
                return jsonify(error="The cloud GPU worker is not configured; the archived version remains safe in PostgreSQL."), 503
            response = runpod_request(
                "POST", f"/api/remote/models/{profile_id}/restore",
                data={"sha256": version["sha256"]},
                files={"bundle": ("face-lora-version.zip", io.BytesIO(bundle_data), "application/zip")},
                timeout=(20, 600),
            )
            update_profile(
                profile_id, runpod_model_ready=True,
                runpod_training_state="completed", runpod_training_error=None,
            )
        elif version.get("backend") == "local":
            temp_root = Path(tempfile.mkdtemp(prefix=f"restore-{profile_id}-", dir=str(LORA_DIR)))
            staging = temp_root / "staging"
            backup = temp_root / "previous"
            target = model_path(profile_id)
            try:
                safe_extract_lora_bundle(bundle_data, staging)
                if target.exists():
                    target.rename(backup)
                try:
                    staging.rename(target)
                except Exception:
                    if backup.exists() and not target.exists():
                        backup.rename(target)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            finally:
                shutil.rmtree(temp_root, ignore_errors=True)
            update_profile(
                profile_id, local_model_ready=True,
                local_training_state="completed", local_training_error=None,
            )
        else:
            return jsonify(error="Unsupported model artifact backend."), 400
        return jsonify(
            status="restored", profile=get_profile(profile_id),
            restored_version={
                "id": version["id"], "version_number": version["version_number"],
                "sha256": version["sha256"],
            },
        )
    except (ValueError, OSError) as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Could not restore face-model version")
        return jsonify(error="Face-model version restore failed. The previous model was preserved when possible."), 500


@app.get("/api/face-profiles/<profile_id>/train-status")
def api_face_train_status(profile_id):
    try:
        profile_id = validate_profile_id(profile_id)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    profile = get_profile(profile_id)
    if not profile:
        return jsonify(error="Face profile not found."), 404
    backend = request.args.get("backend", "local").strip().lower()
    if backend == "local":
        job_id = profile.get("local_training_job_id")
        with LOCAL_TRAIN_JOBS_LOCK:
            local_job = LOCAL_TRAIN_JOBS.get(job_id, {}) if job_id else {}
        return jsonify(
            status=profile.get("local_training_state", "not_trained"),
            training_mode=profile.get("local_training_mode", TRAINING_MODE_LORA),
            error=profile.get("local_training_error"),
            job=local_job,
            profile=get_profile(profile_id),
        )
    if backend == "cloud_gpu":
        backend = "runpod"
    if backend not in {"runpod", "cloud_gpu"}:
        return jsonify(error="Backend must be local or cloud_gpu."), 400
    job_id = profile.get("runpod_training_job_id")
    if not job_id:
        return jsonify(status=profile.get("runpod_training_state", "not_trained"), profile=profile)
    try:
        payload = cloud_worker_request("GET", f"/api/remote/jobs/{job_id}", timeout=(10, 15)).json()
    except RuntimeError as exc:
        return jsonify(error=str(exc), status="running", profile=profile), 502
    state = payload.get("status", "running")
    if state == "completed":
        training_mode = resolve_training_mode(payload.get("training_mode"))
        if (
            training_mode == TRAINING_MODE_LORA
            and database_url_configured()
            and profile.get("runpod_training_state") != "completed"
        ):
            try:
                model_response = cloud_worker_request(
                    "GET", f"/api/remote/models/{profile_id}", timeout=(15, 120)
                )
                file_count = int(model_response.headers.get("X-Model-File-Count", "1"))
                _persist_face_model_bundle(profile_id, "runpod", model_response.content, file_count)
            except Exception as exc:
                app.logger.warning("Could not back up cloud GPU LoRA bundle to PostgreSQL: %s", type(exc).__name__)
        # Full U-Net checkpoints are large and remain on the worker's configured
        # Google Drive model archive; do not stream gigabytes through the web app.
        update_profile(
            profile_id, runpod_training_state="completed", runpod_training_mode=training_mode,
            runpod_training_error=None, runpod_model_ready=True,
        )
        payload["training_mode"] = training_mode
    elif state == "failed":
        update_profile(
            profile_id, runpod_training_state="failed",
            runpod_training_error=(payload.get("error") or "Cloud GPU training failed")[-3500:],
        )
    updated_profile = get_profile(profile_id)
    return jsonify(
        status=state, error=payload.get("error"), job=payload,
        training_mode=(updated_profile or {}).get("runpod_training_mode", TRAINING_MODE_LORA),
        profile=updated_profile,
    )


def _load_cpu_or_gpu_pipeline(
    mode, profile_id, compute_backend="cpu", *, use_global_body_model=False,
    model_family="sd15", profile_training_backend="local",
):
    """Load one compatible image model family and its optional SD 1.5 adapters."""
    global pipe, pipeline_mode, pipeline_device, pipeline_family, pipeline_profile_key, active_lora, model_error
    global video_pipe, active_video_lora
    family = resolve_model_family(model_family)
    config = model_configuration(family)
    training_mode = profile_model_training_mode(profile_id, profile_training_backend) if profile_id else TRAINING_MODE_LORA
    requested_profile_key = profile_id if profile_id and training_mode == TRAINING_MODE_FULL_FINETUNE else None

    if profile_id and not supports_face_lora(family):
        raise ValueError(
            "The selected trained face model is for Stable Diffusion 1.5 and is incompatible with the selected model family. "
            "Choose Stable Diffusion 1.5 for this trained identity, or generate without that identity model."
        )
    if profile_id and training_mode == TRAINING_MODE_FULL_FINETUNE:
        ensure_full_finetune_model_cached(profile_id, backend=profile_training_backend)
    if use_global_body_model and family != "sd15":
        raise ValueError(
            "The shared body LoRA was trained for Stable Diffusion 1.5 and is unavailable for the selected model family. "
            "The selected base model can generate normal anatomy without this optional adapter."
        )
    if family == "sdxl" and mode == "pose_img2img":
        raise ValueError(
            "The configured face-pose ControlNet is SD 1.5-specific. SDXL pose conditioning is not enabled until "
            "an SDXL-compatible ControlNet is configured and benchmarked."
        )

    if compute_backend not in {"cpu", "local_gpu"}:
        raise ValueError("Local image pipeline requires the CPU or System GPU backend.")
    if compute_backend == "local_gpu" and not torch.cuda.is_available():
        raise ValueError("System GPU was selected but CUDA is unavailable to this Python environment.")
    with model_lock:
        use_cuda = compute_backend == "local_gpu"
        device = "cuda" if use_cuda else "cpu"
        if (
            pipe is None or pipeline_mode != mode or pipeline_device != device
            or pipeline_family != family or pipeline_profile_key != requested_profile_key
        ):
            pipe = None
            pipeline_mode = None
            pipeline_device = None
            pipeline_family = None
            pipeline_profile_key = None
            active_lora = None
            video_pipe = None
            active_video_lora = None
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

            local_model = config["source"]
            if not use_cuda:
                if family != "sd15":
                    raise ValueError(
                        "Local CPU fallback currently supports only Stable Diffusion 1.5. "
                        "Select SD 1.5 or start the GHive GPU worker for other model families."
                    )
                if not isinstance(local_model, Path) or not (local_model / "model_index.json").is_file():
                    raise ValueError(
                        "Local Stable Diffusion 1.5 files were not found. Place the complete Diffusers "
                        "model folder at models/stable-diffusion-v1-5 or set SD_MODEL_PATH in .env. "
                        "CPU fallback will not download model weights automatically."
                    )
            dtype = torch.float16 if use_cuda else torch.float32
            controlnet = None
            if mode == "pose_img2img":
                from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
                controlnet_id = os.environ.get(
                    "FACE_POSE_CONTROLNET_ID", "CrucibleAI/ControlNetMediaPipeFace"
                ).strip() or "CrucibleAI/ControlNetMediaPipeFace"
                controlnet_subfolder = os.environ.get(
                    "FACE_POSE_CONTROLNET_SUBFOLDER", "diffusion_sd15"
                ).strip()
                controlnet_kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": False}
                if controlnet_subfolder and controlnet_subfolder.lower() not in {"none", "root", "/"}:
                    controlnet_kwargs["subfolder"] = controlnet_subfolder
                controlnet = ControlNetModel.from_pretrained(controlnet_id, **controlnet_kwargs)
                pipeline_class = StableDiffusionControlNetImg2ImgPipeline
            elif family == "sdxl":
                from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline
                pipeline_class = StableDiffusionXLImg2ImgPipeline if mode == "img2img" else StableDiffusionXLPipeline
            else:
                from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
                pipeline_class = StableDiffusionImg2ImgPipeline if mode == "img2img" else StableDiffusionPipeline

            kwargs = {
                "torch_dtype": dtype,
                "safety_checker": None,
                "requires_safety_checker": False, "low_cpu_mem_usage": False,
            }
            if controlnet is not None:
                kwargs["controlnet"] = controlnet
            if profile_id and training_mode == TRAINING_MODE_FULL_FINETUNE:
                from diffusers import UNet2DConditionModel
                finetuned_unet_path = full_finetune_model_path(profile_id)
                if not (finetuned_unet_path / "config.json").is_file():
                    raise ValueError("The selected full fine-tuned SD 1.5 U-Net checkpoint is incomplete.")
                kwargs["unet"] = UNet2DConditionModel.from_pretrained(
                    str(finetuned_unet_path), torch_dtype=dtype, local_files_only=True, low_cpu_mem_usage=False,
                )
            if isinstance(local_model, Path):
                if not (local_model / "model_index.json").is_file():
                    raise ValueError(
                        f"{family} model path must be a Diffusers model folder containing model_index.json."
                    )
                kwargs["local_files_only"] = True
            try:
                loaded = pipeline_class.from_pretrained(local_model, **kwargs)
                if controlnet is not None:
                    control_dim = getattr(controlnet.config, "cross_attention_dim", None)
                    text_encoder = getattr(loaded, "text_encoder", None)
                    text_dim = getattr(getattr(text_encoder, "config", None), "hidden_size", None)
                    if isinstance(control_dim, int) and isinstance(text_dim, int) and control_dim != text_dim:
                        raise RuntimeError(
                            "Face-pose ControlNet is incompatible with the selected base model: "
                            f"ControlNet cross_attention_dim={control_dim}, text encoder hidden_size={text_dim}. "
                            "For Stable Diffusion 1.5, use FACE_POSE_CONTROLNET_SUBFOLDER=diffusion_sd15."
                        )
                loaded = loaded.to("cuda" if use_cuda else "cpu")
                if hasattr(loaded, "safety_checker"):
                    loaded.safety_checker = None
                if use_cuda and dtype == torch.float16 and getattr(loaded, "vae", None) is not None:
                    if hasattr(loaded, "upcast_vae"):
                         loaded.upcast_vae()
                    else:
                        loaded.vae.to(dtype=torch.float32)
                        _orig_decode = loaded.vae.decode
                        _orig_encode = loaded.vae.encode
                        def _decode_fp32(z, *args, **kwargs):
                            return _orig_decode(z.to(dtype=torch.float32) if hasattr(z, "to") else z, *args, **kwargs)
                            def _encode_fp32(x, *args, **kwargs):
                                return _orig_encode(x.to(dtype=torch.float32) if hasattr(x, "to") else x, *args, **kwargs)
                                loaded.vae.decode = _decode_fp32
                                loaded.vae.encode = _encode_fp32
                if not use_cuda:
                    loaded.enable_attention_slicing("max")
                try:
                    loaded.enable_vae_slicing()
                except Exception:
                    pass
                loaded._private_face_ip_adapter_loaded = False
                loaded._private_face_lora_loaded = False
                loaded._private_face_lora_profile_id = None
                loaded._private_face_lora_weight = None
                loaded._private_body_lora_loaded = False
                if mode == "pose_img2img" and _truthy(os.environ.get("FACE_IDENTITY_IP_ADAPTER_ENABLED", "true")):
                    try:
                        loaded.load_ip_adapter(
                            os.environ.get("FACE_IDENTITY_IP_ADAPTER_REPO", "h94/IP-Adapter").strip() or "h94/IP-Adapter",
                            subfolder="models",
                            weight_name=os.environ.get("FACE_IDENTITY_IP_ADAPTER_FILE", "ip-adapter-full-face_sd15.bin").strip() or "ip-adapter-full-face_sd15.bin",
                        )
                        adapter_scale = float(os.environ.get("FACE_IDENTITY_IP_ADAPTER_SCALE", "0.75"))
                        loaded.set_ip_adapter_scale(max(0.0, min(1.0, adapter_scale)))
                        loaded._private_face_ip_adapter_loaded = True
                    except Exception as adapter_exc:
                        app.logger.warning(
                            "Face IP-Adapter could not be loaded; ControlNet and the source image will still condition pose generation: %s",
                            str(adapter_exc)[:300],
                        )
                pipe = loaded
                pipeline_mode = mode
                pipeline_device = device
                pipeline_family = family
                pipeline_profile_key = requested_profile_key
                model_error = None
            except Exception as exc:
                model_error = str(exc)
                raise

        identity_lora_id = profile_id if profile_id and training_mode == TRAINING_MODE_LORA else None
        requested_loras = (identity_lora_id, bool(use_global_body_model), family)
        if active_lora != requested_loras:
            if active_lora is not None:
                pipe.unload_lora_weights()
            adapter_names = []
            adapter_weights = []
            if identity_lora_id:
                identity_path = model_path(identity_lora_id)
                if not profile_ready_for_backend(identity_lora_id, "local") or not (
                    (identity_path / "pytorch_lora_weights.safetensors").is_file()
                    or (identity_path / "pytorch_lora_weights.bin").is_file()
                ):
                    raise ValueError(
                        "This face profile has no locally trained SD 1.5 LoRA. Train it locally or use a compatible remote worker."
                    )
                pipe.load_lora_weights(str(identity_path), adapter_name="face_identity")
                adapter_names.append("face_identity")
                adapter_weights.append(1.0)
            if use_global_body_model:
                body_path = model_path(GLOBAL_BODY_PROFILE_ID)
                if not profile_ready_for_backend(GLOBAL_BODY_PROFILE_ID, "local") or not body_path.is_dir():
                    raise ValueError(
                        "The optional shared body LoRA is unavailable on this device. "
                        "Retry without it to use the base model's normal anatomy."
                    )
                pipe.load_lora_weights(str(body_path), adapter_name="global_body")
                adapter_names.append("global_body")
                adapter_weights.append(0.75)
            if adapter_names:
                pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
            active_lora = requested_loras

        pipe._private_face_lora_loaded = bool(identity_lora_id)
        pipe._private_face_lora_profile_id = identity_lora_id
        pipe._private_face_lora_weight = 1.0 if identity_lora_id else None
        pipe._private_body_lora_loaded = bool(use_global_body_model)
        return pipe


@app.post("/api/generation-prompt-preview")
def api_generation_prompt_preview():
    """Return the exact image prompt pair that generation will submit."""
    payload = request.get_json(silent=True) or {}
    try:
        prompt = _clean_generation_text(payload.get("prompt"), "Prompt")
        negative_prompt = _clean_generation_text(payload.get("negative_prompt"), "Negative prompt")
        model_family = resolve_model_family(payload.get("model_family") or "sd15")
        preset = validate_image_preset(payload.get("image_preset") or "standard")
        has_reference = bool(payload.get("has_reference_image"))
        structured_prompt = build_structured_prompt(
            prompt, payload, has_reference_image=has_reference,
            has_trained_identity=bool(payload.get("face_profile_id")),
        )
        if model_family == "flux2_klein":
            # FLUX.2 Klein receives the original prompt plus only explicit user-selected controls.
            final_prompt, final_negative = structured_prompt, ""
        else:
            final_prompt, final_negative = build_generation_prompts(
                structured_prompt, negative_prompt, preset, has_reference_image=has_reference
            )
        return jsonify(
            prompt=final_prompt, negative_prompt=final_negative,
            original_prompt=prompt, structured_prompt=structured_prompt, prompt_changed=(final_prompt != prompt),
        )
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.post("/generate")
def generate():
    try:
        prompt = _clean_generation_text(request.form.get("prompt"), "Prompt")
        original_prompt = _clean_generation_text(request.form.get("original_prompt") or prompt, "Original prompt")
        negative_prompt = _clean_generation_text(request.form.get("negative_prompt"), "Negative prompt")
        model_family = resolve_model_family(request.form.get("model_family") or "sd15")
        profile_id = validate_profile_id(request.form.get("face_profile_id")) if request.form.get("face_profile_id") else None
        body_profile_id = (request.form.get("body_profile_id") or "").strip() or None
        posture_image = request.files.get("posture_image") or (request.form.get("posture_image") or "").strip() or None
        pose_control = (request.form.get("pose_control") or "").strip() or None
        non_human_material_only = (request.form.get("non_human_material_only") or "").strip().lower() in {"1", "true", "yes", "on"}
        pipeline_ctx = pipeline_orchestration.prepare_generation_context(prompt=prompt, face_profile_id=profile_id, body_profile_id=body_profile_id, posture_image=posture_image, pose_control=pose_control, non_human_material_only=non_human_material_only)
        prompt = pipeline_ctx["prompt"]
        strength = float(request.form.get("strength", "0.45"))
        steps = resolve_image_inference_steps(request.form.get("steps"), model_family)
        title = _clean_prompt(request.form.get("title"), "Title", 160)
        aspect_ratio = (request.form.get("aspect_ratio") or "portrait").strip().lower()
        image_preset = validate_image_preset(request.form.get("image_preset") or "standard")
        generation_profile = (request.form.get("generation_profile") or "custom").strip().lower()
        if generation_profile not in {"preserve_reference", "photorealistic", "custom"}:
            raise ValueError("Choose Preserve reference, Photorealistic, or Custom generation.")
        output_resolution, output_max_edge = _parse_output_resolution(request.form.get("output_resolution"))
        if generation_profile == "photorealistic":
            image_preset = "photorealistic"
        width, height = resolve_image_dimensions(aspect_ratio, model_family)
        backend = _resolve_compute_backend(request.form, generation=True)
        seed = resolve_generation_seed(request.form.get("seed"))
        use_global_body_model = _truthy(request.form.get("use_global_body_model"))
        upscale_options = resolve_upscale_options(
            request.form.get("ai_upscale"), request.form.get("upscale_steps") or 20
        )
        ai_upscale = upscale_options["enabled"]
        face_restore_options = resolve_face_restoration_options(
            request.form.get("face_restore"), request.form.get("face_restore_weight") or 0.5
        )
        face_restore_enabled = face_restore_options["enabled"]
        face_angle = (request.form.get("face_angle") or "").strip().lower()
        face_expression = (request.form.get("face_expression") or "").strip().lower()
        angle_prompts = {
            "": "", "front": "front-facing view, face looking toward the camera",
            "three_quarter_left": "three-quarter view turned about 45 degrees to the subject's left",
            "three_quarter_right": "three-quarter view turned about 45 degrees to the subject's right",
            "left_profile": "left-facing side profile, approximately 90-degree head turn",
            "right_profile": "right-facing side profile, approximately 90-degree head turn",
        }
        expression_prompts = {
            "": "", "neutral": "natural neutral facial expression",
            "smile": "gentle natural smile",
            "laugh": "natural genuine laughing expression",
            "serious": "serious composed facial expression",
            "surprised": "mild natural surprised expression",
        }
        if face_angle not in angle_prompts or face_expression not in expression_prompts:
            raise ValueError("Choose a supported face angle and expression.")
        task_id = (request.form.get("task_id") or "").strip().lower()
        if not re.fullmatch(r"[a-f0-9]{32}", task_id):
            raise ValueError("Invalid generation task ID. Refresh the page and retry.")
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc) or "Invalid generation settings."), 400
    if not prompt.strip():
        return jsonify(error="Enter a prompt describing the image you want."), 400
    if model_family == "flux2_klein":
        if negative_prompt.strip():
            return jsonify(error="FLUX.2 Klein 4B distilled does not accept a negative prompt. Clear it or select SD 1.5 / SDXL."), 400
    elif not 0.2 <= strength <= 0.95:
        return jsonify(error="Reference strength must be 0.20–0.95."), 400
    profile = get_profile(profile_id) if profile_id else None
    if profile_id and not profile:
        return jsonify(error="Face profile not found."), 404
    if profile_id and model_family == "sd15":
        try:
            # Training uses this exact profile token in every caption. Add it at
            # inference too; without it, the adapter's identity concept is not activated.
            prompt = ensure_face_identity_trigger(prompt, profile["token"])
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
    if profile_id and not supports_face_lora(model_family):
        return jsonify(
            error="This face profile has an SD 1.5 LoRA and cannot be loaded by the selected model family. "
                  "Choose Stable Diffusion 1.5 to use this trained identity, or continue with the selected base model without it."
        ), 400
    if (face_angle or face_expression) and not profile_id:
        return jsonify(error="Select a face profile before using the face-angle or expression controls."), 400
    if model_family == "flux2_klein" and backend == "cpu":
        return jsonify(error="FLUX.2 Klein requires a CUDA GPU. Enable GPU acceleration and select a local or remote GPU worker."), 400
    if ai_upscale and backend == "cpu":
        return jsonify(error="AI x4 upscaling requires a CUDA GPU. Select a local or remote GPU worker, or disable AI upscaling."), 400
    if face_angle:
        prompt += ", head angle: " + angle_prompts[face_angle]
    if face_expression:
        prompt += ", facial expression: " + expression_prompts[face_expression]
    body_model_fallback = False
    upsampled_prompt = ""
    if model_family == "flux2_klein" and use_global_body_model:
        use_global_body_model = False
        body_model_fallback = True
    if use_global_body_model:
        if model_family != "sd15":
            use_global_body_model = False
            body_model_fallback = True
        else:
            try:
                ensure_global_body_profile()
                body_backend = "runpod" if backend in {"runpod", "cloud_gpu"} else "local"
                if not profile_ready_for_backend(GLOBAL_BODY_PROFILE_ID, body_backend):
                    use_global_body_model = False
                    body_model_fallback = True
                elif backend not in {"runpod", "cloud_gpu"}:
                    prompt = f"{GLOBAL_BODY_PROFILE_TOKEN}, {prompt}"
            except (RuntimeError, ValueError):
                # The shared body adapter is optional. Keep generation available
                # using the base model's normal anatomy rather than failing.
                use_global_body_model = False
                body_model_fallback = True

    image_file = request.files.get("image")
    try:
        init_image = None
        if image_file and image_file.filename:
            with Image.open(image_file.stream) as source:
                init_image = ImageOps.exif_transpose(source).convert("RGB")
                init_image.load()
            if model_family != "flux2_klein":
                init_image = ImageOps.fit(init_image, (width, height), method=Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="Use a valid PNG, JPG or WEBP reference image."), 400
    # Infer img2img strength from the user's original request; never expose a manual slider.
    strength = infer_reference_strength(original_prompt, has_reference_image=init_image is not None)
    prompt_is_final = _truthy(request.form.get("prompt_is_final"))
    if not prompt_is_final:
        structured_prompt = build_structured_prompt(
            prompt, request.form, has_reference_image=init_image is not None,
            has_trained_identity=bool(profile_id),
        )
        if model_family == "flux2_klein":
            prompt, negative_prompt = structured_prompt, ""
        else:
            prompt, negative_prompt = build_generation_prompts(
                structured_prompt, negative_prompt, image_preset,
                has_reference_image=init_image is not None,
            )
        prompt_is_final = True
    else:
        # The preview request may not have included the selected profile in older
        # clients. Re-apply the same policy from the original user prompt here.
        guidance = build_instruction_guidance(
            original_prompt,
            has_reference_image=init_image is not None,
            has_trained_identity=bool(profile_id),
        )
        if guidance and guidance not in prompt:
            prompt = prompt + " " + guidance

    _set_generation_progress(
        task_id, asset_type="image", backend=backend, status="running", progress=1,
        current_step=0, total_steps=steps, stage="starting", message="Preparing your image request…",
    )
    if not generation_lock.acquire(blocking=False):
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="failed", progress=0,
            total_steps=steps, stage="busy", message="Another generation is already running.",
        )
        return jsonify(error="Another generation is running. Please wait."), 429
    upscale_warning = ""
    face_restore_warning = ""
    face_restore_status = "not_requested"
    quality_report = None
    flux_prompt_token_count = None
    identity_conditioning = None
    try:
        if backend == "cloud_gpu":
            if profile_id and not profile.get("runpod_model_ready"):
                return jsonify(error="This face profile has no cloud-trained model. Train it using the cloud GPU first."), 400
            _set_generation_progress(
                task_id, asset_type="image", backend="cloud_gpu", status="running", progress=2,
                total_steps=steps, stage="connecting", message="Connecting to cloud GPU worker…",
            )
            data = {
                "prompt": prompt, "negative_prompt": negative_prompt,
                "steps": str(steps), "strength": str(strength), "seed": str(seed),
                "use_global_body_model": "true" if use_global_body_model else "false",
                "task_id": task_id, "aspect_ratio": aspect_ratio, "image_preset": image_preset,
                "prompt_is_final": "true", "model_family": model_family,
                "ai_upscale": "true" if ai_upscale else "false",
                "upscale_steps": str(upscale_options["steps"]),
                "face_restore": "true" if face_restore_enabled else "false",
                "face_restore_weight": str(face_restore_options["weight"]),
            }
            if profile_id:
                data["face_profile_id"] = profile_id
            files = None
            if init_image is not None:
                buffer = io.BytesIO()
                init_image.save(buffer, format="PNG")
                buffer.seek(0)
                files = {"image": ("reference.png", buffer, "image/png")}
            try:
                response = cloud_worker_generate_image_async(
                    data=data, files=files, task_id=task_id
                )
            except RuntimeError as exc:
                _set_generation_progress(
                    task_id, asset_type="image", backend="cloud_gpu", status="failed", progress=0,
                    total_steps=steps, stage="failed", message=str(exc),
                )
                return jsonify(error=str(exc)), 502
            _set_generation_progress(
                task_id, asset_type="image", backend="cloud_gpu", status="running", progress=96,
                total_steps=steps, stage="saving", message="Cloud GPU generation finished; saving image to the library…",
            )
            upscale_warning = response.headers.get("X-Upscale-Warning", "")
            face_restore_warning = response.headers.get("X-Face-Restoration-Warning", "")
            face_restore_status = response.headers.get("X-Face-Restoration-Status", "not_requested")
            try:
                identity_conditioning = json.loads(response.headers.get("X-Identity-Conditioning", "null"))
            except (TypeError, ValueError):
                identity_conditioning = None
            filename = f"{uuid.uuid4().hex}.png"
            output_path = OUTPUT_DIR / filename
            output_path.write_bytes(response.content)
            try:
                _resize_image_file(output_path, output_max_edge)
            except Exception as exc:
                output_path.unlink(missing_ok=True)
                return jsonify(error=f"Could not resize image to the selected output resolution: {exc}"), 500
            try:
                with Image.open(output_path) as saved_image:
                    output_width, output_height = saved_image.size
                    quality_report = assess_image_quality(saved_image).to_dict()
                    if profile:
                        quality_report["face_geometry"] = assess_face_geometry(saved_image)
                        quality_report["identity_similarity"] = _evaluate_profile_identity(profile["id"], saved_image)
                    quality_report["scene_integrity"] = evaluate_scene_integrity(
                        prompt=original_prompt,
                        generated_image=saved_image,
                        reference_image=init_image,
                        has_trained_identity=bool(profile),
                    )
            except Exception as quality_exc:
                app.logger.warning("Cloud generated-image quality assessment unavailable: %s", quality_exc)
                output_width, output_height = width, height
                quality_report = {"status": "not_assessed", "reasons": [str(quality_exc)[:240]]}
            try:
                prompt_token_count = None
                try:
                    prompt_token_count = json.loads(response.headers.get("X-Prompt-Token-Count", "null"))
                except (TypeError, ValueError):
                    pass
                generation_mode = "img2img" if init_image is not None else "txt2img"
                generation_metadata = _generation_metadata(
                    model_family=model_family, backend="cloud_gpu", seed=seed, steps=steps,
                    width=width, height=height, output_width=output_width, output_height=output_height,
                    aspect_ratio=aspect_ratio, generation_mode=generation_mode, strength=strength,
                    ai_upscale=ai_upscale, upscale_options=upscale_options,
                    upscale_warning=upscale_warning, quality_report=quality_report,
                    prompt_token_count=prompt_token_count, profile=profile,
                    identity_conditioning=identity_conditioning,
                    face_restore_options=face_restore_options, face_restore_warning=face_restore_warning,
                    face_restore_status=face_restore_status,
                )
                asset = _persist_generated_asset(
                    "image", filename, title=title, prompt=prompt, negative_prompt=negative_prompt,
                    original_prompt=original_prompt, upsampled_prompt=upsampled_prompt,
                    model_family=model_family, profile=profile, backend="cloud_gpu",
                    generation_mode=generation_mode, generation_metadata=generation_metadata,
                )
            except RuntimeError as exc:
                _set_generation_progress(
                    task_id, asset_type="image", backend="cloud_gpu", status="failed", progress=96,
                    total_steps=steps, stage="failed", message=str(exc),
                )
                return jsonify(error=str(exc)), 503
            _set_generation_progress(
                task_id, asset_type="image", backend="cloud_gpu", status="completed", progress=100,
                current_step=steps, total_steps=steps, stage="completed",
                message="Image saved to the library." + (" The optional body adapter was unavailable, so base-model anatomy was used." if body_model_fallback else "") + ((" " + upscale_warning) if upscale_warning else "") + ((" " + face_restore_warning) if face_restore_warning else ""),
            )
            return jsonify(
                status="completed", task_id=task_id, image_url=f"/assets/{asset['id']}/content", filename=filename,
                asset_id=asset["id"], title=asset["title"],
                mode="img2img" if init_image is not None else "txt2img",
                face_profile=profile["name"] if profile else None,
                backend="cloud_gpu", model_family=model_family,
                upsampled_prompt=upsampled_prompt,
                generation_metadata=asset.get("generation_metadata", {}),
                quality_report=quality_report,
                message="Generated on the selected cloud GPU and saved to the database library." + (" The optional body adapter was unavailable, so base-model anatomy was used." if body_model_fallback else "") + ((" " + upscale_warning) if upscale_warning else "") + ((" " + face_restore_warning) if face_restore_warning else ""),
            )

        if profile_id and not profile_ready_for_backend(profile_id, "local"):
            return jsonify(error="This face profile has no locally trained LoRA. Train it using the System GPU or select the cloud GPU."), 400
        try:
            mode = "img2img" if init_image is not None else "txt2img"
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="running", progress=3,
                total_steps=steps, stage="loading_model", message="Loading the image model and selected face…",
            )
            if model_family == "flux2_klein":
                from flux2_engine import generate_flux2_image
                model_source = model_configuration("flux2_klein")["source"]
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="running", progress=5,
                    total_steps=steps, stage="loading_model", message="Loading FLUX.2 Klein 4B…",
                )
                flux_output = generate_flux2_image(
                    prompt, image=init_image, seed=seed,
                    width=width, height=height, source=model_source,
                )
                result = flux_output["image"]
                flux_prompt_token_count = flux_output.get("prompt_token_count")
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="running", progress=95,
                    current_step=steps, total_steps=steps, stage="finalizing",
                    message=f"FLUX.2 inference complete · {flux_output['prompt_token_count']} prompt tokens; finalizing image…",
                )
            else:
                pipeline = _load_cpu_or_gpu_pipeline(
                    mode, profile_id, backend, use_global_body_model=use_global_body_model,
                    model_family=model_family,
                )
                active_training_mode = profile_model_training_mode(profile_id, "local") if profile_id else None
                identity_conditioning = {
                    "face_profile_selected": bool(profile_id),
                    "face_profile_id": profile_id,
                    "training_mode": active_training_mode,
                    "face_adapter_loaded": bool(getattr(pipeline, "_private_face_lora_loaded", False)),
                    "face_adapter_profile_id": getattr(pipeline, "_private_face_lora_profile_id", None),
                    "face_adapter_weight": getattr(pipeline, "_private_face_lora_weight", None),
                    "body_adapter_loaded": bool(getattr(pipeline, "_private_body_lora_loaded", False)),
                    "trigger_token_applied": bool(profile and model_family == "sd15" and profile["token"].casefold() in prompt.casefold()),
                }
                generator_device = "cuda" if backend == "local_gpu" else "cpu"
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="running", progress=5,
                    total_steps=steps, stage="denoising", message="Starting image denoising steps…",
                )
                def on_step_end(active_pipeline, step_index, _timestep, callback_kwargs):
                    scheduler_steps = len(getattr(active_pipeline.scheduler, "timesteps", [])) or steps
                    current = min(step_index + 1, scheduler_steps)
                    percent = min(92, 5 + round(87 * current / max(scheduler_steps, 1)))
                    _set_generation_progress(
                        task_id, asset_type="image", backend=backend, status="running", progress=percent,
                        current_step=current, total_steps=scheduler_steps, stage="denoising",
                        message=f"Generating image · step {current} of {scheduler_steps}",
                    )
                    latents = callback_kwargs.get("latents")
                    if latents is not None and hasattr(latents, "isnan") and (latents.isnan().any() or latents.isinf().any()):
                        callback_kwargs["latents"] = latents.nan_to_num(nan=0.0, posinf=1.0, neginf=-1.0)
                    return callback_kwargs
                if _truthy(request.form.get("prompt_is_final")):
                    effective_prompt, effective_negative_prompt = prompt, negative_prompt
                else:
                    effective_prompt, effective_negative_prompt = build_generation_prompts(
                        prompt, negative_prompt, image_preset, has_reference_image=init_image is not None
                    )
                kwargs = {
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": 7.5,
                    "generator": torch.Generator(device=generator_device).manual_seed(seed),
                }
                if model_family == "sd15":
                    from generation_contracts import encode_sd15_prompt_embeddings
                    encoded_prompt = encode_sd15_prompt_embeddings(
                        pipeline, effective_prompt, effective_negative_prompt or ""
                    )
                    prompt_token_count = {
                        "tokenizer_prompt": encoded_prompt["prompt_token_count"],
                        "tokenizer_negative_prompt": encoded_prompt["negative_prompt_token_count"],
                        "chunks": encoded_prompt["chunk_count"],
                        "max_prompt_tokens": encoded_prompt["max_prompt_tokens"],
                    }
                    if encoded_prompt["prompt_embeds"] is not None:
                        kwargs["prompt_embeds"] = encoded_prompt["prompt_embeds"]
                        kwargs["negative_prompt_embeds"] = encoded_prompt["negative_prompt_embeds"]
                    else:
                        kwargs["prompt"] = effective_prompt
                        kwargs["negative_prompt"] = effective_negative_prompt or None
                else:
                    from generation_contracts import validate_diffusion_prompt_capacity
                    prompt_token_count = validate_diffusion_prompt_capacity(
                        pipeline, effective_prompt, effective_negative_prompt or ""
                    )
                    kwargs["prompt"] = effective_prompt
                    kwargs["negative_prompt"] = effective_negative_prompt or None
                if init_image is not None:
                    kwargs.update(image=init_image, strength=strength)
                result = pipeline(**kwargs, callback_on_step_end=on_step_end).images[0]
            if ai_upscale:
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="running", progress=93,
                    current_step=0, total_steps=upscale_options["steps"], stage="upscaling",
                    message="Running optional AI x4 super-resolution…",
                )
                def on_upscale_step(current, total):
                    percent = min(94, 93 + round(current / max(total, 1)))
                    _set_generation_progress(
                        task_id, asset_type="image", backend=backend, status="running", progress=percent,
                        current_step=current, total_steps=total, stage="upscaling",
                        message=f"AI x4 super-resolution · step {current} of {total}",
                    )
                try:
                    result = upscale_image(
                        result, prompt, negative_prompt=negative_prompt, seed=seed,
                        steps=upscale_options["steps"], progress_callback=on_upscale_step,
                    )
                except Exception as upscale_exc:
                    app.logger.exception("AI upscaling failed; preserving the base generated image")
                    upscale_warning = "AI upscaling failed; the original generated image was saved. " + str(upscale_exc)[:300]
            if face_restore_enabled:
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="running", progress=94,
                    current_step=0, total_steps=1, stage="face_restoration",
                    message="Applying optional face restoration…",
                )
                try:
                    restored = restore_faces(result, weight=face_restore_options["weight"])
                    result = restored["image"]
                    face_restore_status = restored["status"]
                except Exception as restore_exc:
                    app.logger.exception("Face restoration failed; preserving the pre-restoration image")
                    face_restore_status = "failed_fallback"
                    face_restore_warning = "Face restoration failed; the pre-restoration image was saved. " + str(restore_exc)[:300]
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="running", progress=95,
                current_step=steps, total_steps=steps, stage="finalizing", message="Finalizing the generated image…",
            )
        except Exception as exc:
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="failed", progress=0,
                total_steps=steps, stage="failed", message="Image generation failed.",
            )
            message = str(exc)
            if "out of memory" in message.lower() or "memory" in message.lower():
                message = "The selected device ran out of memory. Try fewer steps or switch to another available compute backend."
            return jsonify(error=f"Generation failed: {message}"), 500
        filename = _save_generated_png(result)
        try:
            _resize_image_file(OUTPUT_DIR / filename, output_max_edge)
        except Exception as exc:
            (OUTPUT_DIR / filename).unlink(missing_ok=True)
            return jsonify(error=f"Could not resize image to the selected output resolution: {exc}"), 500
        try:
            with Image.open(OUTPUT_DIR / filename) as saved_image:
                output_width, output_height = saved_image.size
                quality_report = assess_image_quality(saved_image).to_dict()
                if profile:
                    quality_report["face_geometry"] = assess_face_geometry(saved_image)
                    quality_report["identity_similarity"] = _evaluate_profile_identity(profile["id"], saved_image)
                quality_report["scene_integrity"] = evaluate_scene_integrity(
                    prompt=original_prompt,
                    generated_image=saved_image,
                    reference_image=init_image,
                    has_trained_identity=bool(profile),
                )
        except Exception as quality_exc:
            app.logger.warning("Generated-image quality assessment was unavailable: %s", quality_exc)
            output_width, output_height = result.size
            quality_report = {"status": "not_assessed", "reasons": [str(quality_exc)[:240]]}
        generation_mode = "img2img" if init_image is not None else "txt2img"
        generation_metadata = _generation_metadata(
            model_family=model_family, backend=backend, seed=seed, steps=steps,
            width=width, height=height, output_width=output_width, output_height=output_height,
            aspect_ratio=aspect_ratio, generation_mode=generation_mode, strength=strength,
            ai_upscale=ai_upscale, upscale_options=upscale_options,
            upscale_warning=upscale_warning, quality_report=quality_report,
            prompt_token_count=flux_prompt_token_count or prompt_token_count, profile=profile,
            identity_conditioning=identity_conditioning,
            face_restore_options=face_restore_options, face_restore_warning=face_restore_warning,
            face_restore_status=face_restore_status,
        )
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="running", progress=97,
            current_step=steps, total_steps=steps, stage="saving", message="Saving image bytes and generation details to the database…",
        )
        try:
            asset = _persist_generated_asset(
                "image", filename, title=title, prompt=prompt, negative_prompt=negative_prompt,
                original_prompt=original_prompt, upsampled_prompt=upsampled_prompt,
                model_family=model_family, profile=profile, backend=backend,
                generation_mode=generation_mode, generation_metadata=generation_metadata,
            )
        except RuntimeError as exc:
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="failed", progress=96,
                total_steps=steps, stage="failed", message="The image could not be saved to the database.",
            )
            return jsonify(error=str(exc)), 503
        if backend == "local_gpu":
            message = "Generated locally on the System GPU and saved to the database library."
        else:
            message = "Generated locally on this computer's CPU and saved to the database library."
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="completed", progress=100,
            current_step=steps, total_steps=steps, stage="completed",
            message="Image saved to the library." + (" The optional body adapter was unavailable, so base-model anatomy was used." if body_model_fallback else "") + ((" " + upscale_warning) if upscale_warning else "") + ((" " + face_restore_warning) if face_restore_warning else ""),
        )
        return jsonify(
            status="completed", task_id=task_id, image_url=f"/assets/{asset['id']}/content", filename=filename,
            asset_id=asset["id"], title=asset["title"],
            mode="img2img" if init_image is not None else "txt2img",
            face_profile=profile["name"] if profile else None,
            backend=backend, model_family=model_family,
            original_prompt=original_prompt, upsampled_prompt=upsampled_prompt,
            generation_metadata=asset.get("generation_metadata", {}),
            quality_report=quality_report, seed=seed,
            message=message + (" The optional body adapter was unavailable, so base-model anatomy was used." if body_model_fallback else "") + ((" " + upscale_warning) if upscale_warning else "") + ((" " + face_restore_warning) if face_restore_warning else ""),
        )
    finally:
        generation_lock.release()




def _release_cached_generation_pipelines_for_inpainting():
    """Free the regular generation/video pipelines before loading the larger 9-channel inpaint model."""
    global pipe, pipeline_mode, pipeline_device, pipeline_family, active_lora, video_pipe, active_video_lora
    with model_lock:
        pipe = None
        pipeline_mode = None
        pipeline_device = None
        pipeline_family = None
        active_lora = None
        video_pipe = None
        active_video_lora = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@app.post("/api/assets/<asset_id>/regional-inpaint")
def api_regional_inpaint(asset_id):
    if not re.fullmatch(r"[a-f0-9]{32}", asset_id or ""):
        return jsonify(error="Invalid source image ID."), 400
    try:
        source_asset = get_asset(asset_id, include_content=True)
    except Exception:
        app.logger.exception("Could not load source asset for regional inpainting")
        return jsonify(error="Could not read the source image from the library."), 503
    if not source_asset or source_asset.get("asset_type") != "image":
        return jsonify(error="The selected source image was not found in the image library."), 404
    try:
        family = resolve_model_family(source_asset.get("model_family") or "sd15")
    except ValueError:
        return jsonify(error="The source image uses an unsupported model family."), 400
    if family != "sd15":
        return jsonify(error="Regional repair is currently available for Stable Diffusion 1.5 images only."), 400

    try:
        prompt = _clean_generation_text(request.form.get("prompt"), "Repair instruction")
        negative_prompt = _clean_generation_text(request.form.get("negative_prompt"), "Negative repair instruction")
        if not prompt.strip():
            raise ValueError("Describe what should replace the painted area.")
        if len(prompt) > 1200 or len(negative_prompt) > 1200:
            raise ValueError("Repair and negative-repair instructions must be 1,200 characters or fewer.")
        seed = resolve_generation_seed(request.form.get("seed"))
        steps = int(request.form.get("steps", "24"))
        strength = float(request.form.get("strength", "0.88"))
        backend = _resolve_compute_backend(request.form)
        title = _clean_prompt(
            request.form.get("title") or ("Regional repair · " + (source_asset.get("title") or "image")),
            "Title", 160,
        )
        task_id = (request.form.get("task_id") or uuid.uuid4().hex).strip().lower()
        if not re.fullmatch(r"[a-f0-9]{32}", task_id):
            raise ValueError("Invalid regional repair task ID. Refresh the page and retry.")
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc) or "Invalid regional repair settings."), 400
    if backend not in {"local_gpu", "cloud_gpu"}:
        return jsonify(error="Regional inpainting requires a CUDA System GPU or connected cloud GPU. CPU repair is disabled because it is very slow."), 400
    if not 8 <= steps <= 40:
        return jsonify(error="Regional repair steps must be between 8 and 40."), 400
    if not 0.55 <= strength <= 1.0:
        return jsonify(error="Regional repair strength must be between 0.55 and 1.00."), 400

    profile_id = source_asset.get("profile_id")
    profile = get_profile(profile_id) if profile_id else None
    if profile_id and not profile:
        return jsonify(error="The face profile linked to this source image is no longer available. Repair stopped to avoid losing identity conditioning."), 409
    if profile_id:
        profile_backend = "runpod" if backend == "cloud_gpu" else "local"
        if not profile_ready_for_backend(profile_id, profile_backend):
            return jsonify(error="The source image's face LoRA is not trained on the selected GPU. Use the matching backend or retrain/sync this profile first."), 409

    source_bytes = source_asset.get("media_data")
    if not isinstance(source_bytes, (bytes, bytearray, memoryview)) or not source_bytes:
        return jsonify(error="The saved source image has no readable media bytes; the original was not changed."), 409

    mask_file = request.files.get("mask_image")
    if not mask_file or not mask_file.filename:
        return jsonify(error="Paint the area you want to repair before submitting."), 400
    try:
        mask_bytes = mask_file.stream.read(8 * 1024 * 1024 + 1)
        if len(mask_bytes) > 8 * 1024 * 1024:
            raise ValueError("Repair mask must be 8 MB or smaller.")
        with Image.open(io.BytesIO(source_bytes)) as opened_source:
            source_image = ImageOps.exif_transpose(opened_source).convert("RGB")
            source_image.load()
        with Image.open(io.BytesIO(mask_bytes)) as opened_mask:
            mask_image = ImageOps.exif_transpose(opened_mask).convert("L")
            mask_image.load()
        _binary_mask, mask_bbox, mask_coverage = normalize_edit_mask(source_image, mask_image)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        return jsonify(error=str(exc) or "Source image or repair mask is invalid."), 400

    _set_generation_progress(
        task_id, asset_type="image", backend=backend, status="running", progress=1,
        current_step=0, total_steps=steps, stage="starting", message="Preparing regional repair…",
    )
    if not generation_lock.acquire(blocking=False):
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="failed", progress=0,
            total_steps=steps, stage="busy", message="Another image or video generation is running.",
        )
        return jsonify(error="Another image or video generation is running. Try the repair again when it finishes."), 429
    output_filename = None
    try:
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="running", progress=3,
            current_step=0, total_steps=steps, stage="loading_inpaint_model",
            message="Loading the dedicated inpainting checkpoint…",
        )
        def on_inpaint_step(current, total):
            percent = min(92, 5 + round(87 * current / max(total, 1)))
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="running", progress=percent,
                current_step=current, total_steps=total, stage="inpainting",
                message=f"Repairing selected area · step {current} of {total}",
            )
        inpaint_metadata = {
            "model_id": (
                (os.environ.get("INPAINT_MODEL_PATH") or "").strip()
                or (os.environ.get("INPAINT_MODEL_ID") or "stable-diffusion-v1-5/stable-diffusion-inpainting").strip()
            ),
            "seed": seed,
            "steps": steps,
            "strength": round(strength, 3),
            "mask_coverage": mask_coverage,
            "mask_bbox": list(mask_bbox),
            "identity_lora_applied": bool(profile_id),
            "parent_asset_id": asset_id,
            "backend": backend,
        }
        if backend == "cloud_gpu":
            source_buffer = io.BytesIO()
            source_image.save(source_buffer, format="PNG")
            source_buffer.seek(0)
            mask_buffer = io.BytesIO()
            mask_image.save(mask_buffer, format="PNG")
            mask_buffer.seek(0)
            data = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "steps": str(steps),
                "strength": str(strength),
                "seed": str(seed),
                "face_profile_id": profile_id or "",
                "task_id": task_id,
            }
            files = {
                "source_image": ("source.png", source_buffer, "image/png"),
                "mask_image": ("mask.png", mask_buffer, "image/png"),
            }
            try:
                response = cloud_worker_regional_inpaint_async(
                    data=data,
                    files=files,
                    task_id=task_id,
                    progress_callback=lambda current, total, message: _set_generation_progress(
                        task_id, asset_type="image", backend=backend, status="running",
                        progress=min(92, 5 + round(87 * current / max(total, 1))),
                        current_step=current, total_steps=total, stage="inpainting", message=message,
                    ),
                )
            except RuntimeError as exc:
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="failed", progress=0,
                    total_steps=steps, stage="failed", message="Cloud regional inpainting failed.",
                )
                return jsonify(error=str(exc)), 502
            with Image.open(io.BytesIO(response.content)) as opened_result:
                result = opened_result.convert("RGB")
                result.load()
            if result.size != source_image.size:
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="failed", progress=0,
                    total_steps=steps, stage="failed", message="Cloud inpainting returned unexpected dimensions.",
                )
                return jsonify(error="Cloud inpainting returned unexpected image dimensions; source image was not replaced."), 502
            try:
                worker_metadata = json.loads(response.headers.get("X-Inpaint-Metadata", "{}"))
                if isinstance(worker_metadata, dict):
                    inpaint_metadata.update(worker_metadata)
            except (TypeError, ValueError):
                app.logger.warning("Cloud inpaint worker returned invalid optional metadata; using app-side request metadata.")
        else:
            if not torch.cuda.is_available():
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="failed", progress=0,
                    total_steps=steps, stage="failed", message="System CUDA became unavailable before inpainting.",
                )
                return jsonify(error="System GPU was selected but CUDA is unavailable to this Python environment."), 400
            _release_cached_generation_pipelines_for_inpainting()
            try:
                result, run_metadata = run_sd15_regional_inpainting(
                    source_image,
                    mask_image,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    identity_lora_path=model_path(profile_id) if profile_id else None,
                    seed=seed,
                    steps=steps,
                    strength=strength,
                    device="cuda",
                    progress_callback=on_inpaint_step,
                )
                inpaint_metadata.update(run_metadata)
            except Exception as exc:
                app.logger.exception("Regional inpainting failed; original source asset remains unchanged")
                _set_generation_progress(
                    task_id, asset_type="image", backend=backend, status="failed", progress=0,
                    total_steps=steps, stage="failed", message="Local regional inpainting failed.",
                )
                return jsonify(error="Regional repair failed: " + str(exc)[:700]), 500

        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="running", progress=94,
            current_step=steps, total_steps=steps, stage="validating",
            message="Checking the repaired image and preserving the original…",
        )
        if result.size != source_image.size:
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="failed", progress=0,
                total_steps=steps, stage="failed", message="Regional repair returned unexpected dimensions.",
            )
            return jsonify(error="Regional repair did not preserve the source canvas size."), 500
        quality_report = assess_image_quality(result).to_dict()
        if profile:
            quality_report["face_geometry"] = assess_face_geometry(result)
            quality_report["identity_similarity"] = _evaluate_profile_identity(profile["id"], result)
        quality_report["scene_integrity"] = evaluate_scene_integrity(
            prompt=prompt,
            generated_image=result,
            reference_image=source_image,
            has_trained_identity=bool(profile_id),
        )
        quality_report["regional_inpainting"] = inpaint_metadata
        generation_metadata = {
            "schema_version": 1,
            "model": {
                "family": "sd15",
                "model_id": inpaint_metadata.get("model_id"),
            },
            "compute": {"backend": backend},
            "generation_mode": "regional_inpaint",
            "identity_profile_id": profile_id,
            "parent_asset_id": asset_id,
            "regional_inpainting": inpaint_metadata,
            "quality": quality_report,
        }
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="running", progress=97,
            current_step=steps, total_steps=steps, stage="saving",
            message="Saving the repaired image as a new library asset…",
        )
        output_filename = _save_generated_png(result)
        try:
            saved = _persist_generated_asset(
                "image",
                output_filename,
                title=title,
                prompt=prompt,
                negative_prompt=negative_prompt,
                original_prompt=source_asset.get("original_prompt") or source_asset.get("prompt") or "",
                upsampled_prompt="",
                model_family="sd15",
                profile=profile,
                backend=backend,
                generation_mode="regional_inpaint",
                generation_metadata=generation_metadata,
            )
        except RuntimeError as exc:
            (OUTPUT_DIR / output_filename).unlink(missing_ok=True)
            _set_generation_progress(
                task_id, asset_type="image", backend=backend, status="failed", progress=0,
                total_steps=steps, stage="failed", message="The repaired image could not be saved to the library.",
            )
            return jsonify(error=str(exc)), 503

        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="completed", progress=100,
            current_step=steps, total_steps=steps, stage="completed",
            message="Regional repair saved as a new library image.",
        )
        return jsonify(
            status="completed",
            task_id=task_id,
            asset_id=saved["id"],
            parent_asset_id=asset_id,
            title=saved["title"],
            image_url=f"/assets/{saved['id']}/content",
            model_family="sd15",
            backend=backend,
            quality_report=quality_report,
            regional_inpainting=inpaint_metadata,
            message="Regional repair saved as a new image. Pixels outside the expanded repair mask were preserved from the source.",
        )
    except Exception as exc:
        app.logger.exception("Regional inpainting request failed")
        _set_generation_progress(
            task_id, asset_type="image", backend=backend, status="failed", progress=0,
            total_steps=steps, stage="failed", message="Regional repair failed.",
        )
        if output_filename:
            (OUTPUT_DIR / output_filename).unlink(missing_ok=True)
        return jsonify(error="Regional repair failed: " + str(exc)[:700]), 500
    finally:
        generation_lock.release()




def _run_async_regional_inpaint_job(task_id, asset_id, form_data, mask_data):
    """Execute the existing repair route off-request and retain its JSON result."""
    with REGIONAL_INPAINT_JOBS_LOCK:
        job = REGIONAL_INPAINT_JOBS.get(task_id)
        if not job:
            return
        job["status"] = "running"
    try:
        while True:
            payload = dict(form_data)
            filename, content, content_type = mask_data
            payload["mask_image"] = (io.BytesIO(content), filename, content_type)
            with app.test_request_context(
                f"/api/assets/{asset_id}/regional-inpaint",
                method="POST",
                data=payload,
            ):
                response = app.make_response(api_regional_inpaint(asset_id))
                response.direct_passthrough = False
                status_code = response.status_code
                body = response.get_data()
            try:
                result = json.loads(body.decode("utf-8", errors="replace"))
            except (ValueError, AttributeError):
                result = {"error": "Regional repair returned an unreadable response."}
            if status_code == 429 and "Another image or video generation is running" in str(result.get("error") or ""):
                with REGIONAL_INPAINT_JOBS_LOCK:
                    job = REGIONAL_INPAINT_JOBS.get(task_id, {})
                    job["status"] = "queued"
                time.sleep(1.0)
                continue
            with REGIONAL_INPAINT_JOBS_LOCK:
                job = REGIONAL_INPAINT_JOBS.get(task_id, {})
                if 200 <= status_code < 300 and result.get("status") == "completed":
                    job.update(status="completed", result=result, finished_at=time.time())
                else:
                    job.update(
                        status="failed",
                        error=str(result.get("error") or "Regional repair failed.")[:1200],
                        finished_at=time.time(),
                    )
            break
    except Exception as exc:
        app.logger.exception("Background regional inpainting job failed")
        with REGIONAL_INPAINT_JOBS_LOCK:
            job = REGIONAL_INPAINT_JOBS.get(task_id, {})
            job.update(status="failed", error=str(exc)[:1200], finished_at=time.time())


@app.post("/api/assets/<asset_id>/regional-inpaint-async")
def api_regional_inpaint_async(asset_id):
    if not re.fullmatch(r"[a-f0-9]{32}", asset_id or ""):
        return jsonify(error="Invalid source image ID."), 400
    task_id = (request.form.get("task_id") or "").strip().lower()
    if not re.fullmatch(r"[a-f0-9]{32}", task_id):
        return jsonify(error="Invalid regional repair task ID."), 400
    mask_file = request.files.get("mask_image")
    if not mask_file or not mask_file.filename:
        return jsonify(error="Paint the area you want to repair before submitting."), 400
    mask_bytes = mask_file.stream.read(8 * 1024 * 1024 + 1)
    if len(mask_bytes) > 8 * 1024 * 1024:
        return jsonify(error="Repair mask must be 8 MB or smaller."), 400
    form_data = request.form.to_dict(flat=True)
    mask_data = (
        Path(mask_file.filename or "regional-mask.png").name,
        mask_bytes,
        mask_file.mimetype or "image/png",
    )
    with REGIONAL_INPAINT_JOBS_LOCK:
        existing = REGIONAL_INPAINT_JOBS.get(task_id)
        if existing:
            if existing.get("asset_id") != asset_id:
                return jsonify(error="Regional repair task ID is already assigned to another source image."), 409
            return jsonify(task_id=task_id, status=existing.get("status", "queued")), 202
        active_jobs = sum(
            job.get("status") in {"queued", "running"}
            for job in REGIONAL_INPAINT_JOBS.values()
        )
        if active_jobs >= 8:
            return jsonify(error="The regional repair queue is full. Wait for an existing repair to finish."), 429
        if len(REGIONAL_INPAINT_JOBS) >= 40:
            completed = [
                key for key, value in REGIONAL_INPAINT_JOBS.items()
                if value.get("status") in {"completed", "failed"}
            ]
            for key in completed[:20]:
                REGIONAL_INPAINT_JOBS.pop(key, None)
        REGIONAL_INPAINT_JOBS[task_id] = {
            "task_id": task_id,
            "asset_id": asset_id,
            "status": "queued",
            "created_at": time.time(),
            "error": None,
        }
    REGIONAL_INPAINT_POOL.submit(
        _run_async_regional_inpaint_job, task_id, asset_id, form_data, mask_data
    )
    return jsonify(task_id=task_id, status="queued"), 202
@app.post("/api/regional-inpaint/sam2-mask")
def api_regional_inpaint_sam2_mask():
    image_file = request.files.get("image")
    prompt = (request.form.get("prompt") or "").strip() or None
    if image_file is None or not image_file.filename:
        return jsonify(error="Upload an image first."), 400
    with Image.open(io.BytesIO(image_file.read())) as loaded:
        image = ImageOps.exif_transpose(loaded).convert("RGB")
    result = pipeline_orchestration.generate_sam2_auto_mask(image, prompt)
    return jsonify(result), (200 if result.get("ok") else 501)

@app.get("/api/regional-inpaint-jobs/<task_id>")
def api_regional_inpaint_job_status(task_id):
    if not re.fullmatch(r"[a-f0-9]{32}", task_id or ""):
        return jsonify(error="Invalid regional repair task ID."), 400
    with REGIONAL_INPAINT_JOBS_LOCK:
        job = REGIONAL_INPAINT_JOBS.get(task_id)
        if not job:
            return jsonify(error="Regional repair job not found; the app process may have restarted."), 404
        payload = {
            "task_id": task_id,
            "status": job.get("status", "queued"),
            "error": job.get("error"),
            "result": job.get("result"),
        }
    progress = _get_generation_progress(task_id)
    if progress:
        payload["progress"] = progress
    return jsonify(payload)


@app.post("/generate-video")
def generate_video():
    try:
        prompt = _clean_generation_text(request.form.get("prompt"), "Prompt")
        # The user supplies one prompt; temporal-stability constraints stay internal.
        negative_prompt = _clean_generation_text(request.form.get("negative_prompt"), "Negative prompt") or (
            "flicker, temporal jitter, unstable identity, face distortion, warped motion, "
            "duplicate limbs, inconsistent background, blurry frames, compression artifacts, watermark"
        )
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        profile_id = validate_profile_id(request.form.get("face_profile_id")) if request.form.get("face_profile_id") else None
        body_profile_id = (request.form.get("body_profile_id") or "").strip() or None
        posture_image = request.files.get("posture_image") or (request.form.get("posture_image") or "").strip() or None
        pose_control = (request.form.get("pose_control") or "").strip() or None
        non_human_material_only = (request.form.get("non_human_material_only") or "").strip().lower() in {"1", "true", "yes", "on"}
        pipeline_ctx = pipeline_orchestration.prepare_generation_context(prompt=prompt, face_profile_id=profile_id, body_profile_id=body_profile_id, posture_image=posture_image, pose_control=pose_control, non_human_material_only=non_human_material_only)
        prompt = pipeline_ctx["prompt"]
        steps = int(request.form.get("steps", "12"))
        frames = int(request.form.get("frames", "16"))
        title = _clean_prompt(request.form.get("title"), "Title", 160)
        output_resolution, output_max_edge = _parse_output_resolution(request.form.get("output_resolution"))
        backend = _resolve_compute_backend(request.form, generation=True)
        seed = resolve_generation_seed(request.form.get("seed"))
        task_id = (request.form.get("task_id") or "").strip().lower()
        if not re.fullmatch(r"[a-f0-9]{32}", task_id):
            raise ValueError("Invalid generation task ID. Refresh the page and retry.")
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc) or "Invalid video settings."), 400
    if not prompt.strip():
        return jsonify(error="Enter a video prompt."), 400
    if not 5 <= steps <= 20 or frames not in (8, 16, 24):
        return jsonify(error="Choose 5–20 steps and 8, 16, or 24 frames."), 400
    profile = get_profile(profile_id) if profile_id else None
    if profile_id and not profile:
        return jsonify(error="Face profile not found."), 404
    if backend == "cpu":
        return jsonify(error="Video generation requires the connected GHive GPU worker. Start your GHive rental and worker; video generation has no CPU fallback."), 400

    _set_generation_progress(
        task_id, asset_type="video", backend=backend, status="running", progress=1,
        current_step=0, total_steps=steps, stage="starting", message="Preparing your video request…",
    )
    if not generation_lock.acquire(blocking=False):
        _set_generation_progress(
            task_id, asset_type="video", backend=backend, status="failed", progress=0,
            total_steps=steps, stage="busy", message="Another generation is already running.",
        )
        return jsonify(error="Another generation is running. Please wait."), 429
    try:
        if backend == "cloud_gpu":
            if profile_id and not profile.get("runpod_model_ready"):
                return jsonify(error="This face profile has no cloud-trained model. Train it using the cloud GPU first."), 400
            _set_generation_progress(
                task_id, asset_type="video", backend="cloud_gpu", status="running", progress=2,
                total_steps=steps, stage="connecting", message="Connecting to cloud GPU worker…",
            )
            data = {"prompt": prompt, "negative_prompt": negative_prompt, "steps": str(steps), "frames": str(frames), "seed": str(seed), "task_id": task_id}
            if profile_id:
                data["face_profile_id"] = profile_id
            try:
                response = runpod_request(
                    "POST", "/api/remote/generate-video", data=data, timeout=(20, 1200)
                )
            except RuntimeError as exc:
                _set_generation_progress(
                    task_id, asset_type="video", backend="cloud_gpu", status="failed", progress=0,
                    total_steps=steps, stage="failed", message=str(exc),
                )
                return jsonify(error=str(exc)), 502
            _set_generation_progress(
                task_id, asset_type="video", backend="cloud_gpu", status="running", progress=96,
                total_steps=steps, stage="saving", message="Cloud GPU generation finished; saving video to the library…",
            )
            filename = f"{uuid.uuid4().hex}.mp4"
            output_path = VIDEO_OUTPUT_DIR / filename
            output_path.write_bytes(response.content)
            try:
                _resize_video_file(output_path, output_max_edge)
            except Exception as exc:
                output_path.unlink(missing_ok=True)
                return jsonify(error=f"Could not resize video to the selected output resolution: {exc}"), 500
            identity_report = _evaluate_profile_video_identity(profile["id"], output_path) if profile else {"status": "not_assessed"}
            video_quality = {"status": identity_report.get("status", "not_assessed"), "identity_consistency": identity_report, "pipeline_evaluation": pipeline_orchestration.evaluate_video_output(identity_report.get("sampled_frames") or [], non_human_material_only=non_human_material_only)}
            generation_metadata = {
                "schema_version": 1, "model": {"family": "sd15", "model_id": MODEL_ID},
                "video": {"engine": "AnimateDiff", "seed": seed, "steps": steps, "frames": frames, "fps": 8},
                "compute": {"backend": "cloud_gpu"},
                "identity_profile_id": profile.get("id") if profile else None,
                "quality": video_quality,
            }
            try:
                asset = _persist_generated_asset(
                    "video", filename, title=title, prompt=prompt, negative_prompt=negative_prompt,
                    profile=profile, backend="cloud_gpu", generation_mode="animatediff",
                    generation_metadata=generation_metadata,
                )
            except RuntimeError as exc:
                _set_generation_progress(
                    task_id, asset_type="video", backend="cloud_gpu", status="failed", progress=96,
                    total_steps=steps, stage="failed", message=str(exc),
                )
                return jsonify(error=str(exc)), 503
            _set_generation_progress(
                task_id, asset_type="video", backend="cloud_gpu", status="completed", progress=100,
                current_step=steps, total_steps=steps, stage="completed", message="Video saved to the library.",
            )
            return jsonify(
                status="completed", task_id=task_id, video_url=f"/assets/{asset['id']}/content", filename=filename,
                asset_id=asset["id"], title=asset["title"], seed=seed,
                generation_metadata=asset.get("generation_metadata", {}),
                face_profile=profile["name"] if profile else None, backend="cloud_gpu",
                message="Generated on the selected cloud GPU and saved to the database library.",
            )

        if backend != "local_gpu" or not torch.cuda.is_available():
            return jsonify(error="System GPU is not available to this Python environment. Select the cloud GPU."), 400
        if profile_id and not profile_ready_for_backend(profile_id, "local"):
            return jsonify(error="This face profile has no locally trained LoRA. Train it using the System GPU or select the cloud GPU."), 400
        if not (MOTION_DIR / "config.json").is_file():
            return jsonify(error="AnimateDiff motion adapter is missing. Run download_video_model.bat first."), 400
        try:
            from diffusers import AnimateDiffPipeline, MotionAdapter
            from diffusers.utils import export_to_video
            global video_pipe, active_video_lora, video_model_error
            _set_generation_progress(
                task_id, asset_type="video", backend=backend, status="running", progress=3,
                total_steps=steps, stage="loading_model", message="Loading the video model and selected face…",
            )
            with model_lock:
                if video_pipe is None:
                    adapter = MotionAdapter.from_pretrained(str(MOTION_DIR), local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=False)
                    video_pipe = AnimateDiffPipeline.from_pretrained(
                        str(MODEL_DIR), motion_adapter=adapter, local_files_only=True,
                        torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False, low_cpu_mem_usage=False,
                    )
                    video_pipe.enable_vae_slicing()
                    video_pipe.to("cuda")
                    active_video_lora = None
                if active_video_lora != profile_id:
                    if active_video_lora is not None:
                        video_pipe.unload_lora_weights()
                        active_video_lora = None
                    if profile_id:
                        video_pipe.load_lora_weights(str(model_path(profile_id)))
                        active_video_lora = profile_id
            _set_generation_progress(
                task_id, asset_type="video", backend=backend, status="running", progress=5,
                total_steps=steps, stage="denoising", message="Starting video denoising steps…",
            )
            def on_step_end(active_pipeline, step_index, _timestep, callback_kwargs):
                scheduler_steps = len(getattr(active_pipeline.scheduler, "timesteps", [])) or steps
                current = min(step_index + 1, scheduler_steps)
                percent = min(92, 5 + round(87 * current / max(scheduler_steps, 1)))
                _set_generation_progress(
                    task_id, asset_type="video", backend=backend, status="running", progress=percent,
                    current_step=current, total_steps=scheduler_steps, stage="denoising",
                    message=f"Generating video · step {current} of {scheduler_steps} · {frames} frames",
                )
                return callback_kwargs
            from generation_contracts import validate_diffusion_prompt_capacity
            validate_diffusion_prompt_capacity(video_pipe, prompt, negative_prompt)
            generator = torch.Generator(device="cuda").manual_seed(seed)
            result = video_pipe(
                prompt=prompt, negative_prompt=negative_prompt or None,
                num_frames=frames, num_inference_steps=steps,
                guidance_scale=7.0, generator=generator,
                callback_on_step_end=on_step_end,
            )
            _set_generation_progress(
                task_id, asset_type="video", backend=backend, status="running", progress=95,
                current_step=steps, total_steps=steps, stage="encoding", message="Encoding video frames into MP4…",
            )
            filename = f"{uuid.uuid4().hex}.mp4"
            output_path = VIDEO_OUTPUT_DIR / filename
            export_to_video(result.frames[0], str(output_path), fps=8)
            _resize_video_file(output_path, output_max_edge)
        except Exception as exc:
            _set_generation_progress(
                task_id, asset_type="video", backend=backend, status="failed", progress=0,
                total_steps=steps, stage="failed", message="Video generation failed.",
            )
            video_model_error = str(exc)
            message = str(exc)
            if "out of memory" in message.lower():
                message = "The GPU ran out of memory. Try fewer frames or use the cloud GPU."
            return jsonify(error=f"Video generation failed: {message}"), 500
        _set_generation_progress(
            task_id, asset_type="video", backend="local_gpu", status="running", progress=97,
            current_step=steps, total_steps=steps, stage="saving", message="Saving video bytes and generation details to the database…",
        )
        identity_report = _evaluate_profile_video_identity(profile["id"], output_path) if profile else {"status": "not_assessed"}
        video_quality = {"status": identity_report.get("status", "not_assessed"), "identity_consistency": identity_report, "pipeline_evaluation": pipeline_orchestration.evaluate_video_output(identity_report.get("sampled_frames") or [], non_human_material_only=non_human_material_only)}
        generation_metadata = {
            "schema_version": 1, "model": {"family": "sd15", "model_id": MODEL_ID},
            "video": {"engine": "AnimateDiff", "seed": seed, "steps": steps, "frames": frames, "fps": 8},
            "compute": {"backend": "local_gpu"},
            "identity_profile_id": profile.get("id") if profile else None,
            "quality": video_quality,
        }
        try:
            asset = _persist_generated_asset(
                "video", filename, title=title, prompt=prompt, negative_prompt=negative_prompt,
                profile=profile, backend="local_gpu", generation_mode="animatediff",
                generation_metadata=generation_metadata,
            )
        except RuntimeError as exc:
            _set_generation_progress(
                task_id, asset_type="video", backend=backend, status="failed", progress=98,
                total_steps=steps, stage="failed", message="The video could not be saved to the database.",
            )
            return jsonify(error=str(exc)), 503
        _set_generation_progress(
            task_id, asset_type="video", backend=backend, status="completed", progress=100,
            current_step=steps, total_steps=steps, stage="completed", message="Video saved to the library.",
        )
        return jsonify(
            status="completed", task_id=task_id, video_url=f"/assets/{asset['id']}/content", filename=filename,
            asset_id=asset["id"], title=asset["title"], seed=seed,
            generation_metadata=asset.get("generation_metadata", {}),
            face_profile=profile["name"] if profile else None, backend="local_gpu",
            message="Generated locally on the System GPU and saved to the database library.",
        )
    finally:
        generation_lock.release()


@app.get("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=False)


@app.get("/videos/<path:filename>")
def videos(filename):
    return send_from_directory(VIDEO_OUTPUT_DIR, filename, as_attachment=False, mimetype="video/mp4")


if __name__ == "__main__":
    print("\nLocal Private Image AI")
    print("Open http://127.0.0.1:5000 in your browser.")
    print("Only this computer can access the app. Do not change host to 0.0.0.0.")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
