"""Optional identity-consistency scoring with a user-supplied ArcFace-compatible ONNX model.

No biometric model weights are bundled or downloaded. The evaluator compares a
generated face to consented reference images; it is a quality signal, not proof
of identity. Calibrate thresholds on a private benchmark before using scores to
make automated decisions.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

_SESSION = None
_SESSION_KEY = None
_SESSION_LOCK = threading.RLock()
_CANONICAL_5 = None


def _model_path(value=None):
    raw = str(value or os.environ.get("FACE_IDENTITY_ONNX_MODEL") or "").strip()
    return Path(raw).expanduser() if raw else None


def _load_session(model_path):
    global _SESSION, _SESSION_KEY
    path = Path(model_path).resolve()
    if not path.is_file():
        raise RuntimeError("Configured face-identity ONNX model file does not exist.")
    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    with _SESSION_LOCK:
        if _SESSION is not None and _SESSION_KEY == key:
            return _SESSION
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install optional onnxruntime to enable identity similarity scoring.") from exc
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        if not inputs:
            raise RuntimeError("The configured identity model has no ONNX input.")
        shape = inputs[0].shape
        if len(shape) != 4 or shape[-2:] != [112, 112] and tuple(shape[-2:]) != (112, 112):
            raise RuntimeError("Identity model must accept a 112 × 112 face tensor in NCHW format.")
        _SESSION, _SESSION_KEY = session, key
        return session


def _aligned_face(image):
    import cv2
    import numpy as np
    import mediapipe as mp
    from PIL import ImageOps

    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    if rgb.ndim != 3 or min(rgb.shape[:2]) < 64:
        raise ValueError("Reference or generated face image is too small.")
    from pose_validation import _face_mesh_api
    mesh_api = _face_mesh_api(mp)
    if mesh_api is None:
        raise RuntimeError("MediaPipe Face Mesh is unavailable in this environment.")
    with mesh_api.FaceMesh(
        static_image_mode=True, max_num_faces=2, refine_landmarks=False,
        min_detection_confidence=0.55,
    ) as detector:
        result = detector.process(rgb)
    faces = result.multi_face_landmarks or []
    if len(faces) != 1:
        raise ValueError(f"Expected exactly one detectable face; found {len(faces)}.")
    points = faces[0].landmark
    height, width = rgb.shape[:2]
    def point(index):
        return [points[index].x * width, points[index].y * height]
    left_eye = np.mean([point(33), point(133)], axis=0)
    right_eye = np.mean([point(362), point(263)], axis=0)
    source = np.asarray([
        left_eye, right_eye, point(1), point(61), point(291)
    ], dtype=np.float32)
    destination = np.asarray([
        [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041],
    ], dtype=np.float32)
    transform, _ = cv2.estimateAffinePartial2D(source, destination, method=cv2.LMEDS)
    if transform is None:
        raise ValueError("Could not align the detected face for identity comparison.")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.warpAffine(bgr, transform, (112, 112), borderValue=0)


def _embedding(image, session):
    import cv2
    import numpy as np

    aligned = _aligned_face(image)
    blob = cv2.dnn.blobFromImage(
        aligned, scalefactor=1.0 / 127.5, size=(112, 112),
        mean=(127.5, 127.5, 127.5), swapRB=True,
    )
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: blob})
    if not output:
        raise RuntimeError("Identity model returned no embedding.")
    vector = np.asarray(output[0], dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not norm:
        raise RuntimeError("Identity model returned an empty embedding.")
    return vector / norm


def evaluate_identity_similarity(reference_images, generated_image, *, model_path=None, body_reference_images=None, profile=None, face_profile_selected=False, body_profile_selected=False, face_mask=None, body_mask=None, non_human=False, material_only=False, tone_max_delta_e=18.0) -> dict:
    """Compare a generated face to a centroid of at least two consented references."""
    configured = _model_path(model_path)
    if configured is None:
        return {
            "status": "not_configured",
            "reason": "Set FACE_IDENTITY_ONNX_MODEL to a licensed ArcFace-compatible 112 × 112 ONNX model.",
        }
    references = list(reference_images or [])[:20]
    if len(references) < 2:
        return {
            "status": "insufficient_references",
            "reference_count": len(references),
            "reason": "At least two approved reference photos are required for identity comparison.",
        }
    try:
        import numpy as np
        session = _load_session(configured)
        embeddings = []
        rejected = 0
        for image in references:
            try:
                embeddings.append(_embedding(image, session))
            except (ValueError, RuntimeError):
                rejected += 1
        if len(embeddings) < 2:
            return {
                "status": "needs_review",
                "reference_count": len(references),
                "usable_reference_count": len(embeddings),
                "reason": "Fewer than two reference photos contain one alignable face.",
            }
        centroid = np.mean(np.stack(embeddings), axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if not centroid_norm:
            raise RuntimeError("Reference identity embeddings cancel out; review the reference set.")
        centroid = centroid / centroid_norm
        generated = _embedding(generated_image, session)
        similarity = float(np.dot(centroid, generated))
        model_version = (os.environ.get("FACE_IDENTITY_MODEL_VERSION") or "user-supplied").strip()[:80]
        body_refs = list(body_reference_images) if body_reference_images is not None else []
        face_ref_for_tone = generated_image if generated_image is not None else (references[0] if references else None)
        body_ref_for_tone = body_refs[0] if body_refs else None
        tone_matching = evaluate_masked_lab_tone_match(
            face_ref_for_tone,
            body_ref_for_tone,
            face_mask=face_mask,
            body_mask=body_mask,
            profile=profile,
            face_profile_selected=face_profile_selected,
            body_profile_selected=body_profile_selected,
            non_human=non_human,
            material_only=material_only,
            max_delta_e=tone_max_delta_e,
        )
        return {
            "status": "scored",
            "tone_matching": tone_matching,
            "cosine_similarity": round(similarity, 6),
            "reference_count": len(references),
            "usable_reference_count": len(embeddings),
            "rejected_reference_count": rejected,
            "model_version": model_version,
            "threshold": None,
            "interpretation": "Score only. Calibrate a release threshold on a consented benchmark; this is not proof of identity.",
        }
    except Exception as exc:
        return {
            "status": "not_assessed",
            "reason": "Identity similarity evaluation failed: " + str(exc)[:240],
        }

_FACE_BODY_TONE_PROFILES = {
    "face",
    "body",
    "face_body",
    "face_and_body",
    "human_face",
    "human_body",
    "character",
    "portrait",
    "full_body",
}


def _is_face_body_profile_selected(
    profile: str | None = None,
    *,
    face_profile_selected: bool = False,
    body_profile_selected: bool = False,
) -> bool:
    if face_profile_selected or body_profile_selected:
        return True
    if not profile:
        return False
    normalized = str(profile).strip().lower().replace("-", "_").replace(" ", "_")
    return normalized in _FACE_BODY_TONE_PROFILES or "face" in normalized or "body" in normalized


def _load_rgb_and_alpha(image: Any) -> tuple[Any, Any | None]:
    import numpy as np
    from PIL import Image

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            rgba = opened.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.uint8)
            return arr[:, :, :3], arr[:, :, 3]
    if isinstance(image, Image.Image):
        if image.mode == "RGBA":
            arr = np.asarray(image, dtype=np.uint8)
            return arr[:, :, :3], arr[:, :, 3]
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return arr, None
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("Image array must have shape (H, W, 3) or (H, W, 4).")
    alpha = arr[:, :, 3] if arr.shape[2] >= 4 else None
    return arr[:, :, :3].astype(np.uint8), alpha


def _rgb_to_cie_lab(rgb: Any) -> Any:
    import numpy as np

    try:
        import cv2

        lab_cv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cv[:, :, 0] = lab_cv[:, :, 0] * (100.0 / 255.0)
        lab_cv[:, :, 1] = lab_cv[:, :, 1] - 128.0
        lab_cv[:, :, 2] = lab_cv[:, :, 2] - 128.0
        return lab_cv
    except Exception:
        srgb = rgb.astype(np.float32) / 255.0
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        x = (0.4124564 * linear[:, :, 0] + 0.3575761 * linear[:, :, 1] + 0.1804375 * linear[:, :, 2]) / 0.95047
        y = (0.2126729 * linear[:, :, 0] + 0.7151522 * linear[:, :, 1] + 0.0721750 * linear[:, :, 2]) / 1.00000
        z = (0.0193339 * linear[:, :, 0] + 0.1191920 * linear[:, :, 1] + 0.9503041 * linear[:, :, 2]) / 1.08883
        eps = 216.0 / 24389.0
        kappa = 24389.0 / 27.0

        def _f(t: Any) -> Any:
            return np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)

        fx, fy, fz = _f(x), _f(y), _f(z)
        l_star = 116.0 * fy - 16.0
        a_star = 500.0 * (fx - fy)
        b_star = 200.0 * (fy - fz)
        return np.stack([l_star, a_star, b_star], axis=-1).astype(np.float32)


def _resolve_surface_mask(rgb: Any, explicit_mask: Any = None, alpha_mask: Any = None) -> Any:
    import numpy as np
    from PIL import Image

    height, width = rgb.shape[:2]
    if explicit_mask is not None:
        if isinstance(explicit_mask, (str, Path)):
            with Image.open(explicit_mask) as opened:
                m_img = opened.convert("L").resize((width, height), Image.NEAREST)
                mask = np.asarray(m_img) > 0
        elif isinstance(explicit_mask, Image.Image):
            m_img = explicit_mask.convert("L").resize((width, height), Image.NEAREST)
            mask = np.asarray(m_img) > 0
        else:
            mask = np.asarray(explicit_mask) > 0
            if mask.ndim == 3:
                mask = mask[:, :, 0]
        if int(mask.sum()) > 0:
            return mask
    if alpha_mask is not None:
        mask = np.asarray(alpha_mask) > 127
        if int(mask.sum()) > 0:
            return mask
    not_white = np.any(rgb < 248, axis=-1)
    not_black = np.any(rgb > 8, axis=-1)
    fg_mask = not_white & not_black
    if int(fg_mask.sum()) >= max(1, int(0.05 * height * width)):
        return fg_mask
    return np.ones((height, width), dtype=bool)


def evaluate_masked_lab_tone_match(
    face_reference: Any,
    body_reference: Any,
    *,
    face_mask: Any = None,
    body_mask: Any = None,
    profile: str | None = None,
    face_profile_selected: bool = False,
    body_profile_selected: bool = False,
    non_human: bool = False,
    material_only: bool = False,
    max_delta_e: float = 18.0,
) -> dict[str, Any]:
    """Compute masked CIE L*a*b* skin/surface tone matching between face and body references.

    Active only when face/body profiles are selected, and never forces human
    skin-tone ranges onto non-human or material-only subjects.
    """
    if not _is_face_body_profile_selected(
        profile,
        face_profile_selected=face_profile_selected,
        body_profile_selected=body_profile_selected,
    ):
        return {
            "status": "skipped",
            "active": False,
            "human_skin_tone_enforced": False,
            "reason": "Masked LAB tone matching is active only when face or body profiles are selected.",
            "delta_e": None,
            "tone_match_score": None,
            "matched": None,
        }
    if face_reference is None or body_reference is None:
        return {
            "status": "not_assessed",
            "active": True,
            "human_skin_tone_enforced": False,
            "reason": "Both face and body references are required for LAB tone matching.",
            "delta_e": None,
            "tone_match_score": None,
            "matched": None,
        }
    try:
        import numpy as np

        face_rgb, face_alpha = _load_rgb_and_alpha(face_reference)
        body_rgb, body_alpha = _load_rgb_and_alpha(body_reference)
        f_mask = _resolve_surface_mask(face_rgb, explicit_mask=face_mask, alpha_mask=face_alpha)
        b_mask = _resolve_surface_mask(body_rgb, explicit_mask=body_mask, alpha_mask=body_alpha)
        face_lab = _rgb_to_cie_lab(face_rgb)[f_mask]
        body_lab = _rgb_to_cie_lab(body_rgb)[b_mask]
        face_mean = np.mean(face_lab, axis=0)
        body_mean = np.mean(body_lab, axis=0)
        face_std = np.std(face_lab, axis=0)
        body_std = np.std(body_lab, axis=0)
        delta_l = float(face_mean[0] - body_mean[0])
        delta_a = float(face_mean[1] - body_mean[1])
        delta_b = float(face_mean[2] - body_mean[2])
        delta_e = float(np.sqrt(delta_l * delta_l + delta_a * delta_a + delta_b * delta_b))
        threshold = max(1.0, float(max_delta_e))
        tone_match_score = max(0.0, 1.0 - (delta_e / threshold))
        return {
            "status": "scored",
            "active": True,
            "tone_mode": "surface_tone" if (non_human or material_only) else "skin_or_surface_tone",
            "human_skin_tone_enforced": False,
            "delta_e": round(delta_e, 4),
            "delta_l": round(delta_l, 4),
            "delta_a": round(delta_a, 4),
            "delta_b": round(delta_b, 4),
            "face_lab_mean": [round(float(v), 4) for v in face_mean],
            "body_lab_mean": [round(float(v), 4) for v in body_mean],
            "face_lab_std": [round(float(v), 4) for v in face_std],
            "body_lab_std": [round(float(v), 4) for v in body_std],
            "tone_match_score": round(tone_match_score, 6),
            "max_delta_e": float(max_delta_e),
            "matched": bool(delta_e <= float(max_delta_e)),
            "face_mask_coverage": round(float(f_mask.mean()), 4),
            "body_mask_coverage": round(float(b_mask.mean()), 4),
        }
    except Exception as exc:
        return {
            "status": "not_assessed",
            "active": True,
            "human_skin_tone_enforced": False,
            "reason": f"Masked LAB tone matching failed: {str(exc)[:240]}",
            "delta_e": None,
            "tone_match_score": None,
            "matched": None,
        }
