"""Explicit target manifests for face-angle and facial-expression dataset jobs.

Yaw convention used by this app: negative = subject turns to their own left,
positive = subject turns to their own right. Pitch is negative when the chin
raises / the face points upward, positive when the chin lowers / the face
points downward. Pose estimates are approximate and must be reviewed visually.
"""
from __future__ import annotations
from typing import Any, Sequence

import geometry_analysis
import identity_evaluation

FACE_ANGLE_TARGETS = [
    {
        "label": "Front view",
        "prompt": "front-facing head pose, yaw 0 degrees, pitch 0 degrees, face straight toward the camera, both eyes similarly visible",
        "yaw": 0.0, "pitch": 0.0, "strength": 0.24,
    },
    {
        "label": "Middle-left",
        "prompt": "head turned toward the subject's own left by 30 degrees, yaw -30 degrees, pitch 0 degrees, clear three-quarter asymmetry between the two sides of the face",
        "yaw": -30.0, "pitch": 0.0, "strength": 0.52,
    },
    {
        "label": "Middle-right",
        "prompt": "head turned toward the subject's own right by 30 degrees, yaw +30 degrees, pitch 0 degrees, clear three-quarter asymmetry between the two sides of the face",
        "yaw": 30.0, "pitch": 0.0, "strength": 0.52,
    },
    {
        "label": "Three-quarter left",
        "prompt": "head turned toward the subject's own left by 55 degrees, yaw -55 degrees, pitch 0 degrees, near three-quarter view with the far eye less visible",
        "yaw": -55.0, "pitch": 0.0, "strength": 0.66,
    },
    {
        "label": "Three-quarter right",
        "prompt": "head turned toward the subject's own right by 55 degrees, yaw +55 degrees, pitch 0 degrees, near three-quarter view with the far eye less visible",
        "yaw": 55.0, "pitch": 0.0, "strength": 0.66,
    },
    {
        "label": "Left profile",
        "prompt": "strict left-facing side profile of the subject, yaw -90 degrees, only the near eye visible, nose silhouette points to the subject's own left, not a frontal portrait",
        "yaw": -90.0, "pitch": 0.0, "strength": 0.78,
    },
    {
        "label": "Right profile",
        "prompt": "strict right-facing side profile of the subject, yaw +90 degrees, only the near eye visible, nose silhouette points to the subject's own right, not a frontal portrait",
        "yaw": 90.0, "pitch": 0.0, "strength": 0.78,
    },
    {
        "label": "Looking up",
        "prompt": "head tilted upward, chin raised, face angled upward by about 18 degrees, pitch -18 degrees, keep the neck natural",
        "yaw": 0.0, "pitch": -18.0, "strength": 0.45,
    },
    {
        "label": "Looking down",
        "prompt": "head tilted downward, chin lowered, face angled downward by about 18 degrees, pitch +18 degrees, keep the neck natural",
        "yaw": 0.0, "pitch": 18.0, "strength": 0.45,
    },
]

FACE_EXPRESSION_TARGETS = [
    {"label": "Neutral expression", "prompt": "relaxed neutral expression, closed relaxed lips, relaxed eyebrows", "strength": 0.24},
    {"label": "Gentle smile", "prompt": "gentle natural closed-mouth smile, subtle raised mouth corners, relaxed eyes", "strength": 0.28},
    {"label": "Broad smile", "prompt": "broad joyful smile, lifted cheeks, visible teeth, natural eye creases", "strength": 0.34},
    {"label": "Laughing", "prompt": "genuine laughing expression, mouth open naturally, smiling eyes, raised cheeks", "strength": 0.38},
    {"label": "Sad", "prompt": "sad expression, inner eyebrows slightly raised, mouth corners gently lowered, watery-looking but natural eyes", "strength": 0.34},
    {"label": "Angry", "prompt": "angry expression, brows drawn together, focused eyes, lips pressed naturally", "strength": 0.35},
    {"label": "Surprised", "prompt": "surprised expression, eyebrows raised, eyes open wider, lips gently parted", "strength": 0.36},
    {"label": "Fearful", "prompt": "fearful expression, eyebrows raised and drawn together, eyes widened, lips tense and slightly parted", "strength": 0.38},
    {"label": "Disgusted", "prompt": "disgusted expression, slight nose wrinkle, upper lip subtly raised, eyebrows tightened", "strength": 0.35},
    {"label": "Confused", "prompt": "confused expression, one eyebrow slightly raised, brows subtly pinched, lips unevenly pursed", "strength": 0.34},
]
BODY_ANGLE_TARGETS = [
{"label": "Front", "view": "front", "prompt": "full body standing front view facing camera, neutral pose, head to toe visible, even studio lighting", "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "strength": 0.30},
{"label": "Three-quarter", "view": "3/4", "prompt": "full body standing three-quarter view angled 45 degrees, neutral pose, head to toe visible, even studio lighting", "yaw": 45.0, "pitch": 0.0, "roll": 0.0, "strength": 0.55},
{"label": "Side", "view": "side", "prompt": "full body standing side profile view at 90 degrees, neutral pose, head to toe visible, even studio lighting", "yaw": 90.0, "pitch": 0.0, "roll": 0.0, "strength": 0.72},
{"label": "Back", "view": "back", "prompt": "full body standing back view facing away from camera, neutral pose, head to toe visible, even studio lighting", "yaw": 180.0, "pitch": 0.0, "roll": 0.0, "strength": 0.78},
]


def targets_for_dataset_type(dataset_type: str) -> list[dict]:
    """Return a defensive copy of the supported targets for one dataset type."""
    key = (dataset_type or "").strip().lower()
    if key == "face_angles":
        return [dict(item) for item in FACE_ANGLE_TARGETS]
    if key == "body_angles":
        return [dict(item) for item in BODY_ANGLE_TARGETS]
    if key == "expressions":
        return [dict(item) for item in FACE_EXPRESSION_TARGETS]
    raise ValueError("Dataset type must be face_angles or expressions.")

DEFAULT_FACE_POSE_THRESHOLDS: dict[str, float] = {
    "yaw": 18.0,
    "pitch": 15.0,
    "roll": 15.0,
}


def _resolve_identity_similarity(
    *,
    generated_image: Any = None,
    reference_images: Sequence[Any] | None = None,
    identity_result: dict[str, Any] | None = None,
    model_path: str | None = None,
) -> tuple[dict[str, Any] | None, float | None]:
    result = identity_result
    if result is None and reference_images is not None and generated_image is not None:
        result = identity_evaluation.evaluate_identity_similarity(
            reference_images,
            generated_image,
            model_path=model_path,
        )
    if not isinstance(result, dict):
        return result, None
    for key in ("similarity", "score", "cosine_similarity"):
        val = result.get(key)
        if isinstance(val, (int, float)):
            return result, float(val)
    return result, None


def verify_face_angle_generation(
    target: dict[str, Any],
    face_landmarks: Sequence[Any] | None = None,
    *,
    pose_result: dict[str, Any] | None = None,
    generated_image: Any = None,
    reference_images: Sequence[Any] | None = None,
    identity_result: dict[str, Any] | None = None,
    model_path: str | None = None,
    yaw_tolerance: float = DEFAULT_FACE_POSE_THRESHOLDS["yaw"],
    pitch_tolerance: float = DEFAULT_FACE_POSE_THRESHOLDS["pitch"],
    roll_tolerance: float = DEFAULT_FACE_POSE_THRESHOLDS["roll"],
    min_identity_similarity: float = 0.55,
) -> dict[str, Any]:
    """Verify a generated face-angle sample against 3D [yaw, pitch, roll] and identity thresholds."""
    pose = pose_result if pose_result is not None else geometry_analysis.estimate_face_pose_matrix_3d(face_landmarks)
    target_yaw = float(target.get("yaw", 0.0))
    target_pitch = float(target.get("pitch", 0.0))
    target_roll = float(target.get("roll", 0.0))
    target_pose = [target_yaw, target_pitch, target_roll]
    reasons: list[str] = []

    measured_pose = pose.get("pose_vector") if isinstance(pose, dict) else None
    pose_errors: dict[str, float] | None = None
    if not isinstance(pose, dict) or not pose.get("valid") or not isinstance(measured_pose, (list, tuple)) or len(measured_pose) != 3:
        reasons.append(str((pose or {}).get("reason") or "3D face pose could not be estimated."))
    else:
        yaw, pitch, roll = float(measured_pose[0]), float(measured_pose[1]), float(measured_pose[2])
        yaw_err = abs(yaw - target_yaw)
        pitch_err = abs(pitch - target_pitch)
        roll_err = abs(roll - target_roll)
        pose_errors = {
            "yaw": round(yaw_err, 3),
            "pitch": round(pitch_err, 3),
            "roll": round(roll_err, 3),
        }
        if yaw_err > yaw_tolerance:
            reasons.append(f"Yaw error {yaw_err:.1f} exceeds {yaw_tolerance:.1f} deg.")
        if pitch_err > pitch_tolerance:
            reasons.append(f"Pitch error {pitch_err:.1f} exceeds {pitch_tolerance:.1f} deg.")
        if roll_err > roll_tolerance:
            reasons.append(f"Roll error {roll_err:.1f} exceeds {roll_tolerance:.1f} deg.")

    resolved_identity, sim = _resolve_identity_similarity(
        generated_image=generated_image,
        reference_images=reference_images,
        identity_result=identity_result,
        model_path=model_path,
    )
    if sim is not None and sim < min_identity_similarity:
        reasons.append(f"Identity similarity {sim:.3f} is below {min_identity_similarity:.3f}.")
    elif isinstance(resolved_identity, dict) and resolved_identity.get("status") not in (None, "ok", "not_configured", "insufficient_references"):
        reasons.append(str(resolved_identity.get("reason") or "Identity similarity check failed."))

    return {
        "passed": len(reasons) == 0,
        "label": target.get("label"),
        "target_pose": target_pose,
        "measured_pose": list(measured_pose) if isinstance(measured_pose, (list, tuple)) else None,
        "pose_matrix": pose.get("matrix") if isinstance(pose, dict) else None,
        "pose_errors": pose_errors,
        "pose_result": pose,
        "identity_result": resolved_identity,
        "identity_similarity": round(sim, 4) if sim is not None else None,
        "reasons": reasons,
    }


def verify_body_angle_generation(
    target: dict[str, Any],
    body_world_landmarks: Sequence[Any] | None = None,
    *,
    skeleton_result: dict[str, Any] | None = None,
    generated_image: Any = None,
    reference_images: Sequence[Any] | None = None,
    identity_result: dict[str, Any] | None = None,
    model_path: str | None = None,
    min_identity_similarity: float = 0.50,
) -> dict[str, Any]:
    """Verify a generated body-angle sample using 3D body skeleton validation and optional identity similarity."""
    skeleton = skeleton_result if skeleton_result is not None else geometry_analysis.validate_body_skeleton_3d(body_world_landmarks)
    reasons: list[str] = []
    if not isinstance(skeleton, dict) or not skeleton.get("valid") or skeleton.get("human_anatomy_rejected"):
        skeleton_reasons = (skeleton or {}).get("reasons") if isinstance(skeleton, dict) else None
        if isinstance(skeleton_reasons, list) and skeleton_reasons:
            reasons.extend(str(r) for r in skeleton_reasons)
        else:
            reasons.append("3D body skeleton validation failed.")

    resolved_identity, sim = _resolve_identity_similarity(
        generated_image=generated_image,
        reference_images=reference_images,
        identity_result=identity_result,
        model_path=model_path,
    )
    if sim is not None and sim < min_identity_similarity:
        reasons.append(f"Identity similarity {sim:.3f} is below {min_identity_similarity:.3f}.")

    return {
        "passed": len(reasons) == 0,
        "label": target.get("label"),
        "view": target.get("view"),
        "skeleton_result": skeleton,
        "identity_result": resolved_identity,
        "identity_similarity": round(sim, 4) if sim is not None else None,
        "reasons": reasons,
    }
    
