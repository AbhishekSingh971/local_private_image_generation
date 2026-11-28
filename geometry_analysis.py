"""Extract normalized MediaPipe face and body landmarks for geometry-aware control.

The z values are relative model coordinates, not metric 3D reconstruction. This
module is a 2.5D landmark bridge, not a substitute for FLAME or SMPL-X.
"""
from __future__ import annotations

import math
from typing import Any, Sequence


_NON_HUMAN_MODES = {"non_human", "non-human", "material_only", "material-only", "object"}


def _extract_xyz(landmark: Any) -> tuple[float, float, float]:
    if isinstance(landmark, dict):
        return float(landmark["x"]), float(landmark["y"]), float(landmark.get("z", 0.0))
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return float(landmark.x), float(landmark.y), float(getattr(landmark, "z", 0.0))
    if isinstance(landmark, (tuple, list)) and len(landmark) >= 2:
        z_val = float(landmark[2]) if len(landmark) >= 3 else 0.0
        return float(landmark[0]), float(landmark[1]), z_val
    raise TypeError(f"Unsupported landmark format: {type(landmark)!r}")


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float] | None:
    norm = _vec_norm(v)
    if norm < 1e-8:
        return None
    return (v[0] / norm, v[1] / norm, v[2] / norm)


def _joint_angle_deg(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float | None:
    ba = _normalize(_vec_sub(a, b))
    bc = _normalize(_vec_sub(c, b))
    if ba is None or bc is None:
        return None
    cos_val = max(-1.0, min(1.0, _vec_dot(ba, bc)))
    return round(math.degrees(math.acos(cos_val)), 2)


def estimate_face_pose_matrix_3d(landmarks: Sequence[Any] | None) -> dict[str, Any]:
    """Estimate a 3x3 3D face orientation matrix and [yaw, pitch, roll] from 3D facial landmarks."""
    if not landmarks or len(landmarks) < 264:
        return {
            "status": "not_detected",
            "valid": False,
            "matrix": None,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "pose_vector": None,
            "reason": "Insufficient 3D facial landmarks for pose matrix estimation",
        }
    try:
        nose_tip = _extract_xyz(landmarks[1])
        forehead = _extract_xyz(landmarks[10])
        chin = _extract_xyz(landmarks[152])
        left_eye = _extract_xyz(landmarks[33])
        right_eye = _extract_xyz(landmarks[263])
    except Exception as exc:
        return {
            "status": "error",
            "valid": False,
            "matrix": None,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "pose_vector": None,
            "reason": f"Failed to parse 3D facial landmarks: {exc}",
        }

    x_axis = _normalize(_vec_sub(right_eye, left_eye))
    up_raw = _vec_sub(forehead, chin)
    if x_axis is None:
        return {
            "status": "invalid",
            "valid": False,
            "matrix": None,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "pose_vector": None,
            "reason": "Degenerate eye baseline in 3D facial landmarks",
        }

    # Gram-Schmidt orthogonalization for 3D face frame
    proj = _vec_dot(up_raw, x_axis)
    up_ortho = (
        up_raw[0] - proj * x_axis[0],
        up_raw[1] - proj * x_axis[1],
        up_raw[2] - proj * x_axis[2],
    )
    y_axis = _normalize(up_ortho)
    if y_axis is None:
        return {
            "status": "invalid",
            "valid": False,
            "matrix": None,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "pose_vector": None,
            "reason": "Degenerate vertical face axis in 3D facial landmarks",
        }

    z_axis = _normalize(_vec_cross(x_axis, y_axis))
    if z_axis is None:
        return {
            "status": "invalid",
            "valid": False,
            "matrix": None,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "pose_vector": None,
            "reason": "Degenerate forward face axis",
        }

    eye_mid = (
        0.5 * (left_eye[0] + right_eye[0]),
        0.5 * (left_eye[1] + right_eye[1]),
        0.5 * (left_eye[2] + right_eye[2]),
    )
    nose_dir = _vec_sub(nose_tip, eye_mid)
    if _vec_dot(z_axis, nose_dir) < 0:
        z_axis = (-z_axis[0], -z_axis[1], -z_axis[2])
        y_axis = _normalize(_vec_cross(z_axis, x_axis)) or y_axis

    matrix = [
        [round(x_axis[0], 6), round(y_axis[0], 6), round(z_axis[0], 6)],
        [round(x_axis[1], 6), round(y_axis[1], 6), round(z_axis[1], 6)],
        [round(x_axis[2], 6), round(y_axis[2], 6), round(z_axis[2], 6)],
    ]

    # Extract [yaw, pitch, roll] in degrees from rotation matrix
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -matrix[2][1]))))
    yaw = math.degrees(math.atan2(matrix[2][0], matrix[2][2]))
    roll = math.degrees(math.atan2(matrix[0][1], matrix[1][1]))
    yaw_r, pitch_r, roll_r = round(yaw, 2), round(pitch, 2), round(roll, 2)

    return {
        "status": "ok",
        "valid": True,
        "matrix": matrix,
        "yaw": yaw_r,
        "pitch": pitch_r,
        "roll": roll_r,
        "pose_vector": [yaw_r, pitch_r, roll_r],
        "reason": None,
    }


def validate_body_skeleton_3d(
    world_landmarks: Sequence[Any] | None,
    *,
    non_human: bool = False,
    material_only: bool = False,
) -> dict[str, Any]:
    """Validate 3D world-landmark bone-length ratios, left/right symmetry, and joint-angle matrix."""
    if non_human or material_only:
        return {
            "status": "skipped",
            "valid": True,
            "human_anatomy_rejected": False,
            "skipped_reason": "non_human_or_material_only_mode",
            "bone_lengths": {},
            "bone_ratios": {},
            "symmetry": {},
            "joint_angle_matrix": {},
            "reasons": [],
        }

    if not world_landmarks or len(world_landmarks) < 29:
        return {
            "status": "not_detected",
            "valid": False,
            "human_anatomy_rejected": False,
            "skipped_reason": None,
            "bone_lengths": {},
            "bone_ratios": {},
            "symmetry": {},
            "joint_angle_matrix": {},
            "reasons": ["3D body world landmarks not detected"],
        }

    try:
        pts = {idx: _extract_xyz(world_landmarks[idx]) for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)}
    except Exception as exc:
        return {
            "status": "error",
            "valid": False,
            "human_anatomy_rejected": True,
            "skipped_reason": None,
            "bone_lengths": {},
            "bone_ratios": {},
            "symmetry": {},
            "joint_angle_matrix": {},
            "reasons": [f"Failed to parse 3D world landmarks: {exc}"],
        }

    def _dist(i: int, j: int) -> float:
        return round(_vec_norm(_vec_sub(pts[i], pts[j])), 4)

    shoulder_mid = (
        0.5 * (pts[11][0] + pts[12][0]),
        0.5 * (pts[11][1] + pts[12][1]),
        0.5 * (pts[11][2] + pts[12][2]),
    )
    hip_mid = (
        0.5 * (pts[23][0] + pts[24][0]),
        0.5 * (pts[23][1] + pts[24][1]),
        0.5 * (pts[23][2] + pts[24][2]),
    )

    bone_lengths = {
        "left_upper_arm": _dist(11, 13),
        "right_upper_arm": _dist(12, 14),
        "left_forearm": _dist(13, 15),
        "right_forearm": _dist(14, 16),
        "left_thigh": _dist(23, 25),
        "right_thigh": _dist(24, 26),
        "left_shin": _dist(25, 27),
        "right_shin": _dist(26, 28),
        "shoulder_width": _dist(11, 12),
        "hip_width": _dist(23, 24),
        "torso_height": round(_vec_norm(_vec_sub(shoulder_mid, hip_mid)), 4),
    }

    reasons: list[str] = []
    for bone_name, length in bone_lengths.items():
        if length < 0.03:
            reasons.append(f"Degenerate bone length for {bone_name}: {length}m")

    def _ratio(num: float, den: float) -> float | None:
        if den < 1e-6:
            return None
        return round(num / den, 4)

    bone_ratios = {
        "left_upper_to_forearm": _ratio(bone_lengths["left_upper_arm"], bone_lengths["left_forearm"]),
        "right_upper_to_forearm": _ratio(bone_lengths["right_upper_arm"], bone_lengths["right_forearm"]),
        "left_thigh_to_shin": _ratio(bone_lengths["left_thigh"], bone_lengths["left_shin"]),
        "right_thigh_to_shin": _ratio(bone_lengths["right_thigh"], bone_lengths["right_shin"]),
        "shoulder_to_torso": _ratio(bone_lengths["shoulder_width"], bone_lengths["torso_height"]),
        "left_arm_to_leg": _ratio(
            bone_lengths["left_upper_arm"] + bone_lengths["left_forearm"],
            bone_lengths["left_thigh"] + bone_lengths["left_shin"],
        ),
        "right_arm_to_leg": _ratio(
            bone_lengths["right_upper_arm"] + bone_lengths["right_forearm"],
            bone_lengths["right_thigh"] + bone_lengths["right_shin"],
        ),
    }

    ratio_bounds = {
        "left_upper_to_forearm": (0.55, 1.85),
        "right_upper_to_forearm": (0.55, 1.85),
        "left_thigh_to_shin": (0.55, 1.85),
        "right_thigh_to_shin": (0.55, 1.85),
        "shoulder_to_torso": (0.35, 1.65),
        "left_arm_to_leg": (0.45, 1.25),
        "right_arm_to_leg": (0.45, 1.25),
    }
    for r_name, (lo, hi) in ratio_bounds.items():
        val = bone_ratios.get(r_name)
        if val is not None and (val < lo or val > hi):
            reasons.append(f"Anatomical bone-length ratio out of bounds for {r_name}: {val} (expected {lo}..{hi})")

    symmetry = {}
    for pair_name, left_key, right_key in (
        ("upper_arm", "left_upper_arm", "right_upper_arm"),
        ("forearm", "left_forearm", "right_forearm"),
        ("thigh", "left_thigh", "right_thigh"),
        ("shin", "left_shin", "right_shin"),
    ):
        l_val = bone_lengths[left_key]
        r_val = bone_lengths[right_key]
        denom = max(l_val, r_val, 1e-6)
        delta = round(abs(l_val - r_val) / denom, 4)
        symmetry[pair_name] = delta
        if delta > 0.35:
            reasons.append(f"Left/right asymmetry for {pair_name}: {delta:.2f} > 0.35")

    l_shoulder = _joint_angle_deg(pts[23], pts[11], pts[13])
    r_shoulder = _joint_angle_deg(pts[24], pts[12], pts[14])
    l_elbow = _joint_angle_deg(pts[11], pts[13], pts[15])
    r_elbow = _joint_angle_deg(pts[12], pts[14], pts[16])
    l_hip = _joint_angle_deg(pts[11], pts[23], pts[25])
    r_hip = _joint_angle_deg(pts[12], pts[24], pts[26])
    l_knee = _joint_angle_deg(pts[23], pts[25], pts[27])
    r_knee = _joint_angle_deg(pts[24], pts[26], pts[28])

    joint_angle_matrix = {
        "shoulder": [l_shoulder, r_shoulder],
        "elbow": [l_elbow, r_elbow],
        "hip": [l_hip, r_hip],
        "knee": [l_knee, r_knee],
        "matrix_rows": [
            [l_shoulder, r_shoulder],
            [l_elbow, r_elbow],
            [l_hip, r_hip],
            [l_knee, r_knee],
        ],
    }

    for j_name, pair in (("shoulder", (l_shoulder, r_shoulder)), ("elbow", (l_elbow, r_elbow)), ("hip", (l_hip, r_hip)), ("knee", (l_knee, r_knee))):
        for side, angle in zip(("left", "right"), pair):
            if angle is None:
                reasons.append(f"Degenerate 3D joint angle for {side}_{j_name}")
            elif j_name in {"elbow", "knee"} and angle < 10.0:
                reasons.append(f"Collapsed 3D joint angle for {side}_{j_name}: {angle} deg")

    valid = len(reasons) == 0
    return {
        "status": "valid" if valid else "invalid",
        "valid": valid,
        "human_anatomy_rejected": not valid,
        "skipped_reason": None,
        "bone_lengths": bone_lengths,
        "bone_ratios": bone_ratios,
        "symmetry": symmetry,
        "joint_angle_matrix": joint_angle_matrix,
        "reasons": reasons,
    }


def analyze_geometry(
    image,
    *,
    non_human: bool = False,
    material_only: bool = False,
    anatomy_mode: str = "human",
) -> dict:
    try:
        import numpy as np
        import mediapipe as mp
        from PIL import ImageOps
        from pose_validation import _face_mesh_api, estimate_head_pose
    except Exception as exc:
        return {"status": "not_available", "reason": f"MediaPipe geometry dependencies unavailable: {exc}"}

    skip_human_anatomy = bool(
        non_human or material_only or str(anatomy_mode).strip().lower() in _NON_HUMAN_MODES
    )

    try:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 64:
            return {"status": "invalid_image", "reason": "Image must be at least 64x64 RGB"}
        height, width = rgb.shape[:2]
        face_api = _face_mesh_api(mp)
        face_landmarks = []
        raw_face_landmarks = None
        with face_api.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,
        ) as face_mesh:
            results = face_mesh.process(rgb)
            if results.multi_face_landmarks:
                raw_face_landmarks = results.multi_face_landmarks[0].landmark
                for lm in raw_face_landmarks:
                    face_landmarks.append({
                        "x": round(float(lm.x), 5),
                        "y": round(float(lm.y), 5),
                        "z": round(float(lm.z), 5),
                    })

        face_pose_matrix_3d = estimate_face_pose_matrix_3d(raw_face_landmarks)

        pose_api = getattr(getattr(mp, "solutions", None), "pose", None)
        if pose_api is None:
            import mediapipe.python.solutions.pose as pose_api
        body_landmarks = []
        raw_world_landmarks = None
        with pose_api.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.3,
        ) as pose:
            results = pose.process(rgb)
            if results.pose_landmarks:
                for lm in results.pose_landmarks.landmark:
                    body_landmarks.append({
                        "x": round(float(lm.x), 5),
                        "y": round(float(lm.y), 5),
                        "z": round(float(lm.z), 5),
                        "visibility": round(float(lm.visibility), 4),
                    })
            if getattr(results, "pose_world_landmarks", None):
                raw_world_landmarks = results.pose_world_landmarks.landmark

        body_skeleton_3d = validate_body_skeleton_3d(
            raw_world_landmarks,
            non_human=skip_human_anatomy,
            material_only=material_only,
        )

        head_pose, head_reason = estimate_head_pose(image)
        head_pose_dict = None
        if head_pose is not None:
            head_pose_dict = {
                "yaw": head_pose.yaw,
                "pitch": head_pose.pitch,
                "roll": head_pose.roll,
            }
        elif face_pose_matrix_3d.get("valid"):
            head_pose_dict = {
                "yaw": face_pose_matrix_3d["yaw"],
                "pitch": face_pose_matrix_3d["pitch"],
                "roll": face_pose_matrix_3d["roll"],
            }

        return {
            "status": "ok",
            "image_size": {"width": int(width), "height": int(height)},
            "head_pose": head_pose_dict,
            "head_pose_reason": head_reason,
            "face_pose_matrix_3d": face_pose_matrix_3d,
            "face_mesh_landmarks_count": len(face_landmarks),
            "face_landmarks": face_landmarks,
            "body_pose_detected": bool(body_landmarks),
            "body_landmarks_count": len(body_landmarks),
            "body_landmarks": body_landmarks,
            "body_skeleton_3d": body_skeleton_3d,
            "anatomy_validation_skipped": skip_human_anatomy,
            "human_anatomy_rejected": False if skip_human_anatomy else bool(body_skeleton_3d.get("human_anatomy_rejected", False)),
        }
    except Exception as exc:
        return {"status": "error", "reason": f"Geometry analysis failed: {exc}"}
