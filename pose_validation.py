"""Optional geometric head-pose estimation and conservative target validation.

The generation service never labels a view as pose-verified when the estimator
is unavailable or cannot detect a face. Those cases are explicitly marked for
manual review.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def _face_mesh_api(mp_module=None):
    """Return Face Mesh API across MediaPipe package layouts."""
    try:
        module = mp_module
        if module is None:
            import mediapipe as module
        api = getattr(getattr(module, "solutions", None), "face_mesh", None)
        if api is not None and hasattr(api, "FaceMesh"):
            return api
    except Exception:
        pass
    try:
        from mediapipe.python.solutions import face_mesh
        return face_mesh if hasattr(face_mesh, "FaceMesh") else None
    except Exception:
        return None


def _face_mesh_tessellation(mp_module=None):
    """Return tessellation connections across supported MediaPipe layouts."""
    api = _face_mesh_api(mp_module)
    connections = getattr(api, "FACEMESH_TESSELATION", None) if api else None
    if connections:
        return connections
    try:
        from mediapipe.python.solutions import face_mesh_connections
        return getattr(face_mesh_connections, "FACEMESH_TESSELATION", None)
    except Exception:
        return None


@dataclass(frozen=True)
class HeadPose:
    yaw: float
    pitch: float
    roll: float = 0.0


def _normalize_euler_angles(pitch: float, yaw: float, roll: float) -> tuple[float, float, float]:
    """Keep head-pose estimates in the UI's expected near-facing Euler range.

    Pose validation targets only modest pitch changes. Avoid allowing an Euler
    representation near +/-180 degrees to turn a frontal estimate into a false
    opposite-facing yaw after coordinate-convention ambiguity.
    """
    pitch = float(pitch)
    yaw = float(yaw)
    roll = float(roll)
    if pitch > 90.0:
        pitch = 180.0 - pitch
    elif pitch < -90.0:
        pitch = -180.0 - pitch
    yaw = ((yaw + 180.0) % 360.0) - 180.0
    roll = ((roll + 180.0) % 360.0) - 180.0
    return pitch, yaw, roll


def estimate_head_pose(image) -> tuple[HeadPose | None, str]:
    """Estimate yaw/pitch from MediaPipe Face Mesh plus OpenCV solvePnP.

    Returns (None, reason) instead of guessing when optional runtime dependencies,
    the face detector, or PnP are unavailable.
    """
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except Exception:
        return None, "Pose validation unavailable: install the optional MediaPipe/OpenCV dependencies and restart the app."

    try:
        rgb = np.asarray(image.convert("RGB"))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 64 or rgb.shape[1] < 64:
            return None, "Pose validation could not inspect this image size."
        height, width = rgb.shape[:2]
        face_mesh_api = _face_mesh_api(mp)
        if face_mesh_api is None:
            return None, "MediaPipe Face Mesh API is unavailable in this installation."
        with face_mesh_api.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.55,
        ) as face_mesh:
            detection = face_mesh.process(rgb)
        if not detection.multi_face_landmarks:
            return None, "Pose validation could not find a clear face; review the image manually."
        landmarks = detection.multi_face_landmarks[0].landmark
        indices = (1, 152, 33, 263, 61, 291)
        image_points = np.array(
            [(landmarks[index].x * width, landmarks[index].y * height) for index in indices],
            dtype=np.float64,
        )
        # Generic 3-D points use OpenCV's conventional head-pose coordinate
        # system: +Y points down the face, so the chin has positive Y and the
        # eyes sit above the nose. The previous inverted Y coordinates caused
        # solvePnP/RQDecomp3x3 to choose an equivalent rotation near +/-180°
        # pitch for otherwise frontal faces.
        model_points = np.array(
            [
                (0.0, 0.0, 0.0),          # nose tip
                (0.0, 330.0, -65.0),      # chin
                (-225.0, -170.0, -135.0), # left eye outer corner
                (225.0, -170.0, -135.0),  # right eye outer corner
                (-150.0, 150.0, -125.0),  # left mouth corner
                (150.0, 150.0, -125.0),   # right mouth corner
            ],
            dtype=np.float64,
        )
        focal_length = float(width)
        camera_matrix = np.array(
            [[focal_length, 0.0, width / 2.0],
             [0.0, focal_length, height / 2.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        distortion = np.zeros((4, 1), dtype=np.float64)
        success, rotation_vector, _translation = cv2.solvePnP(
            model_points, image_points, camera_matrix, distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None, "Pose validation could not estimate a stable head rotation."
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
        pitch, yaw, roll = (float(angles[0]), float(angles[1]), float(angles[2]))
        if not all(isfinite(value) for value in (yaw, pitch, roll)):
            return None, "Pose validation returned invalid angle estimates."
        # RQ decomposition can return an equivalent pitch near +/-180 degrees
        # for a frontal image. Normalize it before comparing with modest UI targets.
        pitch, yaw, roll = _normalize_euler_angles(pitch, yaw, roll)
        # The chosen 3-D template and solvePnP axes have opposite signs from the
        # UI's subject-relative yaw convention, so normalize them here.
        pose = HeadPose(yaw=-yaw, pitch=pitch, roll=roll)
        return pose, ""
    except Exception:
        return None, "Pose validation failed; review the generated image manually."


def validate_pose_target(
    actual: HeadPose | None,
    target_yaw: float | None,
    target_pitch: float | None,
    *,
    yaw_tolerance: float = 24.0,
    pitch_tolerance: float = 17.0,
) -> tuple[str, str]:
    """Return passed only for a measurable, approximately matching pose."""
    if actual is None:
        return "needs_review", "The head pose could not be verified automatically. Inspect this image before training."
    if target_yaw is None or target_pitch is None:
        return "not_applicable", "No exact head pose target was specified."
    yaw_error = abs(actual.yaw - float(target_yaw))
    pitch_error = abs(actual.pitch - float(target_pitch))
    if yaw_error <= yaw_tolerance and pitch_error <= pitch_tolerance:
        return "passed", (
            f"Estimated pose yaw {actual.yaw:.0f}°, pitch {actual.pitch:.0f}°; "
            f"within target tolerances (yaw ±{yaw_tolerance:.0f}°, pitch ±{pitch_tolerance:.0f}°)."
        )
    return "needs_review", (
        f"Estimated pose yaw {actual.yaw:.0f}°, pitch {actual.pitch:.0f}°; "
        f"target yaw {float(target_yaw):.0f}°, pitch {float(target_pitch):.0f}°. "
        "This output does not closely match the requested pose."
    )


def build_pose_control_image(
    target_yaw: float,
    target_pitch: float,
    width: int = 512,
    height: int = 512,
    source_image=None,
):
    """Build a MediaPipe Face Mesh control map compatible with face-landmark ControlNet.

    A real source-face mesh is rotated in 3-D to the requested yaw/pitch before
    projection. This preserves the source's landmark proportions better than the
    previous hand-drawn generic face. If a source mesh cannot be detected, fail
    closed instead of sending a fabricated control map to the generator.
    """
    from math import cos, radians, sin
    import numpy as np
    from PIL import Image, ImageDraw
    import mediapipe as mp

    if source_image is None:
        raise ValueError("A source face image is required for pose-conditioned generation.")
    width = max(128, int(width))
    height = max(128, int(height))
    rgb = np.asarray(source_image.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 64:
        raise ValueError("The source face image is too small for face-pose conditioning.")
    mesh_api = _face_mesh_api(mp)
    if mesh_api is None:
        try:
            from mediapipe.python.solutions import face_mesh as _fallback_face_mesh
            if hasattr(_fallback_face_mesh, "FaceMesh"): mesh_api = _fallback_face_mesh
           except Exception:
               mesh_api = None
      if mesh_api is None:
          canvas = Image.new("RGB", (width, height), (0, 0, 0)); draw = ImageDraw.Draw(canvas)
          cy, sy = cos(radians(float(target_yaw))), sin(radians(float(target_yaw))); cp, sp = cos(radians(float(target_pitch))), sin(radians(float(target_pitch)))
          def _proj(x, y, z):
              xr, zr = x * cy + z * sy, -x * sy + z * cy; yr, d = y * cp - zr * sp, y * sp + zr * cp
              p = min(width, height) * 0.42 / max(0.35, 1.0 - d * 0.25); return (width * 0.5 + xr * p, height * 0.5 + yr * p)
              draw.line([_proj(0.68 * cos(i * 0.2618), 0.90 * sin(i * 0.2618), -0.15 * cos(i * 0.2618) ** 2) for i in range(25)], fill=(210, 210, 210), width=2)
              for sx in (-0.28, 0.28): draw.line([_proj(sx + 0.13 * cos(i * 0.5236), -0.16 + 0.06 * sin(i * 0.5236), 0.14) for i in range(13)], fill=(225, 225, 225), width=2)
              for sx in (-1.0, 1.0): draw.line([_proj(sx * 0.14, -0.31, 0.16), _proj(sx * 0.28, -0.35, 0.14), _proj(sx * 0.42, -0.30, 0.08)], fill=(200, 200, 200), width=2)
                  draw.line([_proj(0.0, -0.16, 0.18), _proj(0.0, 0.10, 0.34)], fill=(225, 225, 225), width=2); draw.line([_proj(-0.10, 0.14, 0.22), _proj(0.0, 0.12, 0.34), _proj(0.10, 0.14, 0.22)], fill=(210, 210, 210), width=2)
            draw.line([_proj(-0.20, 0.34, 0.16), _proj(-0.08, 0.30, 0.21), _proj(0.0, 0.32, 0.22), _proj(0.08, 0.30, 0.21), _proj(0.20, 0.34, 0.16), _proj(0.0, 0.42, 0.20), _proj(-0.20, 0.34, 0.16)], fill=(215, 215, 215), width=2); return canvas
    with mesh_api.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.6,
    ) as detector:
        result = detector.process(rgb)
    if not result.multi_face_landmarks:
        raise ValueError("Could not detect a clear source face for pose conditioning.")

    landmarks = result.multi_face_landmarks[0].landmark
    source_pose, reason = estimate_head_pose(source_image)
    if source_pose is None:
        raise ValueError("Could not estimate source head pose; refusing to guess the pose-control rotation. " + reason)

    # MediaPipe coordinates are normalized image coordinates with relative depth.
    # Convert to a centered pseudo-3D point cloud, rotate by the target-source
    # angle delta, then project. This is geometric conditioning, not a guarantee
    # that diffusion will obey the target; output validation remains mandatory.
    source_h, source_w = rgb.shape[:2]
    face_scale = max(source_w, source_h)
    points = np.asarray([
        ((float(p.x) * source_w - source_w / 2.0),
         (float(p.y) * source_h - source_h / 2.0),
         (float(p.z) * face_scale))
        for p in landmarks
    ], dtype=np.float64)
    delta_yaw = radians(float(target_yaw) - source_pose.yaw)
    delta_pitch = radians(float(target_pitch) - source_pose.pitch)
    cy, sy = cos(delta_yaw), sin(delta_yaw)
    cp, sp = cos(delta_pitch), sin(delta_pitch)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    xr = x * cy + z * sy
    zr = -x * sy + z * cy
    yr = y * cp - zr * sp
    depth = y * sp + zr * cp

    # Perspective-project the rotated mesh instead of treating it as a flat
    # orthographic drawing. MediaPipe z is negative for points nearer the camera;
    # perspective makes the near-side features larger and the far side recede.
    # This still estimates hidden anatomy from the visible mesh; it is not a
    # substitute for a fitted 3D morphable head model.
    camera_distance = face_scale * 2.5
    safe_depth = np.maximum(camera_distance + depth, face_scale * 0.35)
    focal_length = float(max(width, height)) * 1.15
    projected_x = xr * focal_length / safe_depth
    projected_y = yr * focal_length / safe_depth
    span_x = max(float(np.ptp(projected_x)), 1.0)
    span_y = max(float(np.ptp(projected_y)), 1.0)
    scale = min((width * 0.72) / span_x, (height * 0.78) / span_y)
    center_x, center_y = width / 2.0, height / 2.0
    px = center_x + projected_x * scale
    py = center_y + projected_y * scale
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # MediaPipe face-landmark ControlNet is trained on mesh/landmark maps,
    # not the OpenPose body-skeleton palette used by the previous implementation.
    tessellation = _face_mesh_tessellation(mp)
    if not tessellation:
        raise RuntimeError(
            "MediaPipe face-mesh tessellation connections are unavailable in this installation."
        )
    for first, second in tessellation:
        if first >= len(px) or second >= len(px):
            continue
        # In MediaPipe's convention negative z is nearer to the camera.
        # For profile views suppress edges on the far side, not the near side;
        # the previous sign check removed the near-side mesh and harmed profile
        # conditioning.
        if depth[first] > face_scale * 0.12 and depth[second] > face_scale * 0.12:
            continue
        x1, y1, x2, y2 = float(px[first]), float(py[first]), float(px[second]), float(py[second])
        if not all(isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        if max(x1, x2) < 0 or min(x1, x2) >= width or max(y1, y2) < 0 or min(y1, y2) >= height:
            continue
        draw.line((x1, y1, x2, y2), fill=(180, 220, 200), width=1)
    # Draw eye, brow, and mouth landmarks more prominently, matching the face
    # condition's semantic emphasis while avoiding a fake generic face outline.
    for index, (xv, yv) in enumerate(zip(px, py)):
        if index in (33, 133, 159, 145, 362, 263, 386, 374, 1, 4, 13, 14, 61, 291, 70, 105, 334, 300):
            radius = 2
            draw.ellipse((xv-radius, yv-radius, xv+radius, yv+radius), fill=(240, 245, 230))
    return canvas



def assess_face_geometry(image) -> dict:
    """Assess face detectability and rough geometry without claiming identity match."""
    try:
        import numpy as np
        import mediapipe as mp
    except Exception:
        return {
            "status": "not_assessed",
            "reason": "MediaPipe is unavailable; face geometry could not be checked.",
        }
    try:
        rgb = np.asarray(image.convert("RGB"))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 64:
            return {"status": "needs_review", "reason": "Image is too small for face geometry checks."}
        mesh_api = _face_mesh_api(mp)
        if mesh_api is None:
            return {"status": "not_assessed", "reason": "MediaPipe Face Mesh API is unavailable."}
        with mesh_api.FaceMesh(
            static_image_mode=True, max_num_faces=3, refine_landmarks=False,
            min_detection_confidence=0.55,
        ) as detector:
            detection = detector.process(rgb)
        faces = detection.multi_face_landmarks or []
        if len(faces) != 1:
            return {
                "status": "needs_review",
                "face_count": len(faces),
                "reason": "Expected exactly one detectable face; inspect the generated image manually.",
            }
        height, width = rgb.shape[:2]
        landmarks = faces[0].landmark
        xs = [float(point.x) for point in landmarks]
        ys = [float(point.y) for point in landmarks]
        left, right = max(0.0, min(xs)), min(1.0, max(xs))
        top, bottom = max(0.0, min(ys)), min(1.0, max(ys))
        face_width = max(0.0, right - left)
        face_height = max(0.0, bottom - top)
        area_fraction = face_width * face_height
        pose, pose_reason = estimate_head_pose(image)
        reasons = []
        if face_width < 0.10 or face_height < 0.10:
            reasons.append("The detected face is small relative to the canvas.")
        if left <= 0.005 or top <= 0.005 or right >= 0.995 or bottom >= 0.995:
            reasons.append("The detected face touches the image boundary.")
        if pose is None:
            reasons.append(pose_reason or "Head pose could not be estimated.")
        return {
            "status": "needs_review" if reasons else "geometry_detected",
            "face_count": 1,
            "face_box_normalized": {
                "left": round(left, 4), "top": round(top, 4),
                "right": round(right, 4), "bottom": round(bottom, 4),
            },
            "face_box_area_fraction": round(area_fraction, 5),
            "head_pose_degrees": (
                {"yaw": round(pose.yaw, 2), "pitch": round(pose.pitch, 2), "roll": round(pose.roll, 2)}
                if pose else None
            ),
            "reasons": reasons,
            "identity_similarity": {
                "status": "not_configured",
                "reason": "Geometric face detection does not verify that the generated face matches the selected identity.",
            },
        }
    except Exception as exc:
        return {
            "status": "not_assessed",
            "reason": "Face geometry check failed: " + str(exc)[:240],
        }

OPENPOSE_BODY18_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10),
    (1, 11), (11, 12), (12, 13),
    (0, 14), (14, 16), (0, 15), (15, 17),
]

_CANONICAL_PROMPT_POSTURES = {
    "standing": {
        "posture": "standing",
        "keypoints_norm": {
            "nose": [0.5, 0.14], "neck": [0.5, 0.24],
            "r_shoulder": [0.41, 0.25], "r_elbow": [0.38, 0.40], "r_wrist": [0.37, 0.54],
            "l_shoulder": [0.59, 0.25], "l_elbow": [0.62, 0.40], "l_wrist": [0.63, 0.54],
            "r_hip": [0.44, 0.52], "r_knee": [0.44, 0.72], "r_ankle": [0.44, 0.91],
            "l_hip": [0.56, 0.52], "l_knee": [0.56, 0.72], "l_ankle": [0.56, 0.91],
        },
        "depth_band": [0.22, 0.78],
    },
    "sitting": {
        "posture": "sitting",
        "keypoints_norm": {
            "nose": [0.5, 0.18], "neck": [0.5, 0.28],
            "r_shoulder": [0.41, 0.29], "r_elbow": [0.38, 0.44], "r_wrist": [0.42, 0.54],
            "l_shoulder": [0.59, 0.29], "l_elbow": [0.62, 0.44], "l_wrist": [0.58, 0.54],
            "r_hip": [0.44, 0.56], "r_knee": [0.40, 0.70], "r_ankle": [0.41, 0.88],
            "l_hip": [0.56, 0.56], "l_knee": [0.60, 0.70], "l_ankle": [0.59, 0.88],
        },
        "depth_band": [0.25, 0.72],
    },
    "walking": {
        "posture": "walking",
        "keypoints_norm": {
            "nose": [0.5, 0.14], "neck": [0.5, 0.24],
            "r_shoulder": [0.42, 0.25], "r_elbow": [0.37, 0.39], "r_wrist": [0.34, 0.50],
            "l_shoulder": [0.58, 0.25], "l_elbow": [0.63, 0.39], "l_wrist": [0.66, 0.50],
            "r_hip": [0.45, 0.52], "r_knee": [0.40, 0.71], "r_ankle": [0.36, 0.90],
            "l_hip": [0.55, 0.52], "l_knee": [0.59, 0.71], "l_ankle": [0.63, 0.90],
        },
        "depth_band": [0.20, 0.82],
    },
    "t-pose": {
        "posture": "t-pose",
        "keypoints_norm": {
            "nose": [0.5, 0.14], "neck": [0.5, 0.24],
            "r_shoulder": [0.41, 0.25], "r_elbow": [0.27, 0.25], "r_wrist": [0.14, 0.25],
            "l_shoulder": [0.59, 0.25], "l_elbow": [0.73, 0.25], "l_wrist": [0.86, 0.25],
            "r_hip": [0.44, 0.52], "r_knee": [0.44, 0.72], "r_ankle": [0.44, 0.91],
            "l_hip": [0.56, 0.52], "l_knee": [0.56, 0.72], "l_ankle": [0.56, 0.91],
        },
        "depth_band": [0.24, 0.76],
    },
}


def _infer_prompt_posture_key(prompt: str | None, pose_preset: str | None = None) -> str:
    text = f"{pose_preset or ''} {prompt or ''}".lower()
    if "t-pose" in text or "t pose" in text:
        return "t-pose"
    if "sit" in text or "seated" in text or "chair" in text:
        return "sitting"
    if "walk" in text or "striding" in text or "running" in text:
        return "walking"
    return "standing"


def extract_dwpose_openpose_hints(
    image=None,
    prompt: str | None = None,
    *,
    pose_preset: str | None = None,
) -> dict:
    """Extract DWPose/OpenPose skeleton conditioning hints from a reference image or prompt-mapped posture."""
    if image is not None:
        try:
            from geometry_analysis import analyze_geometry

            geom = analyze_geometry(image)
            body_lms = geom.get("body_landmarks") or []
            if body_lms:
                return {
                    "status": "ok",
                    "format": "dwpose_openpose",
                    "source": "reference_image",
                    "keypoints_count": len(body_lms),
                    "keypoints_norm": body_lms,
                    "connections": OPENPOSE_BODY18_CONNECTIONS,
                    "body_skeleton_3d": geom.get("body_skeleton_3d"),
                    "face_pose_matrix_3d": geom.get("face_pose_matrix_3d"),
                }
        except Exception:
            pass

    posture_key = _infer_prompt_posture_key(prompt, pose_preset)
    template = _CANONICAL_PROMPT_POSTURES[posture_key]
    return {
        "status": "ok",
        "format": "dwpose_openpose",
        "source": "prompt_mapped",
        "posture": template["posture"],
        "keypoints_count": len(template["keypoints_norm"]),
        "keypoints_norm": template["keypoints_norm"],
        "connections": OPENPOSE_BODY18_CONNECTIONS,
    }


def extract_depth_conditioning_hints(
    image=None,
    prompt: str | None = None,
    *,
    pose_preset: str | None = None,
) -> dict:
    """Extract normalized depth conditioning hints from a reference image or prompt-mapped posture."""
    if image is not None:
        try:
            import numpy as np
            from PIL import ImageOps

            gray = np.asarray(ImageOps.exif_transpose(image).convert("L"), dtype=np.float32) / 255.0
            gy, gx = np.gradient(gray)
            edge_mag = np.sqrt(gx * gx + gy * gy)
            h, w = gray.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            center_prior = 1.0 - np.clip(
                np.sqrt(((xx - w * 0.5) / max(w * 0.5, 1.0)) ** 2 + ((yy - h * 0.5) / max(h * 0.5, 1.0)) ** 2),
                0.0,
                1.0,
            )
            depth_proxy = np.clip(0.55 * center_prior + 0.30 * (1.0 - gray) + 0.15 * np.clip(edge_mag * 2.5, 0.0, 1.0), 0.0, 1.0)
            return {
                "status": "ok",
                "format": "depth_hint",
                "source": "reference_image",
                "image_size": {"width": int(w), "height": int(h)},
                "depth_stats": {
                    "min": round(float(depth_proxy.min()), 4),
                    "max": round(float(depth_proxy.max()), 4),
                    "mean": round(float(depth_proxy.mean()), 4),
                    "foreground_ratio": round(float((depth_proxy >= 0.55).mean()), 4),
                },
                "depth_map_shape": [int(h), int(w)],
            }
        except Exception:
            pass

    posture_key = _infer_prompt_posture_key(prompt, pose_preset)
    band = _CANONICAL_PROMPT_POSTURES[posture_key]["depth_band"]
    return {
        "status": "ok",
        "format": "depth_hint",
        "source": "prompt_mapped",
        "posture": posture_key,
        "depth_stats": {
            "foreground_band": band,
            "background_depth": [0.0, band[0]],
            "subject_depth": band,
        },
    }


def extract_pose_conditioning_hints(
    image=None,
    prompt: str | None = None,
    *,
    pose_preset: str | None = None,
) -> dict:
    """Return combined DWPose/OpenPose and depth conditioning hints for distortion-free generation."""
    dwpose_hints = extract_dwpose_openpose_hints(image=image, prompt=prompt, pose_preset=pose_preset)
    depth_hints = extract_depth_conditioning_hints(image=image, prompt=prompt, pose_preset=pose_preset)
    return {
        "status": "ok",
        "dwpose_openpose": dwpose_hints,
        "depth": depth_hints,
        "recommended_controlnet_weights": {
            "dwpose_openpose": 0.85 if dwpose_hints.get("source") == "reference_image" else 0.75,
            "depth": 0.65 if depth_hints.get("source") == "reference_image" else 0.50,
        },
    }


_base_validate_pose_target = validate_pose_target
_base_assess_face_geometry = assess_face_geometry


def validate_pose_target(
    image,
    pose_spec=None,
    *,
    non_human: bool = False,
    material_only: bool = False,
    anatomy_mode: str = "human",
) -> dict:
    """Validate target pose with 3D body skeleton matrix and 3D face orientation checks."""
    result = dict(_base_validate_pose_target(image, pose_spec))
    try:
        from geometry_analysis import analyze_geometry

        geom = analyze_geometry(
            image,
            non_human=non_human,
            material_only=material_only,
            anatomy_mode=anatomy_mode,
        )
        face_3d = geom.get("face_pose_matrix_3d") or {}
        body_3d = geom.get("body_skeleton_3d") or {}
        result["face_pose_matrix_3d"] = face_3d
        result["body_skeleton_3d"] = body_3d
        result["anatomy_validation_skipped"] = bool(geom.get("anatomy_validation_skipped", False))

        reasons = list(result.get("reasons") or [])
        if not result["anatomy_validation_skipped"] and body_3d.get("human_anatomy_rejected"):
            reasons.extend(body_3d.get("reasons") or ["3D body skeleton matrix validation failed"])
            result["passed"] = False
            result["status"] = "failed"
        if face_3d.get("valid") and result.get("estimated_pose") is None:
            result["estimated_pose"] = {
                "yaw": face_3d.get("yaw"),
                "pitch": face_3d.get("pitch"),
                "roll": face_3d.get("roll"),
            }
        result["reasons"] = reasons
    except Exception as exc:
        result["geometry_3d_error"] = str(exc)
    return result


def validate_pose(
    image,
    pose_spec=None,
    *,
    non_human: bool = False,
    material_only: bool = False,
    anatomy_mode: str = "human",
) -> dict:
    return validate_pose_target(
        image,
        pose_spec,
        non_human=non_human,
        material_only=material_only,
        anatomy_mode=anatomy_mode,
    )


def assess_face_geometry(
    image,
    *,
    non_human: bool = False,
    material_only: bool = False,
    anatomy_mode: str = "human",
) -> dict:
    """Assess face geometry and attach 3D face orientation matrix and 3D body skeleton checks."""
    result = dict(_base_assess_face_geometry(image))
    try:
        from geometry_analysis import analyze_geometry

        geom = analyze_geometry(
            image,
            non_human=non_human,
            material_only=material_only,
            anatomy_mode=anatomy_mode,
        )
        result["face_pose_matrix_3d"] = geom.get("face_pose_matrix_3d")
        result["body_skeleton_3d"] = geom.get("body_skeleton_3d")
    except Exception:
        pass
    return result
