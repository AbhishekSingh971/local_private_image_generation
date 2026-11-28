"""Sampled-frame quality and identity-consistency checks for generated videos."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import geometry_analysis
import identity_evaluation


def evaluate_video_identity(video_path, reference_images, *, model_path=None, max_frames=8) -> dict:
    """Compare sampled video frames against approved references using the optional ONNX evaluator."""
    if not (model_path or os.environ.get("FACE_IDENTITY_ONNX_MODEL")):
        return {"status": "not_configured", "reason": "No licensed identity ONNX model is configured."}
    path = Path(video_path)
    if not path.is_file():
        return {"status": "not_assessed", "reason": "Generated video file is missing."}
    try:
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image
        from identity_evaluation import evaluate_identity_similarity

        reader = imageio.get_reader(str(path), format="ffmpeg")
        try:
            count = int(reader.count_frames())
            if count < 1:
                return {"status": "not_assessed", "reason": "Video contains no readable frames."}
            indices = np.linspace(0, count - 1, num=min(max(2, int(max_frames)), count), dtype=int)
            reports = []
            for index in sorted(set(int(value) for value in indices)):
                frame = Image.fromarray(reader.get_data(index)).convert("RGB")
                reports.append(evaluate_identity_similarity(reference_images, frame, model_path=model_path))
        finally:
            reader.close()
        scores = [
            float(report["cosine_similarity"])
            for report in reports if report.get("status") == "scored"
        ]
        if len(scores) < 2:
            return {
                "status": "needs_review",
                "sampled_frame_count": len(reports),
                "scored_frame_count": len(scores),
                "reason": "Fewer than two sampled frames had a measurable face identity score.",
                "frames": reports,
            }
        return {
            "status": "scored",
            "sampled_frame_count": len(reports),
            "scored_frame_count": len(scores),
            "mean_cosine_similarity": round(float(np.mean(scores)), 6),
            "minimum_cosine_similarity": round(float(np.min(scores)), 6),
            "maximum_cosine_similarity": round(float(np.max(scores)), 6),
            "standard_deviation": round(float(np.std(scores)), 6),
            "threshold": None,
            "interpretation": "Sampled-frame consistency signal only. Calibrate a release threshold on a private benchmark.",
            "frames": reports,
        }
    except Exception as exc:
        return {
            "status": "not_assessed",
            "reason": "Video identity evaluation failed: " + str(exc)[:240],
        }

def _skip_human_checks_result(check_name: str, *, non_human: bool, material_only: bool) -> dict[str, Any]:
    mode = "material_only" if material_only else "non_human"
    return {
        "status": "skipped",
        "passed": True,
        "skipped": True,
        "skipped_reason": f"Skipped {check_name} because {mode} mode was requested.",
        "reasons": [],
    }


def check_temporal_face_pose_3d(
    sampled_frames: Sequence[dict[str, Any]],
    *,
    non_human: bool = False,
    material_only: bool = False,
    max_pose_delta: float = 25.0,
) -> dict[str, Any]:
    """Check temporal consistency of 3D face pose matrices and [yaw, pitch, roll] across sampled frames."""
    if non_human or material_only:
        return _skip_human_checks_result("3D face pose checks", non_human=non_human, material_only=material_only)

    pose_vectors: list[list[float]] = []
    pose_matrices: list[Any] = []
    reasons: list[str] = []

    for idx, frame in enumerate(sampled_frames):
        pose = frame.get("face_pose")
        if pose is None and "face_landmarks" in frame:
            pose = geometry_analysis.estimate_face_pose_matrix_3d(frame.get("face_landmarks"))
        if pose is None:
            continue
        vec = pose.get("pose_vector") if isinstance(pose, dict) else None
        if not isinstance(pose, dict) or not pose.get("valid") or not isinstance(vec, (list, tuple)) or len(vec) != 3:
            reasons.append(f"Frame {idx}: invalid 3D face pose ({(pose or {}).get('reason') or 'not detected'}).")
            continue
        pose_vectors.append([float(vec[0]), float(vec[1]), float(vec[2])])
        pose_matrices.append(pose.get("matrix"))

    max_yaw_delta = 0.0
    max_pitch_delta = 0.0
    max_roll_delta = 0.0
    for i in range(1, len(pose_vectors)):
        prev_v, curr_v = pose_vectors[i - 1], pose_vectors[i]
        max_yaw_delta = max(max_yaw_delta, abs(curr_v[0] - prev_v[0]))
        max_pitch_delta = max(max_pitch_delta, abs(curr_v[1] - prev_v[1]))
        max_roll_delta = max(max_roll_delta, abs(curr_v[2] - prev_v[2]))

    peak_delta = max(max_yaw_delta, max_pitch_delta, max_roll_delta)
    if peak_delta > max_pose_delta:
        reasons.append(f"Temporal 3D face pose jump {peak_delta:.1f} deg exceeds {max_pose_delta:.1f} deg.")

    return {
        "status": "passed" if not reasons else "failed",
        "passed": len(reasons) == 0,
        "skipped": False,
        "evaluated_frames": len(pose_vectors),
        "pose_vectors": pose_vectors,
        "pose_matrices": pose_matrices,
        "max_pose_delta": round(peak_delta, 3),
        "max_axis_deltas": {
            "yaw": round(max_yaw_delta, 3),
            "pitch": round(max_pitch_delta, 3),
            "roll": round(max_roll_delta, 3),
        },
        "reasons": reasons,
    }


def check_temporal_body_skeleton_3d(
    sampled_frames: Sequence[dict[str, Any]],
    *,
    non_human: bool = False,
    material_only: bool = False,
    max_joint_angle_delta: float = 35.0,
) -> dict[str, Any]:
    """Check temporal consistency of 3D body skeleton joint-angle matrices across sampled frames."""
    if non_human or material_only:
        return _skip_human_checks_result("3D body skeleton checks", non_human=non_human, material_only=material_only)

    joint_matrices: list[dict[str, float]] = []
    reasons: list[str] = []

    for idx, frame in enumerate(sampled_frames):
        skeleton = frame.get("body_skeleton")
        if skeleton is None and "body_world_landmarks" in frame:
            skeleton = geometry_analysis.validate_body_skeleton_3d(
                frame.get("body_world_landmarks"),
                non_human=non_human,
                material_only=material_only,
            )
        if skeleton is None:
            continue
        if not isinstance(skeleton, dict) or not skeleton.get("valid") or skeleton.get("human_anatomy_rejected"):
            skel_reasons = (skeleton or {}).get("reasons") if isinstance(skeleton, dict) else None
            detail = "; ".join(str(r) for r in skel_reasons) if isinstance(skel_reasons, list) and skel_reasons else "invalid skeleton"
            reasons.append(f"Frame {idx}: 3D body skeleton failed ({detail}).")
            continue
        matrix = skeleton.get("joint_angle_matrix")
        if isinstance(matrix, dict):
            joint_matrices.append({str(k): float(v) for k, v in matrix.items() if isinstance(v, (int, float))})

    max_delta = 0.0
    for i in range(1, len(joint_matrices)):
        prev_m, curr_m = joint_matrices[i - 1], joint_matrices[i]
        for joint, angle in curr_m.items():
            if joint in prev_m:
                max_delta = max(max_delta, abs(angle - prev_m[joint]))

    if max_delta > max_joint_angle_delta:
        reasons.append(f"Temporal 3D body joint-angle delta {max_delta:.1f} deg exceeds {max_joint_angle_delta:.1f} deg.")

    return {
        "status": "passed" if not reasons else "failed",
        "passed": len(reasons) == 0,
        "skipped": False,
        "evaluated_frames": len(joint_matrices),
        "joint_angle_matrices": joint_matrices,
        "max_joint_angle_delta": round(max_delta, 3),
        "reasons": reasons,
    }


def check_temporal_identity_consistency(
    sampled_frames: Sequence[dict[str, Any]],
    *,
    reference_images: Sequence[Any] | None = None,
    model_path: str | Path | None = None,
    non_human: bool = False,
    material_only: bool = False,
    min_similarity: float = 0.55,
    max_similarity_drop: float = 0.20,
) -> dict[str, Any]:
    """Check temporal face identity similarity consistency across sampled video frames."""
    if non_human or material_only:
        return _skip_human_checks_result("identity-consistency checks", non_human=non_human, material_only=material_only)

    scores: list[float] = []
    reasons: list[str] = []

    for idx, frame in enumerate(sampled_frames):
        score: float | None = None
        for key in ("cosine_similarity", "identity_similarity", "score"):
            val = frame.get(key)
            if isinstance(val, (int, float)):
                score = float(val)
                break
        if score is None and reference_images is not None and frame.get("image") is not None:
            report = identity_evaluation.evaluate_identity_similarity(
                reference_images,
                frame.get("image"),
                model_path=model_path,
            )
            if isinstance(report, dict):
                val = report.get("cosine_similarity") or report.get("similarity") or report.get("score")
                if isinstance(val, (int, float)):
                    score = float(val)
                elif report.get("status") not in (None, "ok", "scored", "not_configured", "insufficient_references"):
                    reasons.append(f"Frame {idx}: identity evaluation failed ({report.get('reason') or report.get('status')}).")
        if score is not None:
            scores.append(score)

    min_score = min(scores) if scores else None
    max_drop = max((abs(scores[i] - scores[i - 1]) for i in range(1, len(scores))), default=0.0)

    if min_score is not None and min_score < min_similarity:
        reasons.append(f"Minimum frame identity similarity {min_score:.3f} is below {min_similarity:.3f}.")
    if max_drop > max_similarity_drop:
        reasons.append(f"Frame-to-frame identity similarity drop {max_drop:.3f} exceeds {max_similarity_drop:.3f}.")

    return {
        "status": "passed" if not reasons else "failed",
        "passed": len(reasons) == 0,
        "skipped": False,
        "evaluated_frames": len(scores),
        "scores": [round(s, 4) for s in scores],
        "min_similarity": round(min_score, 4) if min_score is not None else None,
        "max_similarity_drop": round(max_drop, 4),
        "reasons": reasons,
    }


def evaluate_video_temporal_3d(
    sampled_frames: Sequence[dict[str, Any]],
    *,
    reference_images: Sequence[Any] | None = None,
    model_path: str | Path | None = None,
    non_human: bool = False,
    material_only: bool = False,
    max_pose_delta: float = 25.0,
    max_joint_angle_delta: float = 35.0,
    min_similarity: float = 0.55,
    max_similarity_drop: float = 0.20,
) -> dict[str, Any]:
    """Run temporal 3D face pose, 3D body skeleton, and identity-consistency checks on sampled frames."""
    if not sampled_frames:
        return {
            "status": "failed",
            "passed": False,
            "skipped_human_checks": bool(non_human or material_only),
            "frame_count": 0,
            "reasons": ["No sampled video frames were provided."],
        }

    face_pose = check_temporal_face_pose_3d(
        sampled_frames,
        non_human=non_human,
        material_only=material_only,
        max_pose_delta=max_pose_delta,
    )
    body_skeleton = check_temporal_body_skeleton_3d(
        sampled_frames,
        non_human=non_human,
        material_only=material_only,
        max_joint_angle_delta=max_joint_angle_delta,
    )
    identity = check_temporal_identity_consistency(
        sampled_frames,
        reference_images=reference_images,
        model_path=model_path,
        non_human=non_human,
        material_only=material_only,
        min_similarity=min_similarity,
        max_similarity_drop=max_similarity_drop,
    )

    skipped = bool(non_human or material_only)
    reasons = [*face_pose["reasons"], *body_skeleton["reasons"], *identity["reasons"]]
    return {
        "status": "skipped" if skipped else ("passed" if not reasons else "failed"),
        "passed": len(reasons) == 0,
        "skipped_human_checks": skipped,
        "frame_count": len(sampled_frames),
        "face_pose_3d": face_pose,
        "body_skeleton_3d": body_skeleton,
        "identity_consistency": identity,
        "reasons": reasons,
    }
    
