"""Phase 1-6 pipeline orchestration helpers."""

from __future__ import annotations

from typing import Any, Sequence

import compute_routing
import geometry_analysis
import identity_evaluation
import pose_validation
import video_quality


def resolve_auto_compute_backend(
    gpu_enabled: bool,
    requested: str | None = None,
    local_gpu_available: bool = False,
    cloud_gpu_available: bool = False,
) -> str:
    """Resolve the compute backend using compute_routing.select_generation_backend."""
    return compute_routing.select_generation_backend(
        gpu_enabled,
        requested,
        local_gpu_available=bool(local_gpu_available),
        cloud_gpu_available=bool(cloud_gpu_available),
    )


def prepare_generation_context(
    prompt: str,
    face_profile_id: str | None = None,
    body_profile_id: str | None = None,
    posture_image: Any = None,
    pose_control: Any = None,
    non_human_material_only: bool = False,
) -> dict[str, Any]:
    """Prepare generation context while preserving prompt verbatim and extracting pose hints."""
    pose_hints: dict[str, Any] | None = None
    if posture_image is not None or pose_control is not None:
        pose_image = (
            posture_image
            if posture_image is not None
            else (pose_control if not isinstance(pose_control, str) else None)
        )
        pose_preset = pose_control if isinstance(pose_control, str) else None
        pose_hints = pose_validation.extract_pose_conditioning_hints(
            image=pose_image,
            prompt=prompt,
            pose_preset=pose_preset,
        )

    return {
        "prompt": prompt,
        "face_profile_id": face_profile_id,
        "body_profile_id": body_profile_id,
        "posture_image": posture_image,
        "pose_control": pose_control,
        "pose_hints": pose_hints,
        "has_pose_conditioning": pose_hints is not None,
        "non_human_material_only": bool(non_human_material_only),
    }


def evaluate_image_output(
    generated_image: Any,
    reference_images: Sequence[Any] | None = None,
    body_reference_images: Sequence[Any] | None = None,
    face_profile_selected: bool = False,
    body_profile_selected: bool = False,
    non_human_material_only: bool = False,
) -> dict[str, Any]:
    """Run geometry analysis and identity evaluation on a generated image."""
    is_non_human = bool(non_human_material_only)
    geometry = geometry_analysis.analyze_geometry(
        generated_image,
        non_human=is_non_human,
        material_only=is_non_human,
        anatomy_mode="material_only" if is_non_human else "human",
    )
    identity = identity_evaluation.evaluate_identity_similarity(
        reference_images,
        generated_image,
        body_reference_images=body_reference_images,
        face_profile_selected=bool(face_profile_selected),
        body_profile_selected=bool(body_profile_selected),
        non_human=is_non_human,
        material_only=is_non_human,
    )
    geometry_ok = geometry.get("status") in ("ok", "pass", "passed", "skipped") or bool(
        geometry.get("passed", True)
    )
    identity_ok = identity.get("status") in ("ok", "pass", "passed", "skipped") or bool(
        identity.get("passed", True)
    )
    return {
        "status": "ok" if (geometry_ok and identity_ok) else "review",
        "passed": bool(geometry_ok and identity_ok),
        "non_human_material_only": is_non_human,
        "skipped_human_checks": is_non_human,
        "geometry": geometry,
        "identity": identity,
    }


def evaluate_video_output(
    sampled_frames: Sequence[dict[str, Any]],
    reference_images: Sequence[Any] | None = None,
    non_human_material_only: bool = False,
) -> dict[str, Any]:
    """Evaluate sampled video frames using video_quality.evaluate_video_temporal_3d."""
    is_non_human = bool(non_human_material_only)
    return video_quality.evaluate_video_temporal_3d(
        sampled_frames,
        reference_images=reference_images,
        non_human=is_non_human,
        material_only=is_non_human,
    )


def generate_sam2_auto_mask(
    image: Any,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Attempt SAM 2 segmentation if installed, otherwise return a structured fallback error."""
    try:
        import sam2  # type: ignore[import-not-found]  # noqa: F401
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "status": "unavailable",
            "ok": False,
            "error": "sam2_not_installed",
            "message": f"SAM 2 package is not installed: {exc}",
            "masks": [],
            "mask": None,
            "prompt": prompt,
        }

    try:
        generator = SAM2AutomaticMaskGenerator.from_pretrained("facebook/sam2-hiera-large")
        masks = generator.generate(image)
        return {
            "status": "ok",
            "ok": True,
            "error": None,
            "masks": masks,
            "mask": masks[0] if masks else None,
            "prompt": prompt,
        }
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        return {
            "status": "unavailable",
            "ok": False,
            "error": "sam2_weights_unavailable",
            "message": f"SAM 2 weights or runtime unavailable: {exc}",
            "masks": [],
            "mask": None,
            "prompt": prompt,
        }
