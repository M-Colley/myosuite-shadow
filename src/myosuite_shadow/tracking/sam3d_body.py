"""Read SAM 3D Body 70-keypoint (MHR70) exports and reconstruct metric poses."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from myosuite_shadow.biomechanics.camera import PinholeCamera

from .frames import TrackerFrame, _clean_json, _finite, _vectors

MHR70_JOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_big_toe_tip",
    "left_small_toe_tip",
    "left_heel",
    "right_big_toe_tip",
    "right_small_toe_tip",
    "right_heel",
    "right_thumb_tip",
    "right_thumb_first_joint",
    "right_thumb_second_joint",
    "right_thumb_third_joint",
    "right_index_tip",
    "right_index_first_joint",
    "right_index_second_joint",
    "right_index_third_joint",
    "right_middle_tip",
    "right_middle_first_joint",
    "right_middle_second_joint",
    "right_middle_third_joint",
    "right_ring_tip",
    "right_ring_first_joint",
    "right_ring_second_joint",
    "right_ring_third_joint",
    "right_pinky_tip",
    "right_pinky_first_joint",
    "right_pinky_second_joint",
    "right_pinky_third_joint",
    "right_wrist",
    "left_thumb_tip",
    "left_thumb_first_joint",
    "left_thumb_second_joint",
    "left_thumb_third_joint",
    "left_index_tip",
    "left_index_first_joint",
    "left_index_second_joint",
    "left_index_third_joint",
    "left_middle_tip",
    "left_middle_first_joint",
    "left_middle_second_joint",
    "left_middle_third_joint",
    "left_ring_tip",
    "left_ring_first_joint",
    "left_ring_second_joint",
    "left_ring_third_joint",
    "left_pinky_tip",
    "left_pinky_first_joint",
    "left_pinky_second_joint",
    "left_pinky_third_joint",
    "left_wrist",
    "left_olecranon",
    "right_olecranon",
    "left_cubital_fossa",
    "right_cubital_fossa",
    "left_acromion",
    "right_acromion",
    "neck",
)

SAM3D_BODY_NUM_KEYPOINTS = len(MHR70_JOINT_NAMES)


def _vector3(value: Any, name: str) -> np.ndarray:
    arr = np.array(value, dtype=float, copy=True)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 3D vector")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class Sam3DBodyPose:
    """One reviewed person's MHR70 3D pose in camera coordinates (+X, +Y, +Z).

    ``positions_cam_m`` holds local MHR70 joint offsets (or already-translated
    camera-frame joints when ``cam_translation_m`` is zero). ``cam_translation_m``
    is the person's root translation in camera metres estimated under
    ``focal_length_px`` (when recorded). Use :func:`reconstruct_sam3d_body`
    with a calibrated :class:`PinholeCamera` to obtain a world-frame
    :class:`TrackerFrame`.
    """

    time_s: float
    camera_id: str
    person_id: str
    sequence: int
    positions_cam_m: dict[str, np.ndarray]
    confidence: dict[str, float]
    cam_translation_m: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=float)
    )
    positions_px: dict[str, np.ndarray] = field(default_factory=dict)
    focal_length_px: float | None = None
    capture_unix: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _finite(self.time_s, "time_s"))
        if not self.camera_id or not self.person_id:
            raise ValueError("camera_id and stable person_id are required")
        if (
            isinstance(self.sequence, bool)
            or not isinstance(self.sequence, int)
            or self.sequence < 0
        ):
            raise ValueError("sequence must be a nonnegative integer")
        pts3d = _vectors(self.positions_cam_m, 3, "positions_cam_m")
        if set(self.confidence) != set(pts3d):
            raise ValueError("each 3D point must have a confidence")
        scores = {n: _finite(c, "confidence") for n, c in self.confidence.items()}
        if any(not 0.0 <= c <= 1.0 for c in scores.values()):
            raise ValueError("confidence must be within [0, 1]")
        pts2d = _vectors(self.positions_px, 2, "positions_px")
        if set(pts2d) - set(pts3d):
            raise ValueError("positions_px keys must be a subset of positions_cam_m")
        cam_t = _vector3(self.cam_translation_m, "cam_translation_m")
        if self.focal_length_px is not None:
            fl = _finite(self.focal_length_px, "focal_length_px")
            if fl <= 0.0:
                raise ValueError("focal_length_px must be positive")
            object.__setattr__(self, "focal_length_px", fl)
        if self.capture_unix is not None:
            object.__setattr__(
                self, "capture_unix", _finite(self.capture_unix, "capture_unix")
            )
        object.__setattr__(self, "positions_cam_m", pts3d)
        object.__setattr__(self, "confidence", scores)
        object.__setattr__(self, "positions_px", pts2d)
        object.__setattr__(self, "cam_translation_m", cam_t)
        object.__setattr__(self, "metadata", _clean_json(self.metadata))

    def record(self) -> dict[str, Any]:
        """Return the observation and export metadata for session auditing."""
        return {
            "time_s": self.time_s,
            "camera_id": self.camera_id,
            "person_id": self.person_id,
            "sequence": self.sequence,
            "positions_cam_m": {n: p.tolist() for n, p in self.positions_cam_m.items()},
            "confidence": dict(self.confidence),
            "cam_translation_m": self.cam_translation_m.tolist(),
            "positions_px": {n: p.tolist() for n, p in self.positions_px.items()},
            "focal_length_px": self.focal_length_px,
            "capture_unix": self.capture_unix,
            "metadata": copy.deepcopy(self.metadata),
        }


def read_sam3d_body(
    path: str | Path,
    *,
    camera_id: str,
    person_id: str,
    timestamps: Mapping[str, float],
    instance_indices: Mapping[str, int | None],
    capture_unix: Mapping[str, float] | None = None,
) -> Iterator[Sam3DBodyPose]:
    """Read an aggregate SAM 3D Body MHR70 JSON export.

    Args:
        path: Path to aggregate JSON containing ``num_keypoints == 70``,
            ``image_size`` ``[height, width]``, and ``frames``.
        camera_id: Identifier of the calibrated camera stream.
        person_id: Stable subject identifier across the session.
        timestamps: Explicit map from ``image_name`` to monotonic session seconds.
        instance_indices: Reviewed map from ``image_name`` to instance index
            (or ``None`` when the subject is absent).
        capture_unix: Optional map from ``image_name`` to measured Unix capture times.

    Yields:
        Validated :class:`Sam3DBodyPose` observations in frame order.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        payload.get("num_keypoints", SAM3D_BODY_NUM_KEYPOINTS)
        != SAM3D_BODY_NUM_KEYPOINTS
    ):
        raise ValueError("expected SAM 3D Body 70-keypoint (MHR70) aggregate export")
    if not isinstance(payload.get("frames"), list):
        raise ValueError("expected 'frames' list in SAM 3D Body export")
    image_size = np.asarray(payload.get("image_size"), dtype=float)
    if (
        image_size.shape != (2,)
        or not np.isfinite(image_size).all()
        or np.any(image_size <= 0)
    ):
        raise ValueError("image_size must be positive [height, width]")

    seen: set[str] = set()
    for sequence, record in enumerate(payload["frames"]):
        image = record["image_name"]
        if image in seen:
            raise ValueError(f"duplicate SAM 3D Body image_name {image!r}")
        seen.add(image)
        if image not in timestamps or image not in instance_indices:
            raise ValueError(
                f"{image} needs an explicit timestamp and person assignment"
            )
        index = instance_indices[image]
        pts3d: dict[str, np.ndarray] = {}
        scores: dict[str, float] = {}
        pts2d: dict[str, np.ndarray] = {}
        cam_t = np.zeros(3, dtype=float)
        focal: float | None = None
        raw = None

        if index is not None:
            instances = record["instances"]
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(instances)
            ):
                raise ValueError(f"invalid identity assignment for {image}")
            raw = instances[index]
            if raw.get("person_id", person_id) != person_id:
                raise ValueError("SAM 3D Body person identity changed")

            kp3d_raw = raw.get("pred_keypoints_3d", raw.get("keypoints_3d"))
            if kp3d_raw is None:
                raise ValueError(f"missing pred_keypoints_3d in {image}")
            kp3d = np.asarray(kp3d_raw, dtype=float)
            if (
                kp3d.shape != (SAM3D_BODY_NUM_KEYPOINTS, 3)
                or not np.isfinite(kp3d).all()
            ):
                raise ValueError("pred_keypoints_3d must be finite (70, 3)")

            raw_scores = raw.get("keypoint_scores", raw.get("confidence"))
            if raw_scores is None:
                score_arr = np.ones(SAM3D_BODY_NUM_KEYPOINTS, dtype=float)
            else:
                score_arr = np.asarray(raw_scores, dtype=float)
                if (
                    score_arr.shape != (SAM3D_BODY_NUM_KEYPOINTS,)
                    or not np.isfinite(score_arr).all()
                ):
                    raise ValueError("keypoint_scores must be finite (70,)")

            cam_t_raw = raw.get("pred_cam_t", raw.get("cam_t"))
            if cam_t_raw is not None:
                cam_t = _vector3(cam_t_raw, "pred_cam_t")

            focal_raw = raw.get("focal_length", record.get("focal_length"))
            if focal_raw is not None:
                focal = _finite(focal_raw, "focal_length")

            for i, name in enumerate(MHR70_JOINT_NAMES):
                pts3d[name] = kp3d[i]
                scores[name] = float(np.clip(score_arr[i], 0.0, 1.0))

            kp2d_raw = raw.get("pred_keypoints_2d", raw.get("keypoints_2d"))
            if kp2d_raw is not None:
                uv = np.asarray(kp2d_raw, dtype=float)
                if (
                    uv.shape != (SAM3D_BODY_NUM_KEYPOINTS, 2)
                    or not np.isfinite(uv).all()
                ):
                    raise ValueError("pred_keypoints_2d must be finite (70, 2)")
                for i, name in enumerate(MHR70_JOINT_NAMES):
                    if (
                        0.0 <= uv[i, 0] < image_size[1]
                        and 0.0 <= uv[i, 1] < image_size[0]
                    ):
                        pts2d[name] = uv[i]

        yield Sam3DBodyPose(
            time_s=timestamps[image],
            camera_id=camera_id,
            person_id=person_id,
            sequence=sequence,
            positions_cam_m=pts3d,
            confidence=scores,
            cam_translation_m=cam_t,
            positions_px=pts2d,
            focal_length_px=focal,
            capture_unix=None if capture_unix is None else capture_unix[image],
            metadata={
                "image_name": image,
                "image_size": image_size.tolist(),
                "instance_index": index,
                "raw_instance": raw,
            },
        )


def reconstruct_sam3d_body(
    pose: Sam3DBodyPose,
    camera: PinholeCamera,
    *,
    source_id: str = "sam3d_body",
    coordinate_frame: str = "camera_world",
    min_confidence: float = 0.5,
    add_cam_translation: bool = True,
    rescale_depth_by_intrinsics: bool = True,
    max_reprojection_px: float | None = 15.0,
) -> TrackerFrame:
    """Transform a :class:`Sam3DBodyPose` into calibrated metric world coordinates.

    Args:
        pose: Reviewed single-frame SAM 3D Body observation.
        camera: Measured :class:`PinholeCamera` calibration for ``pose.camera_id``.
        source_id: Canonical tracker ``source_id`` on the output frame.
        coordinate_frame: Output coordinate frame label matching ``camera``.
        min_confidence: Minimum landmark confidence retained in ``[0, 1]``.
        add_cam_translation: Add ``pose.cam_translation_m`` to local joint offsets.
        rescale_depth_by_intrinsics: When ``pose.focal_length_px`` is recorded,
            rescale ``cam_translation_m[2]`` by ``mean(fx, fy) / focal_length_px``.
        max_reprojection_px: Optional pixel tolerance against ``pose.positions_px``
            when 2D keypoints are available; ``None`` disables pixel gating.

    Returns:
        Calibrated :class:`TrackerFrame` with MHR70 joint positions in metres.
    """
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be within [0, 1]")
    if max_reprojection_px is not None and (
        not np.isfinite(max_reprojection_px) or max_reprojection_px <= 0.0
    ):
        raise ValueError("max_reprojection_px must be positive when provided")

    cam_t = np.array(pose.cam_translation_m, dtype=float, copy=True)
    focal_scale = 1.0
    if (
        add_cam_translation
        and rescale_depth_by_intrinsics
        and pose.focal_length_px is not None
    ):
        fx = float(camera.intrinsic[0, 0])
        fy = float(camera.intrinsic[1, 1])
        focal_scale = 0.5 * (fx + fy) / pose.focal_length_px
        cam_t[2] *= focal_scale

    positions: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    reprojection_px: dict[str, float] = {}
    rejected: dict[str, str] = {}

    for name, local_pt in pose.positions_cam_m.items():
        conf = pose.confidence[name]
        if conf < min_confidence or conf <= 0.0:
            rejected[name] = "low confidence"
            continue
        p_cam = local_pt + cam_t if add_cam_translation else local_pt
        if p_cam[2] <= 0.0:
            rejected[name] = "non-positive camera Z depth"
            continue
        p_world = (p_cam - camera.translation) @ camera.rotation
        if max_reprojection_px is not None and name in pose.positions_px:
            uv_proj = camera.project(p_world)
            err = float(np.linalg.norm(uv_proj - pose.positions_px[name]))
            reprojection_px[name] = err
            if err > max_reprojection_px:
                rejected[name] = f"reprojection error {err:.2f} px exceeds limit"
                continue
        positions[name] = p_world
        scores[name] = conf

    return TrackerFrame(
        time_s=pose.time_s,
        source_id=source_id,
        sequence=pose.sequence,
        person_id=pose.person_id,
        positions=positions,
        confidence=scores,
        position_tracked={n: True for n in positions},
        time_kind="capture",
        capture_unix=pose.capture_unix,
        coordinate_frame=coordinate_frame,
        metadata={
            "method": "calibrated_sam3d_body_mhr70",
            "pose": pose.record(),
            "calibration": camera.record(),
            "focal_depth_scale": focal_scale,
            "reprojection_px": reprojection_px,
            "reconstruction_rejections": rejected,
        },
    )
