"""Tests for SAM 3D Body (MHR70) 3D pose ingestion and calibrated reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from myosuite_shadow.biomechanics.camera import PinholeCamera
from myosuite_shadow.tracking import (
    MHR70_JOINT_NAMES,
    SAM3D_BODY_NUM_KEYPOINTS,
    RawFrameWriter,
    Registration,
    Sam3DBodyPose,
    fit_registration,
    read_frames,
    read_sam3d_body,
    reconstruct_sam3d_body,
)


def _calibrated_camera() -> PinholeCamera:
    intrinsic = np.array(
        [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=float
    )
    rot = Rotation.from_euler("xyz", [12.0, -8.0, 5.0], degrees=True).as_matrix()
    trans = np.array([0.15, -0.10, 0.25], dtype=float)
    return PinholeCamera(
        intrinsic=intrinsic,
        rotation=rot,
        translation=trans,
        calibration_id="cam_front_01",
    )


def _synthetic_world_mhr70() -> np.ndarray:
    rng = np.random.default_rng(42)
    offsets = rng.uniform(-0.25, 0.25, size=(SAM3D_BODY_NUM_KEYPOINTS, 3))
    center = np.array([0.1, -0.05, 1.85], dtype=float)
    return center + offsets


def test_read_and_reconstruct_sam3d_body_exact_world_recovery(tmp_path: Path) -> None:
    camera = _calibrated_camera()
    world_pts = _synthetic_world_mhr70()
    cam_pts = world_pts @ camera.rotation.T + camera.translation
    cam_t = cam_pts.mean(axis=0)
    local_pts = cam_pts - cam_t
    px_pts = camera.project(world_pts)

    export = {
        "num_keypoints": 70,
        "image_size": [720, 1280],
        "frames": [
            {
                "image_name": "frame_0001.png",
                "instances": [
                    {
                        "person_id": "distractor",
                        "pred_keypoints_3d": np.zeros((70, 3)).tolist(),
                        "pred_cam_t": [0.0, 0.0, 2.0],
                    },
                    {
                        "person_id": "subj_01",
                        "pred_keypoints_3d": local_pts.tolist(),
                        "pred_cam_t": cam_t.tolist(),
                        "pred_keypoints_2d": px_pts.tolist(),
                        "keypoint_scores": np.full(70, 0.92).tolist(),
                        "focal_length": 900.0,
                    },
                ],
            },
            {
                "image_name": "frame_0002.png",
                "instances": [],
            },
        ],
    }
    json_path = tmp_path / "sam3d_predictions.json"
    json_path.write_text(json.dumps(export), encoding="utf-8")

    poses = list(
        read_sam3d_body(
            json_path,
            camera_id="cam_front_01",
            person_id="subj_01",
            timestamps={"frame_0001.png": 1.25, "frame_0002.png": 1.30},
            instance_indices={"frame_0001.png": 1, "frame_0002.png": None},
            capture_unix={
                "frame_0001.png": 1700000001.25,
                "frame_0002.png": 1700000001.30,
            },
        )
    )
    assert len(poses) == 2
    assert len(poses[0].positions_cam_m) == 70
    assert poses[1].positions_cam_m == {}

    frame = reconstruct_sam3d_body(
        poses[0],
        camera,
        max_reprojection_px=1.0,
    )
    assert frame.source_id == "sam3d_body"
    assert frame.person_id == "subj_01"
    assert frame.coordinate_frame == "camera_world"
    assert frame.capture_unix == pytest.approx(1700000001.25)
    assert len(frame.positions) == 70

    recovered = np.array([frame.positions[n] for n in MHR70_JOINT_NAMES])
    np.testing.assert_allclose(recovered, world_pts, atol=1e-10)

    # Round-trip through canonical JSONL writer and rigid Registration
    model_rot = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    model_trans = np.array([0.5, -0.2, 0.8], dtype=float)
    target_pts = world_pts @ model_rot.T + model_trans
    reg: Registration = fit_registration(
        world_pts[:6], target_pts[:6], source_frame="camera_world"
    )
    reg_frame = reg.apply(frame)
    assert reg_frame.coordinate_frame == "model_world"

    jsonl = tmp_path / "canonical.jsonl"
    with RawFrameWriter(jsonl) as writer:
        writer.write(reg_frame)
    loaded = list(read_frames(jsonl))
    assert len(loaded) == 1
    np.testing.assert_allclose(
        loaded[0].positions["right_wrist"],
        target_pts[MHR70_JOINT_NAMES.index("right_wrist")],
        atol=1e-10,
    )


def test_focal_length_depth_rescaling_and_reprojection_rejection() -> None:
    camera = _calibrated_camera()
    world_pts = _synthetic_world_mhr70()
    cam_pts = world_pts @ camera.rotation.T + camera.translation
    cam_t_true = cam_pts.mean(axis=0)
    local_pts = cam_pts - cam_t_true

    # Simulate SAM 3D Body run with assumed focal length 1800 px (2x calibrated 900 px)
    cam_t_assumed = cam_t_true.copy()
    cam_t_assumed[2] *= 2.0

    px_pts = camera.project(world_pts)
    bad_px = {n: px_pts[i].copy() for i, n in enumerate(MHR70_JOINT_NAMES)}
    bad_px["nose"] = bad_px["nose"] + np.array([45.0, 0.0])

    scores = {n: 0.95 for n in MHR70_JOINT_NAMES}
    scores["left_ankle"] = 0.2

    pose = Sam3DBodyPose(
        time_s=0.5,
        camera_id="cam_front_01",
        person_id="subj_02",
        sequence=0,
        positions_cam_m={n: local_pts[i] for i, n in enumerate(MHR70_JOINT_NAMES)},
        confidence=scores,
        cam_translation_m=cam_t_assumed,
        positions_px=bad_px,
        focal_length_px=1800.0,
    )
    frame = reconstruct_sam3d_body(
        pose,
        camera,
        min_confidence=0.5,
        rescale_depth_by_intrinsics=True,
        max_reprojection_px=5.0,
    )
    assert "nose" not in frame.positions
    assert "left_ankle" not in frame.positions
    assert "nose" in frame.metadata["reconstruction_rejections"]
    assert "left_ankle" in frame.metadata["reconstruction_rejections"]
    assert len(frame.positions) == 68
    np.testing.assert_allclose(
        frame.positions["right_index_tip"],
        world_pts[MHR70_JOINT_NAMES.index("right_index_tip")],
        atol=1e-10,
    )


def test_read_sam3d_body_rejects_unreviewed_or_malformed_exports(
    tmp_path: Path,
) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(
            {
                "num_keypoints": 70,
                "image_size": [720, 1280],
                "frames": [{"image_name": "img0.png", "instances": []}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="explicit timestamp and person assignment"):
        list(
            read_sam3d_body(
                bad_path,
                camera_id="cam0",
                person_id="p0",
                timestamps={},
                instance_indices={},
            )
        )

    wrong_kp = tmp_path / "wrong_kp.json"
    wrong_kp.write_text(
        json.dumps({"num_keypoints": 17, "image_size": [720, 1280], "frames": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="70-keypoint"):
        list(
            read_sam3d_body(
                wrong_kp,
                camera_id="cam0",
                person_id="p0",
                timestamps={},
                instance_indices={},
            )
        )
