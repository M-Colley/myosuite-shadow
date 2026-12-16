"""Tests for Blackwell SAM 3D Body runtime, cabin stabilization, and smoothers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from myosuite_shadow.tracking.cabin_capture import (
    CabinExtrinsicStabilizer,
    OneEuroPoseFilter,
    Sam3DBodyRuntime,
    Sam3DBodyRuntimeConfig,
    rts_smooth_tracker_frames,
    select_runtime_device_and_attention,
)
from myosuite_shadow.tracking.frames import TrackerFrame
from myosuite_shadow.tracking.sam3d_body import SAM3D_BODY_NUM_KEYPOINTS


def test_blackwell_sm120_selects_sdpa_and_bfloat16() -> None:
    cfg = Sam3DBodyRuntimeConfig()
    profile = select_runtime_device_and_attention(
        cfg,
        cuda_available=True,
        device_capability=(12, 0),
        mps_available=False,
        flash_attn_installed=True,
    )
    assert profile["device"] == "cuda"
    assert profile["dtype"] == "bfloat16"
    assert profile["is_blackwell_sm120_plus"] is True
    assert profile["attention_backend"] == "sdpa"

    hopper_profile = select_runtime_device_and_attention(
        cfg,
        cuda_available=True,
        device_capability=(9, 0),
        mps_available=False,
        flash_attn_installed=True,
    )
    assert hopper_profile["attention_backend"] == "flash_attn_2"


def test_sam3d_runtime_converts_raw_predictions_to_mhr70_pose() -> None:
    rng = np.random.default_rng(4)
    kp3d = rng.normal(0.0, 0.25, size=(SAM3D_BODY_NUM_KEYPOINTS, 3))
    kp2d = rng.uniform(50.0, 400.0, size=(SAM3D_BODY_NUM_KEYPOINTS, 2))
    scores = rng.uniform(0.7, 0.99, size=(SAM3D_BODY_NUM_KEYPOINTS,))

    runtime = Sam3DBodyRuntime(
        Sam3DBodyRuntimeConfig(camera_id="sim_rgb0", person_id="subj_07"),
        predictor=lambda img: {
            "keypoints_3d": kp3d,
            "cam_t": np.array([0.05, -0.02, 1.45]),
            "keypoints_2d": kp2d,
            "confidence": scores,
            "focal_length_px": 920.0,
        },
    )
    dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = runtime.infer_frame(dummy_rgb, time_s=0.125)
    assert pose.camera_id == "sim_rgb0"
    assert pose.person_id == "subj_07"
    assert len(pose.positions_cam_m) == SAM3D_BODY_NUM_KEYPOINTS
    assert pose.focal_length_px == pytest.approx(920.0)


def test_cabin_extrinsic_stabilizer_cancels_platform_tilt_and_translation() -> None:
    fiducials_cabin = {
        "tag_tl": np.array([0.60, 0.35, 1.25]),
        "tag_tr": np.array([0.60, -0.35, 1.25]),
        "tag_bl": np.array([0.55, 0.35, 0.70]),
        "tag_br": np.array([0.55, -0.35, 0.70]),
    }
    stabilizer = CabinExtrinsicStabilizer(fiducials_cabin)

    true_cabin_joints = {
        "neck": np.array([0.02, 0.0, 1.12]),
        "right_wrist": np.array([0.38, -0.18, 0.88]),
        "right_index_tip": np.array([0.48, -0.12, 0.91]),
    }
    true_cabin_ori = {
        "right_wrist": Rotation.from_euler(
            "xyz", [10.0, -15.0, 25.0], degrees=True
        ).as_quat()
    }

    # Simulate camera viewing cabin pitched by 18 deg, rolled by -11 deg, and shifted
    r_cam_from_cabin = Rotation.from_euler("xyz", [-11.0, 18.0, 7.0], degrees=True)
    t_cam_from_cabin = np.array([0.14, -0.09, 1.65])

    obs_fiducials = {
        k: r_cam_from_cabin.apply(p) + t_cam_from_cabin
        for k, p in fiducials_cabin.items()
    }
    obs_joints = {
        k: r_cam_from_cabin.apply(p) + t_cam_from_cabin
        for k, p in true_cabin_joints.items()
    }
    obs_ori = {
        k: (r_cam_from_cabin * Rotation.from_quat(q)).as_quat()
        for k, q in true_cabin_ori.items()
    }

    raw_frame = TrackerFrame(
        time_s=1.0,
        source_id="sam3d_cam0",
        sequence=5,
        person_id="p01",
        positions=obs_joints,
        orientations=obs_ori,
        coordinate_frame="camera",
    )
    stabilized = stabilizer.stabilize_frame(raw_frame, obs_fiducials)
    assert stabilized.coordinate_frame == "cabin_local"
    assert stabilized.metadata["cabin_fiducial_rmse_m"] < 1e-12
    for joint, expected in true_cabin_joints.items():
        np.testing.assert_allclose(stabilized.positions[joint], expected, atol=1e-9)
    q_got = stabilized.orientations["right_wrist"]
    q_exp = true_cabin_ori["right_wrist"]
    assert abs(float(np.dot(q_got, q_exp))) == pytest.approx(1.0, abs=1e-9)


def test_one_euro_and_rts_kalman_smoothers_reduce_monocular_depth_jitter() -> None:
    rng = np.random.default_rng(21)
    times = np.linspace(0.0, 2.0, 121)
    clean_traj = np.column_stack(
        [
            0.35 + 0.12 * np.sin(2.0 * math.pi * 0.7 * times),
            -0.15 + 0.08 * np.cos(2.0 * math.pi * 0.5 * times),
            0.90 + 0.04 * np.sin(2.0 * math.pi * 0.4 * times),
        ]
    )
    jitter = rng.normal(0.0, 0.018, size=clean_traj.shape)
    noisy_traj = clean_traj + jitter

    frames = [
        TrackerFrame(
            time_s=float(t),
            source_id="sam3d",
            sequence=i,
            person_id="p01",
            positions={"right_index_tip": noisy_traj[i]},
            confidence={"right_index_tip": 0.85},
        )
        for i, t in enumerate(times)
    ]
    raw_rmse = float(np.sqrt(np.mean((noisy_traj - clean_traj) ** 2)))

    one_euro = OneEuroPoseFilter(min_cutoff_hz=1.5, beta=10.0)
    causal_frames = [one_euro.filter_frame(f) for f in frames]
    causal_traj = np.vstack([f.positions["right_index_tip"] for f in causal_frames])
    causal_rmse = float(np.sqrt(np.mean((causal_traj - clean_traj) ** 2)))
    # Causal frame-to-frame roughness drops while tracking fast motion
    raw_diff_std = float(np.std(np.diff(noisy_traj, axis=0)))
    causal_diff_std = float(np.std(np.diff(causal_traj, axis=0)))
    assert causal_diff_std < 0.65 * raw_diff_std
    assert causal_rmse < 0.85 * raw_rmse

    rts_frames = rts_smooth_tracker_frames(
        frames, process_jerk_std=20.0, measurement_std_m=0.018
    )
    rts_traj = np.vstack([f.positions["right_index_tip"] for f in rts_frames])
    rts_rmse = float(np.sqrt(np.mean((rts_traj - clean_traj) ** 2)))
    assert rts_rmse < 0.50 * raw_rmse
