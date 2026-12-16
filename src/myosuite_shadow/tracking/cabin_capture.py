"""Blackwell SAM 3D Body runtime, cabin fiducial registration, and pose smoothers."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .frames import TrackerFrame, _finite
from .sam3d_body import MHR70_JOINT_NAMES, SAM3D_BODY_NUM_KEYPOINTS, Sam3DBodyPose


@dataclass(frozen=True)
class Sam3DBodyRuntimeConfig:
    """Device, precision, and checkout configuration for SAM 3D Body inference."""

    checkpoint_path: Path | None = None
    repo_dir: Path | None = None
    device: str = "auto"
    dtype: str = "auto"
    prefer_sdpa_on_blackwell: bool = True
    camera_id: str = "cabin_cam0"
    person_id: str = "participant_01"


def select_runtime_device_and_attention(
    config: Sam3DBodyRuntimeConfig,
    *,
    cuda_available: bool | None = None,
    device_capability: tuple[int, int] | None = None,
    mps_available: bool | None = None,
    flash_attn_installed: bool | None = None,
) -> dict[str, Any]:
    """Resolve PyTorch device, dtype, and attention backend (including sm_120)."""
    has_cuda = False
    cap: tuple[int, int] = (0, 0)
    has_mps = False
    has_flash = False

    if cuda_available is not None:
        has_cuda = bool(cuda_available)
        cap = device_capability or ((12, 0) if has_cuda else (0, 0))
        has_mps = bool(mps_available) if mps_available is not None else False
        has_flash = (
            bool(flash_attn_installed) if flash_attn_installed is not None else False
        )
    else:
        try:
            import importlib.util

            import torch

            has_cuda = bool(torch.cuda.is_available())
            if has_cuda:
                raw_cap = torch.cuda.get_device_capability(0)
                cap = (int(raw_cap[0]), int(raw_cap[1]))
            mps_backend = getattr(torch.backends, "mps", None)
            has_mps = bool(mps_backend and mps_backend.is_available())
            has_flash = importlib.util.find_spec("flash_attn") is not None
        except Exception:
            has_cuda = False

    dev = config.device
    if dev == "auto":
        if has_cuda:
            dev = "cuda"
        elif has_mps:
            dev = "mps"
        else:
            dev = "cpu"

    dt = config.dtype
    if dt == "auto":
        if dev == "cuda" and cap[0] >= 8:
            dt = "bfloat16"
        elif dev in ("cuda", "mps"):
            dt = "float16"
        else:
            dt = "float32"

    is_blackwell = dev == "cuda" and cap[0] >= 12
    use_sdpa = (
        dev != "cuda"
        or not has_flash
        or (is_blackwell and config.prefer_sdpa_on_blackwell)
    )
    attention = "sdpa" if use_sdpa else "flash_attn_2"

    return {
        "device": dev,
        "dtype": dt,
        "attention_backend": attention,
        "compute_capability": cap,
        "is_blackwell_sm120_plus": is_blackwell,
    }


class Sam3DBodyRuntime:
    """Runtime adapter converting raw SAM 3D Body predictions to ``Sam3DBodyPose``.

    Supports unpacked ``facebookresearch/sam-3d-body`` checkouts via ``repo_dir``
    and injected predictor callables for offline testing or custom runners.
    """

    def __init__(
        self,
        config: Sam3DBodyRuntimeConfig | None = None,
        *,
        predictor: Callable[[np.ndarray], Mapping[str, Any]] | None = None,
    ) -> None:
        self.config = config or Sam3DBodyRuntimeConfig()
        self.runtime_profile = select_runtime_device_and_attention(self.config)
        self._predictor = predictor
        self._sequence = 0

        if self.config.repo_dir is not None:
            repo_path = Path(self.config.repo_dir).expanduser().resolve()
            if not repo_path.is_dir():
                msg = f"sam-3d-body checkout directory not found: {repo_path}"
                raise FileNotFoundError(msg)
            if str(repo_path) not in sys.path:
                sys.path.insert(0, str(repo_path))

    def _load_default_predictor(self) -> Callable[[np.ndarray], Mapping[str, Any]]:
        try:
            from sam_3d_body import load_sam_3d_body  # type: ignore[import-not-found]
        except ImportError as exc:
            msg = (
                "sam_3d_body is not importable; pass Sam3DBodyRuntimeConfig"
                "(repo_dir=...) or provide a predictor callable."
            )
            raise RuntimeError(msg) from exc

        if self.config.checkpoint_path is None:
            msg = "checkpoint_path is required for upstream sam_3d_body estimator"
            raise ValueError(msg)
        estimator = load_sam_3d_body(
            str(self.config.checkpoint_path),
            device=self.runtime_profile["device"],
        )

        def _run(rgb: np.ndarray) -> Mapping[str, Any]:
            outputs = estimator.process_one_image(rgb)
            if not outputs:
                raise ValueError("No human subject detected in frame")
            first = outputs[0]
            default_scores = np.ones(SAM3D_BODY_NUM_KEYPOINTS)
            fl_raw = first.get("focal_length")
            return {
                "keypoints_3d": np.asarray(first["pred_keypoints_3d"], dtype=float),
                "cam_t": np.asarray(first.get("pred_cam_t", np.zeros(3)), dtype=float),
                "keypoints_2d": np.asarray(first["pred_keypoints_2d"], dtype=float)
                if "pred_keypoints_2d" in first
                else None,
                "confidence": np.asarray(
                    first.get("pred_keypoint_scores", default_scores),
                    dtype=float,
                ),
                "focal_length_px": float(fl_raw) if fl_raw is not None else None,
            }

        return _run

    def infer_frame(
        self,
        rgb_image: np.ndarray,
        *,
        time_s: float,
        capture_unix: float | None = None,
    ) -> Sam3DBodyPose:
        """Run MHR-70 inference on one RGB frame and return ``Sam3DBodyPose``."""
        img = np.asarray(rgb_image)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB frame, got shape {img.shape}")
        if self._predictor is None:
            self._predictor = self._load_default_predictor()

        raw = self._predictor(img)
        kp3d = np.asarray(raw["keypoints_3d"], dtype=float)
        if kp3d.shape != (SAM3D_BODY_NUM_KEYPOINTS, 3):
            msg = (
                f"Expected ({SAM3D_BODY_NUM_KEYPOINTS}, 3) keypoints, got {kp3d.shape}"
            )
            raise ValueError(msg)
        default_conf = np.ones(SAM3D_BODY_NUM_KEYPOINTS)
        conf_arr = np.clip(
            np.asarray(raw.get("confidence", default_conf), dtype=float),
            0.0,
            1.0,
        )
        if conf_arr.shape != (SAM3D_BODY_NUM_KEYPOINTS,):
            msg = f"Expected ({SAM3D_BODY_NUM_KEYPOINTS},) confidence scores"
            raise ValueError(msg)

        cam_t = np.asarray(raw.get("cam_t", np.zeros(3)), dtype=float)
        positions_cam = {name: kp3d[i] for i, name in enumerate(MHR70_JOINT_NAMES)}
        conf_map = {
            name: float(conf_arr[i]) for i, name in enumerate(MHR70_JOINT_NAMES)
        }

        px_map: dict[str, np.ndarray] = {}
        if raw.get("keypoints_2d") is not None:
            kp2d = np.asarray(raw["keypoints_2d"], dtype=float)
            if kp2d.shape != (SAM3D_BODY_NUM_KEYPOINTS, 2):
                msg = f"Expected ({SAM3D_BODY_NUM_KEYPOINTS}, 2) keypoints_2d"
                raise ValueError(msg)
            px_map = {name: kp2d[i] for i, name in enumerate(MHR70_JOINT_NAMES)}

        fl = raw.get("focal_length_px")
        seq = self._sequence
        self._sequence += 1
        return Sam3DBodyPose(
            time_s=float(time_s),
            camera_id=self.config.camera_id,
            person_id=self.config.person_id,
            sequence=seq,
            positions_cam_m=positions_cam,
            confidence=conf_map,
            cam_translation_m=cam_t,
            positions_px=px_map,
            focal_length_px=float(fl) if fl is not None else None,
            capture_unix=capture_unix,
            metadata={
                "attention_backend": self.runtime_profile["attention_backend"],
                "device": self.runtime_profile["device"],
                "dtype": self.runtime_profile["dtype"],
            },
        )


def solve_kabsch_se3(
    source_points: np.ndarray,
    target_points: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve proper rigid-body ``SO(3)`` Kabsch registration ``R @ src + t ~= dst``.

    Returns ``(R_3x3, t_3, weighted_rmse_m)`` with ``det(R) == +1``.
    """
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or src.shape != dst.shape or src.shape[0] < 3:
        msg = "source_points and target_points must have matching shape (N>=3, 3)"
        raise ValueError(msg)
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Fiducial coordinates must be finite")

    if weights is None:
        w = np.full(src.shape[0], 1.0 / src.shape[0], dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if (
            w_raw.shape != (src.shape[0],)
            or np.any(w_raw <= 0.0)
            or not np.all(np.isfinite(w_raw))
        ):
            raise ValueError("weights must be positive and finite with shape (N,)")
        w = w_raw / np.sum(w_raw)

    src_mean = np.sum(src * w[:, None], axis=0)
    dst_mean = np.sum(dst * w[:, None], axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    s_vals = np.linalg.svd(src_c, compute_uv=False)
    if len(s_vals) < 2 or float(s_vals[1]) <= 1e-7:
        raise ValueError("At least 3 non-collinear fiducial markers are required")

    cov = (dst_c * w[:, None]).T @ src_c
    u, _, vt = np.linalg.svd(cov)
    d_sign = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    rot = u @ np.diag([1.0, 1.0, d_sign]) @ vt
    trans = dst_mean - rot @ src_mean

    residuals = (src @ rot.T + trans) - dst
    sq_err = np.sum(residuals * residuals, axis=1)
    rmse = float(math.sqrt(float(np.sum(w * sq_err))))
    return rot, trans, rmse


class CabinExtrinsicStabilizer:
    """Subtract moving-cabin extrinsics from camera- or world-frame poses.

    Uses 3+ cabin-mounted AprilTag/fiducial markers with known cabin coordinates
    to estimate ``T_{cabin<-tracker}(t)`` per frame and express participant
    kinematics relative to the moving cabin interior.
    """

    def __init__(
        self,
        cabin_fiducials_m: Mapping[str, Sequence[float] | np.ndarray],
        *,
        cabin_frame_name: str = "cabin_local",
        max_fiducial_rmse_m: float = 0.025,
    ) -> None:
        if len(cabin_fiducials_m) < 3:
            msg = "CabinExtrinsicStabilizer requires at least 3 fiducial landmarks"
            raise ValueError(msg)
        clean: dict[str, np.ndarray] = {}
        for k, v in cabin_fiducials_m.items():
            arr = np.asarray(v, dtype=np.float64)
            if arr.shape != (3,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Fiducial {k!r} must be a finite 3D coordinate")
            clean[str(k)] = arr
        self.cabin_fiducials = clean
        self.cabin_frame_name = cabin_frame_name
        self.max_fiducial_rmse_m = _finite(max_fiducial_rmse_m, "max_fiducial_rmse_m")

    def stabilize_frame(
        self,
        frame: TrackerFrame,
        observed_fiducials_m: Mapping[str, Sequence[float] | np.ndarray],
    ) -> TrackerFrame:
        """Transform ``frame`` into ``cabin_local`` using observed fiducials."""
        shared = [k for k in self.cabin_fiducials if k in observed_fiducials_m]
        if len(shared) < 3:
            msg = f"Need >=3 visible cabin fiducials, observed {len(shared)}"
            raise ValueError(msg)
        src = np.vstack(
            [np.asarray(observed_fiducials_m[k], dtype=np.float64) for k in shared]
        )
        dst = np.vstack([self.cabin_fiducials[k] for k in shared])
        rot_mat, trans, rmse = solve_kabsch_se3(src, dst)
        if rmse > self.max_fiducial_rmse_m:
            msg = (
                f"Cabin fiducial RMSE {rmse:.4f} m exceeds "
                f"threshold {self.max_fiducial_rmse_m:.4f} m"
            )
            raise ValueError(msg)

        rot_obj = Rotation.from_matrix(rot_mat)
        new_pos = {
            joint: (rot_mat @ pos + trans) for joint, pos in frame.positions.items()
        }
        new_ori = {
            joint: (rot_obj * Rotation.from_quat(quat)).as_quat()
            for joint, quat in frame.orientations.items()
        }
        meta = dict(frame.metadata)
        meta["cabin_fiducial_rmse_m"] = rmse
        meta["cabin_visible_fiducials"] = len(shared)
        return replace(
            frame,
            positions=new_pos,
            orientations=new_ori,
            coordinate_frame=self.cabin_frame_name,
            transform_revision=frame.transform_revision + 1,
            metadata=meta,
        )


def _one_euro_alpha(dt: float, cutoff_hz: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroPoseFilter:
    """Causal speed-adaptive 1-Euro filter for low-latency ``TrackerFrame`` streams."""

    def __init__(
        self,
        *,
        min_cutoff_hz: float = 1.5,
        beta: float = 10.0,
        d_cutoff_hz: float = 1.0,
    ) -> None:
        if min_cutoff_hz <= 0.0 or d_cutoff_hz <= 0.0 or beta < 0.0:
            msg = "min_cutoff_hz and d_cutoff_hz must be > 0 and beta >= 0"
            raise ValueError(msg)
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.beta = float(beta)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self._last_time_s: float | None = None
        self._pos_state: dict[str, np.ndarray] = {}
        self._vel_state: dict[str, np.ndarray] = {}
        self._ori_state: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._last_time_s = None
        self._pos_state.clear()
        self._vel_state.clear()
        self._ori_state.clear()

    def filter_frame(self, frame: TrackerFrame) -> TrackerFrame:
        """Filter one incoming ``TrackerFrame`` causally in timestamp order."""
        if self._last_time_s is not None and frame.time_s <= self._last_time_s:
            msg = (
                "OneEuroPoseFilter requires strictly increasing time_s "
                f"({frame.time_s} <= {self._last_time_s})"
            )
            raise ValueError(msg)
        dt = (
            0.0
            if self._last_time_s is None
            else float(frame.time_s - self._last_time_s)
        )
        self._last_time_s = float(frame.time_s)

        filtered_pos: dict[str, np.ndarray] = {}
        for joint, raw_p in frame.positions.items():
            p = np.asarray(raw_p, dtype=np.float64)
            if dt <= 0.0 or joint not in self._pos_state:
                self._pos_state[joint] = p.copy()
                self._vel_state[joint] = np.zeros(3, dtype=np.float64)
                filtered_pos[joint] = p.copy()
                continue

            dx = (p - self._pos_state[joint]) / dt
            a_d = _one_euro_alpha(dt, self.d_cutoff_hz)
            dx_hat = a_d * dx + (1.0 - a_d) * self._vel_state[joint]
            cutoff = self.min_cutoff_hz + self.beta * float(np.linalg.norm(dx_hat))
            a_x = _one_euro_alpha(dt, cutoff)
            x_hat = a_x * p + (1.0 - a_x) * self._pos_state[joint]

            self._pos_state[joint] = x_hat
            self._vel_state[joint] = dx_hat
            filtered_pos[joint] = x_hat.copy()

        filtered_ori: dict[str, np.ndarray] = {}
        for joint, raw_q in frame.orientations.items():
            q = np.asarray(raw_q, dtype=np.float64)
            if dt <= 0.0 or joint not in self._ori_state:
                self._ori_state[joint] = q.copy()
                filtered_ori[joint] = q.copy()
                continue
            prev_q = self._ori_state[joint]
            if float(np.dot(prev_q, q)) < 0.0:
                q = -q
            a_q = _one_euro_alpha(dt, self.min_cutoff_hz)
            blended = (1.0 - a_q) * prev_q + a_q * q
            blended = blended / np.linalg.norm(blended)
            self._ori_state[joint] = blended
            filtered_ori[joint] = blended.copy()

        return replace(frame, positions=filtered_pos, orientations=filtered_ori)


def _rts_smooth_1d(
    times: np.ndarray,
    observations: np.ndarray,
    valid_mask: np.ndarray,
    obs_variances: np.ndarray,
    jerk_std: float,
) -> np.ndarray:
    """Constant-acceleration forward Kalman + Rauch-Tung-Striebel smoother."""
    n = len(times)
    x_filt = np.zeros((n, 3), dtype=np.float64)
    p_filt = np.zeros((n, 3, 3), dtype=np.float64)
    x_pred = np.zeros((n, 3), dtype=np.float64)
    p_pred = np.zeros((n, 3, 3), dtype=np.float64)
    f_mats = np.zeros((n, 3, 3), dtype=np.float64)

    first_valid = int(np.argmax(valid_mask))
    x = np.array([observations[first_valid], 0.0, 0.0], dtype=np.float64)
    p = np.diag([max(obs_variances[first_valid], 1e-4), 1.0, 10.0])
    h_vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    q_var = jerk_std * jerk_std

    for k in range(n):
        if k == 0:
            f = np.eye(3, dtype=np.float64)
            q = np.zeros((3, 3), dtype=np.float64)
        else:
            dt = float(times[k] - times[k - 1])
            dt2 = 0.5 * dt * dt
            dt3 = (dt**3) / 6.0
            f = np.array(
                [[1.0, dt, dt2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            g = np.array([dt3, dt2, dt], dtype=np.float64)
            q = q_var * np.outer(g, g) + 1e-10 * np.eye(3)
            x = f @ x
            p = f @ p @ f.T + q

        f_mats[k] = f
        x_pred[k] = x
        p_pred[k] = p

        if valid_mask[k]:
            r = max(float(obs_variances[k]), 1e-8)
            y_res = observations[k] - float(x[0])
            s_cov = float(p[0, 0]) + r
            k_gain = p[:, 0] / s_cov
            x = x + k_gain * y_res
            ikh = np.eye(3) - np.outer(k_gain, h_vec[0])
            p = ikh @ p @ ikh.T + r * np.outer(k_gain, k_gain)

        x_filt[k] = x
        p_filt[k] = p

    x_smooth = x_filt.copy()
    for k in range(n - 2, -1, -1):
        p_inv = np.linalg.inv(p_pred[k + 1] + 1e-10 * np.eye(3))
        gain = p_filt[k] @ f_mats[k + 1].T @ p_inv
        x_smooth[k] = x_filt[k] + gain @ (x_smooth[k + 1] - x_pred[k + 1])

    return x_smooth[:, 0]


def rts_smooth_tracker_frames(
    frames: Sequence[TrackerFrame],
    *,
    process_jerk_std: float = 18.0,
    measurement_std_m: float = 0.012,
    confidence_weighted: bool = True,
) -> list[TrackerFrame]:
    """Zero-phase Rauch-Tung-Striebel Kalman smoother over ``TrackerFrame`` lists."""
    if not frames:
        return []
    if len(frames) < 3:
        return list(frames)
    if process_jerk_std <= 0.0 or measurement_std_m <= 0.0:
        raise ValueError("process_jerk_std and measurement_std_m must be positive")

    times = np.array([f.time_s for f in frames], dtype=np.float64)
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Timestamps must be strictly increasing for RTS smoothing")

    all_joints = sorted({j for f in frames for j in f.positions})
    n = len(frames)
    smoothed_by_joint: dict[str, np.ndarray] = {}

    base_var = measurement_std_m * measurement_std_m
    for joint in all_joints:
        valid = np.array([joint in f.positions for f in frames], dtype=bool)
        if not np.any(valid):
            continue
        obs = np.zeros((n, 3), dtype=np.float64)
        variances = np.full(n, base_var, dtype=np.float64)
        for k, f in enumerate(frames):
            if joint in f.positions:
                obs[k] = f.positions[joint]
                if confidence_weighted:
                    c = max(float(f.confidence.get(joint, 1.0)), 0.05)
                    variances[k] = base_var / (c * c)

        coords = np.column_stack(
            [
                _rts_smooth_1d(times, obs[:, axis], valid, variances, process_jerk_std)
                for axis in range(3)
            ]
        )
        smoothed_by_joint[joint] = coords

    out: list[TrackerFrame] = []
    for k, f in enumerate(frames):
        new_pos = {j: smoothed_by_joint[j][k].copy() for j in f.positions}
        meta = dict(f.metadata)
        meta["temporal_filter"] = "rts_constant_acceleration"
        out.append(replace(f, positions=new_pos, metadata=meta))
    return out
