"""Tracker keypoints to model poses, with per-frame quality flags (needs ``mink``).

A tracker (headset body joints, motion-capture markers, video keypoints)
reports 3-D positions of named points. :class:`KeypointIK` solves for the
model pose that places matching model frames (bodies, sites or geoms) on them,
using mink's differential IK with the joint ranges as limits and the model's
joint couplings as hard equality constraints. Each solve is warm-started from,
and regularised towards, the previous pose::

    ik = KeypointIK(model, [Keypoint("elbow", "ulna"), Keypoint("wrist", "lunate")])
    for t, points, confidence in tracker:
        result = ik.solve(t, points, confidence)
        if result.usable:
            shadow.push(t, result.qpos, flags=result.flags)

Tracker points rarely sit exactly on a model frame; place sites on the
subject model where the tracker's points are (e.g. joint centres), or expect a
constant residual. Every joint must be observable: elbow, wrist and one hand
point leave forearm pronation free (40 deg RMS error on myoArm); points on the
radial and ulnar side of the hand fix it. Frames with too few usable
keypoints return ``usable=False``; skip them, and the shadow model treats the
pause as a tracking gap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite_shadow._myo_sim import (
    GH_SOCKET_PREFIXES,
    GIRDLE_POSTURE_PREFIXES,
    require_myo_sim,
)
from myosuite_shadow.flags import Flag

require_myo_sim()

from myo_sim.physics.joint_coupling import (  # noqa: E402
    JointCouplings,
    project_joint_couplings,
)

_FIRST_FRAME_POSTURE = 1e-4  # resolves redundancy only; no continuity prior yet
_FRAME_ATTR = {
    "body": "xpos",
    "site": "site_xpos",
    "geom": "geom_xpos",
}

try:
    import mink
except ImportError as err:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "myosuite_shadow.ik needs mink: pip install 'myosuite-shadow[ik]'"
    ) from err


@dataclass(frozen=True)
class Keypoint:
    """A tracked point and the model frame it corresponds to.

    Attributes:
        name: Name in the tracker's data.
        frame: Model body, site or geom name.
        frame_type: ``"body"``, ``"site"`` or ``"geom"``.
    """

    name: str
    frame: str
    frame_type: str = "body"


@dataclass(frozen=True)
class IKConfig:
    """Solver settings and quality thresholds.

    Attributes:
        position_cost: Weight of a fully confident keypoint [1/m].
        smoothing: Penalty on joint speed between frames [s/rad]: the pull
            towards the previous pose has weight ``smoothing / dt``, so it
            means the same at any frame rate. It smooths tracker noise and
            resolves poorly observed joints, but lags fast motion. The first
            frame has no previous pose and only a weak pull to ``qpos0``. On
            myoArm reaches with six keypoints, 1e-4 lags noise-free motion by at
            most 0.3 deg at 30 and 90 Hz; with 3 mm keypoint noise the joint RMS
            errors are 0.6-2.4 deg (6-7 deg in pronation) and 1 % of 90 Hz
            frames are glitches. 3e-4 removes those but lags by up to 2.4 deg.
        damping: Levenberg-Marquardt damping of the IK step.
        solver: QP solver for mink (``qpsolvers`` name).
        max_iterations: IK steps per frame.
        tolerance: Stop when every used keypoint is closer than this [m].
        step_tolerance: Or when an IK step moves no coordinate more than this
            (noisy or inconsistent keypoints never reach ``tolerance``).
        min_confidence: Keypoints below this confidence are ignored and flagged.
        min_keypoints: Fewer usable keypoints make the frame unusable.
        max_residual: Larger residuals flag ``IK_RESIDUAL`` [m].
        max_joint_speed: Faster hinge/slide motion between frames flags
            ``GLITCH`` [rad/s or m/s]. Also bounds the angular speed norm
            of ball joints and floating roots [rad/s].
        max_root_linear_speed: Faster floating-root translation flags
            ``GLITCH`` [m/s], using its velocity norm.
        limit_margin: Joints this close to a range limit flag ``JOINT_LIMIT``.
        couplings: Enforce the model's equality constraints (joint couplings).
        girdle_posture_cost: Rest-posture weight on uncoupled scapuloclavicular
            coordinates (``sternoclavicular_*``, ``acromioclavicular_*``) that
            distal upper-limb keypoints leave underdetermined.
    """

    position_cost: float = 1.0
    smoothing: float = 1e-4
    damping: float = 1e-4
    solver: str = "daqp"
    max_iterations: int = 30
    tolerance: float = 1e-4
    step_tolerance: float = 1e-5
    min_confidence: float = 0.5
    min_keypoints: int = 2
    max_residual: float = 0.03
    max_joint_speed: float = 30.0
    limit_margin: float = 1e-3
    couplings: bool = True
    required_keypoints: tuple[str, ...] = ()
    reject_flags: int = int(Flag.IK_RESIDUAL | Flag.GLITCH)
    max_root_linear_speed: float = 5.0
    girdle_posture_cost: float = 0.05

    def __post_init__(self) -> None:
        for name in ("min_keypoints", "max_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "position_cost",
            "max_residual",
            "max_joint_speed",
            "max_root_linear_speed",
            "tolerance",
            "step_tolerance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("smoothing", "damping", "limit_margin", "girdle_posture_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            isinstance(self.min_confidence, bool)
            or not np.isfinite(self.min_confidence)
            or not 0 <= self.min_confidence <= 1
        ):
            raise ValueError("min_confidence must be in [0, 1]")
        if not isinstance(self.couplings, bool):
            raise ValueError("couplings must be boolean")


@dataclass(frozen=True)
class IKResult:
    """Pose of one frame.

    Attributes:
        qpos: ``(nq,)`` proposed pose; check ``usable`` before use. Missing
            landmarks return the previous accepted pose.
        residual: Distance of each used keypoint from its model frame [m].
        flags: Quality flags of this frame.
        usable: Required landmarks were present and acceptance thresholds passed.
        iterations: IK steps taken.
    """

    qpos: np.ndarray
    residual: dict[str, float]
    flags: Flag
    usable: bool
    iterations: int


class KeypointIK:
    """Frame-by-frame keypoint IK on one model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        keypoints: Sequence[Keypoint],
        config: IKConfig | None = None,
        qpos0: np.ndarray | None = None,
    ) -> None:
        """Set up the tasks.

        Args:
            model: The (subject) model.
            keypoints: Tracked points and their model frames.
            config: Settings (defaults if ``None``).
            qpos0: Starting pose; default the first keyframe, else ``qpos0``.
        """
        require_myo_sim()
        self.model, self.keypoints = model, tuple(keypoints)
        self.config = cfg = config or IKConfig()
        names = [kp.name for kp in self.keypoints]
        if len(names) != len(set(names)):
            raise ValueError("keypoint names must be unique")
        if set(cfg.required_keypoints) - set(names):
            raise ValueError("required_keypoints must be included in the mapping")
        for kp in self.keypoints:
            if kp.frame_type not in ("body", "site", "geom"):
                raise ValueError(
                    "frame_type must be 'body', 'site' or 'geom', "
                    f"got {kp.frame_type!r}"
                )
            getattr(model, kp.frame_type)(kp.frame)
        if qpos0 is None:
            qpos0 = model.key_qpos[0] if model.nkey else model.qpos0
        self._couplings = JointCouplings.from_model(model)
        self._has_couplings = bool(
            cfg.couplings
            and (len(self._couplings.locked_qpos) or len(self._couplings.dep_qpos))
        )
        gh_socket_jnts = [
            j
            for j in range(model.njnt)
            if (model.joint(j).name or "").startswith(GH_SOCKET_PREFIXES)
        ]
        self._gh_socket_qpos = np.array(
            [int(model.jnt_qposadr[j]) for j in gh_socket_jnts], dtype=int
        )
        gh_socket_dofs = [int(model.jnt_dofadr[j]) for j in gh_socket_jnts]
        q0 = np.array(qpos0, dtype=float)
        if q0.shape != (model.nq,) or not np.isfinite(q0).all():
            raise ValueError(f"qpos0 must be finite with shape ({model.nq},)")
        if len(self._gh_socket_qpos):
            q0[self._gh_socket_qpos] = model.qpos0[self._gh_socket_qpos]
        if self._has_couplings:
            project_joint_couplings(self._couplings, q0)
        self.configuration = mink.Configuration(model, q0)
        self.tasks = {
            kp.name: mink.FrameTask(
                kp.frame,
                kp.frame_type,
                position_cost=cfg.position_cost,
                orientation_cost=0.0,
            )
            for kp in self.keypoints
        }
        self.posture = mink.PostureTask(model, cost=_FIRST_FRAME_POSTURE)
        self.posture.set_target(q0)
        coupled_dofs = (
            set(self._couplings.locked_dof.tolist())
            | set(self._couplings.dep_dof.tolist())
            if cfg.couplings
            else set()
        )
        girdle_weights = np.zeros(model.nv, dtype=float)
        if cfg.girdle_posture_cost > 0:
            for dof in range(model.nv):
                if dof in coupled_dofs:
                    continue
                jname = model.joint(int(model.dof_jntid[dof])).name or ""
                if jname.startswith(GIRDLE_POSTURE_PREFIXES):
                    girdle_weights[dof] = cfg.girdle_posture_cost
        self._girdle_posture = (
            mink.PostureTask(model, cost=girdle_weights)
            if np.any(girdle_weights > 0)
            else None
        )
        if self._girdle_posture is not None:
            self._girdle_posture.set_target(q0)
        self.limits = [mink.ConfigurationLimit(model)]
        self._socket_constraints = (
            [mink.DofFreezingTask(model, dof_indices=gh_socket_dofs)]
            if gh_socket_dofs
            else []
        )
        self._has_eq_constraints = bool(cfg.couplings and model.neq)
        self.constraints = (
            [mink.EqualityConstraintTask(model, cost=1.0)]
            if self._has_eq_constraints
            else []
        ) + self._socket_constraints
        scalar = np.isin(
            model.jnt_type, (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        )
        excluded_qpos = np.concatenate(
            (
                (
                    np.concatenate(
                        (self._couplings.locked_qpos, self._couplings.dep_qpos)
                    )
                    if cfg.couplings
                    else np.empty(0, dtype=int)
                ),
                self._gh_socket_qpos,
            )
        )
        limited = (
            scalar
            & (model.jnt_limited != 0)
            & ~np.isin(model.jnt_qposadr, excluded_qpos)
        )
        self._limit_adr = model.jnt_qposadr[limited]
        self._limit_range = model.jnt_range[limited]
        span = np.maximum(self._limit_range[:, 1] - self._limit_range[:, 0], 0.0)
        self._limit_margin = np.minimum(cfg.limit_margin, 0.05 * span)
        self._scalar_dofs = model.jnt_dofadr[scalar]
        self._root_dofs = model.jnt_dofadr[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
        free_type = int(mujoco.mjtJoint.mjJNT_FREE)
        ball_type = int(mujoco.mjtJoint.mjJNT_BALL)
        self._rotation_dofs = [
            int(adr) + (3 if int(kind) == free_type else 0)
            for kind, adr in zip(model.jnt_type, model.jnt_dofadr)
            if int(kind) in (free_type, ball_type)
        ]
        self._prev: tuple[float, np.ndarray] | None = None
        self._last_time: float | None = None
        self._frame_lookup = {
            kp.name: (
                _FRAME_ATTR[kp.frame_type],
                int(getattr(model, kp.frame_type)(kp.frame).id),
            )
            for kp in self.keypoints
            if kp.frame_type in _FRAME_ATTR
        }

    def reset(self, qpos: np.ndarray | None = None) -> None:
        """Clear temporal priors after loss or a reference-space change."""
        if qpos is not None:
            q = np.array(qpos, dtype=float)
            if q.shape != (self.model.nq,) or not np.isfinite(q).all():
                raise ValueError(f"qpos must be finite with shape ({self.model.nq},)")
            if len(self._gh_socket_qpos):
                q[self._gh_socket_qpos] = self.model.qpos0[self._gh_socket_qpos]
            if self._has_couplings:
                project_joint_couplings(self._couplings, q)
            self.configuration.update(q)
            if self._girdle_posture is not None:
                self._girdle_posture.set_target(q)
        self.posture.set_cost(_FIRST_FRAME_POSTURE)
        self.posture.set_target(self.configuration.q)
        self._prev, self._last_time = None, None

    def _frame_position(self, kp: Keypoint) -> np.ndarray:
        attr, frame_id = self._frame_lookup[kp.name]
        return getattr(self.configuration.data, attr)[frame_id]

    def _dist_sq(
        self, used_frames: list[tuple[str, int]], target_arr: np.ndarray
    ) -> np.ndarray:
        data = self.configuration.data
        diff = np.empty((len(used_frames), 3), dtype=float)
        for i, (attr, fid) in enumerate(used_frames):
            diff[i] = getattr(data, attr)[fid]
        diff -= target_arr
        return (diff * diff).sum(axis=1)

    def _residuals(self, used: list[Keypoint], targets: dict[str, np.ndarray]) -> dict:
        if not used:
            return {}
        used_frames = [self._frame_lookup[kp.name] for kp in used]
        target_arr = np.array([targets[kp.name] for kp in used], dtype=float)
        norms = np.sqrt(self._dist_sq(used_frames, target_arr))
        return {kp.name: float(d) for kp, d in zip(used, norms)}

    def _step(self, tasks: list) -> float | None:
        """One IK step; returns its largest coordinate change, or None if unsolved."""
        cfg = self.config
        try:
            v = mink.solve_ik(
                self.configuration,
                tasks,
                1.0,
                cfg.solver,
                cfg.damping,
                limits=self.limits,
                constraints=self.constraints or None,
            )
        except mink.NoSolutionFound:
            if not self._has_eq_constraints:
                return None
            # Couplings and limits can conflict at range edges: solve without the
            # hard couplings; the projection below restores them.
            try:
                v = mink.solve_ik(
                    self.configuration,
                    tasks,
                    1.0,
                    cfg.solver,
                    cfg.damping,
                    limits=self.limits,
                    constraints=self._socket_constraints or None,
                )
            except mink.NoSolutionFound:
                return None
        self.configuration.integrate_inplace(v, 1.0)
        return float(np.abs(v).max(initial=0.0))

    def solve(
        self,
        time_s: float,
        positions: Mapping[str, np.ndarray],
        confidence: Mapping[str, float] | None = None,
    ) -> IKResult:
        """Pose for one tracker frame.

        Args:
            time_s: Frame time [s], for the joint-speed check.
            positions: Keypoint name -> world position ``(3,)`` [m]; absent or
                non-finite points count as missing.
            confidence: Keypoint name -> tracker confidence in [0, 1] (default 1).

        Returns:
            The pose, residuals and flags.
        """
        cfg = self.config
        if not np.isfinite(time_s) or (
            self._last_time is not None and time_s <= self._last_time
        ):
            raise ValueError("tracker times must be finite and strictly increasing")
        self._last_time = float(time_s)
        previous = self.configuration.q.copy()
        flags = Flag.NONE
        used, targets = [], {}
        for kp in self.keypoints:
            p = positions.get(kp.name)
            c = 1.0 if confidence is None else float(confidence.get(kp.name, 0.0))
            task = self.tasks[kp.name]
            if p is None or np.shape(p) != (3,) or not np.all(np.isfinite(p)):
                flags |= Flag.MISSING
            elif not np.isfinite(c) or not 0 <= c <= 1 or c < cfg.min_confidence:
                flags |= Flag.LOW_CONFIDENCE
            else:
                targets[kp.name] = np.asarray(p, dtype=float)
                task.set_position_cost(cfg.position_cost * c)
                task.set_target(mink.SE3.from_translation(targets[kp.name]))
                used.append(kp)
        if len(used) < cfg.min_keypoints or set(cfg.required_keypoints) - set(targets):
            return IKResult(self.configuration.q.copy(), {}, flags, False, 0)

        if self._prev is not None and time_s > self._prev[0]:
            self.posture.set_cost(cfg.smoothing / (time_s - self._prev[0]))
        tasks = [self.tasks[kp.name] for kp in used] + [self.posture]
        if self._girdle_posture is not None:
            tasks.append(self._girdle_posture)
        used_frames = [self._frame_lookup[kp.name] for kp in used]
        target_arr = np.array([targets[kp.name] for kp in used], dtype=float)
        tol_sq = cfg.tolerance * cfg.tolerance
        dist_sq: np.ndarray | None = None
        iterations = 0
        for iterations in range(1, cfg.max_iterations + 1):  # noqa: B007
            step = self._step(tasks)
            if step is None:
                flags |= Flag.NOT_SOLVED
                self.configuration.update(previous)
                norms = np.sqrt(self._dist_sq(used_frames, target_arr))
                residual = {kp.name: float(d) for kp, d in zip(used, norms)}
                return IKResult(previous.copy(), residual, flags, False, iterations)
            if step < cfg.step_tolerance:
                dist_sq = None
                break
            dist_sq = self._dist_sq(used_frames, target_arr)
            if float(dist_sq.max()) < tol_sq:
                break
        q = self.configuration.q.copy()
        if self._has_couplings:
            project_joint_couplings(self._couplings, q)
            self.configuration.update(q)
            dist_sq = None
        if dist_sq is None:
            dist_sq = self._dist_sq(used_frames, target_arr)
        norms = np.sqrt(dist_sq)
        residual = {kp.name: float(d) for kp, d in zip(used, norms)}

        if float(norms.max()) > cfg.max_residual:
            flags |= Flag.IK_RESIDUAL
        x = q[self._limit_adr]
        lo, hi = self._limit_range.T
        if np.any((x - lo < self._limit_margin) | (hi - x < self._limit_margin)):
            flags |= Flag.JOINT_LIMIT
        if self._prev is not None and time_s > self._prev[0]:
            dq = np.zeros(self.model.nv)
            mujoco.mj_differentiatePos(
                self.model, dq, time_s - self._prev[0], self._prev[1], q
            )
            if (
                np.abs(dq[self._scalar_dofs]).max(initial=0.0) > cfg.max_joint_speed
                or any(
                    np.linalg.norm(dq[adr : adr + 3]) > cfg.max_joint_speed
                    for adr in self._rotation_dofs
                )
                or any(
                    np.linalg.norm(dq[adr : adr + 3]) > cfg.max_root_linear_speed
                    for adr in self._root_dofs
                )
            ):
                flags |= Flag.GLITCH
        usable = not bool(int(flags) & cfg.reject_flags)
        if usable:
            self.posture.set_target(q)
            self._prev = (float(time_s), q.copy())
        else:
            self.configuration.update(previous)
        return IKResult(q, residual, flags, usable, iterations)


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

_MHR70_ARM_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("right_shoulder", ("humerus_r", "humerus")),
    ("right_elbow", ("ulna_r", "ulna")),
    ("right_wrist", ("lunate_r", "lunate")),
    ("right_index_third_joint", ("secondmc_r", "secondmc")),
    ("right_pinky_third_joint", ("fifthmc_r", "fifthmc")),
    ("left_shoulder", ("humerus_l",)),
    ("left_elbow", ("ulna_l",)),
    ("left_wrist", ("lunate_l",)),
    ("left_index_third_joint", ("secondmc_l",)),
    ("left_pinky_third_joint", ("fifthmc_l",)),
)

_MHR70_HAND_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("right_thumb_tip", ("distal_thumb_r", "distal_thumb")),
    ("right_index_tip", ("distph2_r", "distph2")),
    ("right_middle_tip", ("distph3_r", "distph3")),
    ("right_ring_tip", ("distph4_r", "distph4")),
    ("right_pinky_tip", ("distph5_r", "distph5")),
    ("left_thumb_tip", ("distal_thumb_l",)),
    ("left_index_tip", ("distph2_l",)),
    ("left_middle_tip", ("distph3_l",)),
    ("left_ring_tip", ("distph4_l",)),
    ("left_pinky_tip", ("distph5_l",)),
)

_MHR70_LEG_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("right_hip", ("femur_r",)),
    ("right_knee", ("tibia_r",)),
    ("right_ankle", ("talus_r",)),
    ("right_heel", ("calcn_r",)),
    ("left_hip", ("femur_l",)),
    ("left_knee", ("tibia_l",)),
    ("left_ankle", ("talus_l",)),
    ("left_heel", ("calcn_l",)),
)


def mhr70_keypoints(
    model: mujoco.MjModel,
    *,
    include_hands: bool = True,
    include_head: bool = True,
    include_legs: bool = True,
) -> tuple[Keypoint, ...]:
    """Build MHR70 (SAM-3D-Body / InstantHMR) keypoints matched to ``model``.

    Includes radial and ulnar metacarpal knuckles alongside shoulder, elbow and
    wrist frames so forearm pronation/supination stays observable during live
    upper-body tracking. Welded static bodies (e.g. a locked head on a fixed
    thorax) are automatically skipped.
    """
    dynamic_bodies = {
        model.body(b).name
        for b in range(1, model.nbody)
        if int(model.body_weldid[b]) != 0
    }
    dynamic_sites = {
        model.site(s).name
        for s in range(model.nsite)
        if int(model.body_weldid[int(model.site_bodyid[s])]) != 0
    }

    groups = list(_MHR70_ARM_CANDIDATES)
    if include_hands:
        groups.extend(_MHR70_HAND_CANDIDATES)
    if include_legs:
        groups.extend(_MHR70_LEG_CANDIDATES)

    selected: list[Keypoint] = []
    for tracker_name, body_candidates in groups:
        for bname in body_candidates:
            if bname in dynamic_bodies:
                selected.append(Keypoint(tracker_name, bname, "body"))
                break

    if include_head:
        if "neck" in dynamic_bodies:
            selected.append(Keypoint("neck", "neck", "body"))
        if "gaze_origin" in dynamic_sites:
            selected.append(Keypoint("nose", "gaze_origin", "site"))
        elif "head" in dynamic_bodies:
            selected.append(Keypoint("nose", "head", "body"))

    return tuple(selected)


def mhr70_frame_dict(
    points_70x3: np.ndarray,
    confidence_70: np.ndarray | None = None,
    *,
    cam_to_world: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float] | None]:
    """Convert a ``(70, 3)`` MHR70 array into dicts for :meth:`KeypointIK.solve`."""
    pts = np.asarray(points_70x3, dtype=np.float64)
    n_joints = len(MHR70_JOINT_NAMES)
    if pts.shape != (n_joints, 3):
        raise ValueError(
            f"points_70x3 must have shape ({n_joints}, 3), got {pts.shape}"
        )
    if cam_to_world is not None:
        rot = np.asarray(cam_to_world, dtype=np.float64)
        if rot.shape != (3, 3):
            raise ValueError(f"cam_to_world must have shape (3, 3), got {rot.shape}")
        pts = pts @ rot.T

    pos_dict = {name: pts[i].copy() for i, name in enumerate(MHR70_JOINT_NAMES)}
    if confidence_70 is None:
        return pos_dict, None
    conf = np.asarray(confidence_70, dtype=np.float64)
    if conf.shape != (n_joints,):
        raise ValueError(
            f"confidence_70 must have shape ({n_joints},), got {conf.shape}"
        )
    conf_dict = {name: float(conf[i]) for i, name in enumerate(MHR70_JOINT_NAMES)}
    return pos_dict, conf_dict
