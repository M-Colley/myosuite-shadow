"""Synthetic motions and tracking noise for trying and benchmarking the pipeline."""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite_shadow._myo_sim import require_myo_sim

require_myo_sim()

from myo_sim.physics.joint_coupling import (  # noqa: E402
    JointCouplings,
    project_joint_couplings,
)

# Interior physiological Holzbaur shoulder angles [elv_angle, shoulder_elv,
# shoulder_rot] in radians for 3-DOF glenohumeral reaching on gh_joint_{r,l}.
_GH_REACH_LO = np.array([-0.3, 0.25, -0.6], dtype=np.float64)
_GH_REACH_HI = np.array([1.1, 1.45, 0.6], dtype=np.float64)


def independent_hinges(model: mujoco.MjModel) -> np.ndarray:
    """Ids of limb/trunk hinge joints not driven by couplings or passive girdle."""
    require_myo_sim()
    c = JointCouplings.from_model(model)
    coupled = set(c.dep_dof.tolist()) | set(c.locked_dof.tolist())
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    return np.array(
        [
            j
            for j in range(model.njnt)
            if int(model.jnt_type[j]) == hinge
            and int(model.jnt_dofadr[j]) not in coupled
            and not (model.joint(j).name or "").startswith("sternoclavicular_")
        ],
        dtype=int,
    )


def reaching_motion(
    model: mujoco.MjModel,
    rate: float,
    duration: float,
    seed: int,
    *,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Random minimum-jerk reaches of independent hinges and glenohumeral joints.

    Each reach moves independent limb hinges within the middle 60 % of their
    range and spherical ``gh_joint_{r,l}`` shoulders across physiological
    3-DOF orientations in 0.5-0.9 s, then holds for 0.3 s; coupled joints
    follow their couplings.

    Args:
        model: Fixed-base model.
        rate: Pose rate [Hz].
        duration: Length [s].
        seed: Seed of the reach goals and durations.
        start: ``(nq,)`` starting pose; default the first keyframe, else ``qpos0``.

    Returns:
        ``(round(duration * rate), nq)`` poses.

    Raises:
        ValueError: If the model has a free joint.
    """
    require_myo_sim()
    if (model.jnt_type == mujoco.mjtJoint.mjJNT_FREE).any():
        raise ValueError("Synthetic reaches need a fixed-base model")
    if not np.isfinite([rate, duration]).all() or rate <= 0 or duration <= 0:
        raise ValueError("rate and duration must be finite and positive")
    n_total = max(1, round(duration * rate))
    if start is None:
        start = model.key_qpos[0] if model.nkey else model.qpos0
    joints = independent_hinges(model)
    gh_joints = [
        (j, (model.joint(j).name or "")[-1])
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_BALL)
        and (model.joint(j).name or "") in ("gh_joint_r", "gh_joint_l")
    ]
    qpos = np.tile(start, (n_total, 1))
    n_hinge = len(joints)
    n_gh = len(gh_joints)
    if n_hinge or n_gh:
        if n_hinge:
            lo_h, hi_h = model.jnt_range[joints].T.copy()
            unlimited = model.jnt_limited[joints] == 0
            lo_h[unlimited], hi_h[unlimited] = -np.pi, np.pi
            lo_h, hi_h = lo_h + 0.2 * (hi_h - lo_h), hi_h - 0.2 * (hi_h - lo_h)
            cur_h = np.clip(start[model.jnt_qposadr[joints]], lo_h, hi_h)
        else:
            lo_h = hi_h = cur_h = np.empty(0, dtype=np.float64)
        lo = np.concatenate((lo_h, np.tile(_GH_REACH_LO, n_gh)))
        hi = np.concatenate((hi_h, np.tile(_GH_REACH_HI, n_gh)))
        cur = np.concatenate((cur_h, np.zeros(3 * n_gh, dtype=np.float64)))
        rng = np.random.default_rng(seed)
        poses = []
        count = 0
        while count < n_total:
            goal = rng.uniform(lo, hi)
            n = max(1, int(rng.uniform(0.5, 0.9) * rate))
            hold = max(0, int(0.3 * rate))
            s = np.arange(n) / n
            poses.append(
                cur + (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None] * (goal - cur)
            )
            if hold:
                poses.append(np.repeat(goal[None], hold, 0))
            count += n + hold
            cur = goal
        traj = np.concatenate(poses)[:n_total]
        if n_hinge:
            qpos[:, model.jnt_qposadr[joints]] = traj[:, :n_hinge]
        if n_gh:
            from myo_sim.physics.gh_kinematics import holzbaur_to_gh_quat

            for k, (j, side) in enumerate(gh_joints):
                qa = int(model.jnt_qposadr[j])
                ang = traj[:, n_hinge + 3 * k : n_hinge + 3 * (k + 1)]
                qpos[:, qa : qa + 4] = holzbaur_to_gh_quat(
                    ang[:, 0], ang[:, 1], ang[:, 2], side=side
                )
    project_joint_couplings(JointCouplings.from_model(model), qpos)
    return qpos


def add_tracking_noise(
    model: mujoco.MjModel, qpos: np.ndarray, noise_deg: float, seed: int
) -> np.ndarray:
    """Add white Gaussian rotational noise to hinge and ball joints.

    Args:
        model: The model the poses are expressed in.
        qpos: ``(T, nq)`` poses.
        noise_deg: Standard deviation per rotational axis [deg].
        seed: Seed of the noise.

    Returns:
        The noisy copy, with ball-joint quaternions kept unit-norm.
    """
    noisy = np.array(qpos, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sigma = np.radians(noise_deg)
    hinges = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
    if len(hinges):
        noisy[:, hinges] += sigma * rng.standard_normal((len(noisy), len(hinges)))
    balls = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_BALL]
    for qa in balls:
        omega = sigma * rng.standard_normal((len(noisy), 3))
        theta = np.linalg.norm(omega, axis=1, keepdims=True)
        safe = np.where(theta > 1e-12, theta, 1.0)
        half = 0.5 * theta
        scale = np.where(theta > 1e-12, np.sin(half) / safe, 0.5)
        dq = np.concatenate((np.cos(half), scale * omega), axis=1)
        q = noisy[:, qa : qa + 4]
        w1, x1, y1, z1 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        w2, x2, y2, z2 = dq[:, 0], dq[:, 1], dq[:, 2], dq[:, 3]
        prod = np.stack(
            (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ),
            axis=1,
        )
        prod /= np.linalg.norm(prod, axis=1, keepdims=True)
        noisy[:, qa : qa + 4] = prod
    return noisy
