"""Synthetic reaches and tracking noise."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

from myosuite_shadow import add_tracking_noise, reaching_motion
from myosuite_shadow.motions import independent_hinges


def test_reaches_stay_in_range_and_on_the_couplings(arm: mujoco.MjModel) -> None:
    qpos = reaching_motion(arm, 90.0, 5.0, seed=3)
    assert qpos.shape == (450, arm.nq)
    joints = independent_hinges(arm)
    lo, hi = arm.jnt_range[joints].T
    q = qpos[:, arm.jnt_qposadr[joints]]
    assert (q >= lo + 0.2 * (hi - lo) - 1e-12).all()
    assert (q <= hi - 0.2 * (hi - lo) + 1e-12).all()
    if mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_JOINT, "gh_joint_r") >= 0:
        gh_adr = int(arm.joint("gh_joint_r").qposadr[0])
        gh_q = qpos[:, gh_adr : gh_adr + 4]
        np.testing.assert_allclose(np.linalg.norm(gh_q, axis=1), 1.0, atol=1e-12)
        assert np.ptp(gh_q, axis=0).max() > 0.2
    projected = qpos.copy()
    project_joint_couplings(JointCouplings.from_model(arm), projected)
    np.testing.assert_allclose(projected, qpos, atol=1e-12)
    # Smooth: no step larger than a fast reach covers in one frame.
    assert np.abs(np.diff(q, axis=0)).max() < 0.1
    np.testing.assert_array_equal(qpos, reaching_motion(arm, 90.0, 5.0, seed=3))


def test_reaches_need_a_fixed_base() -> None:
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/><geom size='.1'/></body>"
        "</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="fixed-base"):
        reaching_motion(model, 90.0, 1.0, seed=0)


def test_noise_perturbs_hinges_and_balls_preserving_slides_and_free_roots() -> None:
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco><worldbody><body><freejoint/><geom size=".1"/>
          <body><joint type="slide"/><geom size=".1"/>
          <body><joint type="ball"/><geom size=".1"/>
          <body><joint axis="0 1 0"/><geom size=".1"/></body></body></body></body>
        </worldbody></mujoco>"""
    )
    qpos = np.tile(model.qpos0, (4000, 1))
    noisy = add_tracking_noise(model, qpos, 0.5, seed=0)
    # Free root (0..7) and slide (7) stay untouched.
    np.testing.assert_array_equal(noisy[:, :8], qpos[:, :8])
    # Ball joint (8..12) stays unit-norm with ~0.5 deg per-axis tangent std.
    np.testing.assert_allclose(np.linalg.norm(noisy[:, 8:12], axis=1), 1.0, atol=1e-12)
    dq = np.zeros(model.nv)
    ball_diffs = np.empty((len(noisy), 3))
    for k in range(len(noisy)):
        mujoco.mj_differentiatePos(model, dq, 1.0, qpos[k], noisy[k])
        ball_diffs[k] = dq[7:10]
    np.testing.assert_allclose(np.degrees(ball_diffs.std(axis=0)), 0.5, rtol=0.1)
    # Hinge joint (12) has ~0.5 deg std.
    std = np.degrees((noisy[:, 12] - qpos[:, 12]).std())
    np.testing.assert_allclose(std, 0.5, rtol=0.1)


def test_reaches_handle_low_rates_unlimited_hinges_and_nonhinge_models() -> None:
    unlimited = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint name="j" axis="0 1 0"/>'
        '<geom size=".1"/></body></worldbody></mujoco>'
    )
    low_rate = reaching_motion(unlimited, 1.0, 2.0, seed=0)
    assert low_rate.shape == (2, 1)
    dense = reaching_motion(unlimited, 30.0, 3.0, seed=1)
    assert np.ptp(dense[:, 0]) > 0.2
    ball_only = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint type="ball"/><geom size=".1"/>'
        "</body></worldbody></mujoco>"
    )
    assert reaching_motion(ball_only, 10.0, 0.5, seed=0).shape == (5, 4)
    for rate, duration in ((0.0, 1.0), (-10.0, 1.0), (10.0, 0.0), (np.nan, 1.0)):
        with pytest.raises(ValueError, match="rate and duration"):
            reaching_motion(unlimited, rate, duration, seed=0)
