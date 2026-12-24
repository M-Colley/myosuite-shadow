"""Keypoint IK: tracks myoArm on its couplings and flags bad frames."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

from myosuite_shadow import ShadowModel, ShadowModelConfig, reaching_motion
from myosuite_shadow.flags import Flag
from myosuite_shadow.motions import independent_hinges

ik = pytest.importorskip("myosuite_shadow.ik")

_ARM_POINTS = [
    "humerus_r",
    "ulna_r",
    "lunate_r",
    "secondmc_r",
    "fifthmc_r",
    "distph3_r",
]

# Shoulder and elbow hinges in a plane; the elbow stops at 0 and 2.5 rad.
_PLANAR = """
<mujoco><compiler angle="radian"/><worldbody>
  <body name="upper"><joint name="shoulder" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
    <body name="fore" pos=".3 0 0"><joint name="elbow" axis="0 1 0" range="0 2.5"/>
      <geom name="fore_geom" type="capsule" fromto="0 0 0 .25 0 0" size=".02"/>
      <site name="hand" pos=".25 0 0"/></body></body>
</worldbody></mujoco>"""


def test_moving_body_site_and_geom_residuals_match_world_transforms():
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    points = [
        ik.Keypoint("elbow", "fore"),
        ik.Keypoint("hand", "hand", "site"),
        ik.Keypoint("mid_forearm", "fore_geom", "geom"),
    ]
    solver = ik.KeypointIK(model, points, qpos0=np.array([0.3, 1.0]))
    target = ik.KeypointIK(model, points, qpos0=np.array([0.5, 1.1]))
    observations = {
        kp.name: target.configuration.get_transform_frame_to_world(
            kp.frame, kp.frame_type
        ).translation()
        for kp in points
    }
    result = solver.solve(0.0, observations)
    assert result.usable
    assert np.linalg.norm(result.qpos - [0.3, 1.0]) > 0.1
    for kp in points:
        world = solver.configuration.get_transform_frame_to_world(
            kp.frame, kp.frame_type
        ).translation()
        assert result.residual[kp.name] == pytest.approx(
            np.linalg.norm(world - observations[kp.name]), abs=1e-12
        )


def test_reset_removes_the_previous_sampling_interval_posture_weight():
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    points = [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")]
    initial = np.array([0.3, 1.0])
    fresh = ik.KeypointIK(model, points, qpos0=initial)
    warmed = ik.KeypointIK(model, points, qpos0=initial)
    data = mujoco.MjData(model)

    def observations(pose):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        return {
            "elbow": data.body("fore").xpos.copy(),
            "hand": data.site("hand").xpos.copy(),
        }

    first = observations(initial)
    assert warmed.solve(0.0, first).usable
    assert warmed.solve(1e-5, first).usable
    warmed.reset(initial)
    moved = observations([0.5, 1.1])
    expected = fresh.solve(1.0, moved)
    after_reset = warmed.solve(1.0, moved)
    assert after_reset.usable
    assert np.linalg.norm(expected.qpos - initial) > 0.1
    np.testing.assert_allclose(after_reset.qpos, expected.qpos, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "initial", [[0.0], [[0.0, 0.5]], [float("nan"), 0.5], [0.0, float("inf")]]
)
def test_initial_pose_requires_finite_vector(initial):
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    with pytest.raises(ValueError, match="qpos0"):
        ik.KeypointIK(model, [ik.Keypoint("hand", "hand", "site")], qpos0=initial)


@pytest.mark.parametrize("scope,expected", [(None, True), ((0,), False), ((1,), True)])
def test_quality_scope_ignores_only_unselected_limits(scope, expected):
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><compiler angle="radian"/><worldbody>
        <body><joint name="arm" range="-1 1"/><geom size=".1"/>
        <site name="a" pos=".3 0 0"/><site name="b" pos="0 .2 0"/>
        <body><joint name="finger" range="0 1"/><geom size=".02"/></body>
        </body></worldbody></mujoco>"""
    )
    q = np.array([0.3, 0.0])
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    points = {n: data.site_xpos[model.site(n).id].copy() for n in ("a", "b")}
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint(n, n, "site") for n in points],
        ik.IKConfig(quality_dofs=scope),
        qpos0=q,
    )
    result = solver.solve(0.0, points)
    assert bool(result.flags & Flag.JOINT_LIMIT) == expected
    assert result.usable and model.nv == 2


@pytest.mark.parametrize("scope", [(-1,), (True,), (0, 0), (0.5,), "0"])
def test_invalid_quality_scope_is_rejected(scope):
    with pytest.raises(ValueError, match="quality_dofs"):
        ik.IKConfig(quality_dofs=scope)


def test_quality_scope_model_bounds_and_json_list():
    assert ik.IKConfig(quality_dofs=[0, 1]).quality_dofs == (0, 1)
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    with pytest.raises(ValueError, match="quality_dofs"):
        ik.KeypointIK(
            model,
            [ik.Keypoint("hand", "hand", "site")],
            ik.IKConfig(quality_dofs=(model.nv,)),
        )


@pytest.mark.parametrize(
    "motion,scope,expected",
    [
        ("translation", (0,), True),
        ("translation", (1,), False),
        ("root_rotation", (5,), True),
        ("root_rotation", (3,), False),
        ("ball", (2,), True),
        ("ball", (0,), False),
    ],
)
def test_quality_scope_checks_selected_free_and_ball_axes(motion, scope, expected):
    joint = '<joint type="ball"/>' if motion == "ball" else "<freejoint/>"
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><body>{joint}<geom size=".1"/>
        <site name="x" pos=".3 0 0"/><site name="y" pos="0 .3 0"/>
        <site name="z" pos="0 0 .3"/></body></worldbody></mujoco>"""
    )
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint(n, n, "site") for n in ("x", "y", "z")],
        ik.IKConfig(quality_dofs=scope),
    )
    data = mujoco.MjData(model)

    def points(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return {n: data.site_xpos[model.site(n).id].copy() for n in ("x", "y", "z")}

    initial = model.qpos0.copy()
    assert solver.solve(0.0, points(initial)).usable
    jumped = initial.copy()
    if motion == "translation":
        jumped[0] = 0.1
    else:
        jumped[-4:] = [np.cos(0.6), 0, 0, np.sin(0.6)]
    result = solver.solve(1 / 90, points(jumped))
    assert max(result.residual.values()) < 1e-3
    assert bool(result.flags & Flag.GLITCH) == expected
    assert result.usable == (not expected)


def _points(model: mujoco.MjModel, qpos: np.ndarray, names: list[str]) -> list[dict]:
    data, out = mujoco.MjData(model), []
    for q in np.atleast_2d(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out.append({n: data.xpos[model.body(n).id].copy() for n in names})
    return out


def test_tracks_myoarm_reaches_on_its_couplings(arm: mujoco.MjModel) -> None:
    qpos = reaching_motion(arm, 30.0, 4.0, seed=1)
    solver = ik.KeypointIK(arm, [ik.Keypoint(n, n) for n in _ARM_POINTS])
    results = [
        solver.solve(k / 30, p) for k, p in enumerate(_points(arm, qpos, _ARM_POINTS))
    ]
    assert all(r.usable and r.flags == Flag.NONE for r in results)
    assert max(max(r.residual.values()) for r in results) < 5e-4
    solved = np.array([r.qpos for r in results])
    adr = arm.jnt_qposadr[independent_hinges(arm)]
    assert np.degrees(np.abs(solved[5:, adr] - qpos[5:, adr])).max() < 0.5
    if mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_JOINT, "gh_joint_r") >= 0:
        gh_adr = int(arm.joint("gh_joint_r").qposadr[0])
        dots = np.clip(
            np.abs(
                np.sum(
                    solved[5:, gh_adr : gh_adr + 4] * qpos[5:, gh_adr : gh_adr + 4],
                    axis=1,
                )
            ),
            0.0,
            1.0,
        )
        assert np.degrees(2.0 * np.arccos(dots)).max() < 0.5
    gh_slides = [
        int(arm.jnt_qposadr[j])
        for j in range(arm.njnt)
        if arm.joint(j).name.startswith(("gh_ap_", "gh_si_", "gh_ml_"))
    ]
    if gh_slides:
        np.testing.assert_allclose(solved[:, gh_slides], 0.0, atol=1e-12)
    projected = solved.copy()
    project_joint_couplings(JointCouplings.from_model(arm), projected)
    np.testing.assert_allclose(projected, solved, atol=1e-12)


def test_ik_feeds_the_shadow_model(arm: mujoco.MjModel) -> None:
    qpos = reaching_motion(arm, 30.0, 2.0, seed=2)
    solver = ik.KeypointIK(arm, [ik.Keypoint(n, n) for n in _ARM_POINTS])
    shadow = ShadowModel(arm, ShadowModelConfig(window=7, fatigue=False))
    frames = []
    for k, p in enumerate(_points(arm, qpos, _ARM_POINTS)):
        r = solver.solve(k / 30, p)
        frames.append(shadow.push(k / 30, r.qpos, flags=r.flags))
    assert sum(f is not None for f in frames) == 60 - 6


def test_missing_and_unconfident_keypoints() -> None:
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    solver = ik.KeypointIK(
        model, [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")]
    )
    data = mujoco.MjData(model)
    data.qpos[:] = [0.3, 1.0]
    mujoco.mj_kinematics(model, data)
    hand = data.site_xpos[0].copy()
    r = solver.solve(0.0, {"hand": hand}, {"hand": 0.9})
    assert not r.usable and Flag.MISSING in r.flags  # one point is not enough
    elbow = data.xpos[model.body("fore").id].copy()
    r = solver.solve(0.03, {"elbow": elbow, "hand": hand}, {"elbow": 0.2, "hand": 0.9})
    assert not r.usable and Flag.LOW_CONFIDENCE in r.flags
    r = solver.solve(0.06, {"elbow": elbow, "hand": hand})
    assert r.usable and r.flags == Flag.NONE
    np.testing.assert_allclose(r.qpos, [0.3, 1.0], atol=1e-4)


def test_unreachable_targets_flag_limits_and_residual() -> None:
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")],
        qpos0=np.array([0.0, 0.5]),
    )
    # The hand bent backwards: the elbow would have to go below 0.
    r = solver.solve(
        0.0, {"elbow": np.array([0.3, 0, 0]), "hand": np.array([0.5, 0, 0.1])}
    )
    assert Flag.JOINT_LIMIT in r.flags and Flag.IK_RESIDUAL in r.flags
    assert not r.usable
    assert r.qpos[1] >= 0.0


def test_rejected_pose_cannot_poison_the_next_ik_seed() -> None:
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")],
        qpos0=np.array([0.3, 1.0]),
    )
    before = solver.configuration.q.copy()
    bad = solver.solve(
        0, {"elbow": np.array([3.0, 0, 0]), "hand": np.array([5.0, 0, 0])}
    )
    assert not bad.usable
    np.testing.assert_array_equal(solver.configuration.q, before)
    data = mujoco.MjData(model)
    data.qpos[:] = before
    mujoco.mj_kinematics(model, data)
    good = {
        "elbow": data.xpos[model.body("fore").id].copy(),
        "hand": data.site_xpos[model.site("hand").id].copy(),
    }
    assert solver.solve(0.1, good).usable
    assert not solver.solve(0.2, good, {"elbow": np.nan, "hand": 1.0}).usable


def test_required_landmark_cannot_be_replaced_by_other_points() -> None:
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")],
        ik.IKConfig(min_keypoints=1, required_keypoints=("hand",)),
    )
    assert not solver.solve(0, {"elbow": np.array([0.3, 0, 0])}).usable


def test_a_jump_between_frames_is_a_glitch() -> None:
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    names = ["fore"]
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")],
        qpos0=np.array([0.0, 1.0]),
    )
    data = mujoco.MjData(model)

    def frame(q: list[float]) -> dict:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return {
            "elbow": data.xpos[model.body(names[0]).id].copy(),
            "hand": data.site_xpos[0].copy(),
        }

    assert solver.solve(0.0, frame([0.0, 1.0])).flags == Flag.NONE
    assert solver.solve(1 / 30, frame([0.02, 1.02])).flags == Flag.NONE
    assert Flag.GLITCH in solver.solve(2 / 30, frame([1.5, 2.0])).flags


@pytest.mark.parametrize("motion", ["root_translation", "root_rotation", "ball"])
def test_floating_and_ball_joint_jumps_are_rejected(motion: str) -> None:
    joint = '<joint type="ball"/>' if motion == "ball" else "<freejoint/>"
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><body>{joint}
        <geom type="sphere" size=".1"/>
        <site name="x" pos=".3 0 0"/><site name="y" pos="0 .3 0"/>
        <site name="z" pos="0 0 .3"/>
        </body></worldbody></mujoco>"""
    )
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint(name, name, "site") for name in ("x", "y", "z")],
    )
    data = mujoco.MjData(model)

    def points(qpos: np.ndarray) -> dict:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        return {
            name: data.site_xpos[model.site(name).id].copy() for name in ("x", "y", "z")
        }

    initial = model.qpos0.copy()
    assert solver.solve(0, points(initial)).usable
    jumped = initial.copy()
    if motion == "root_translation":
        jumped[0] = 0.1  # 9 m/s: below the scalar limit, above the root limit.
    else:
        jumped[-4:] = [np.cos(0.6), 0, 0, np.sin(0.6)]
    result = solver.solve(1 / 90, points(jumped))
    assert max(result.residual.values()) < 1e-3
    assert not result.usable and result.flags & Flag.GLITCH
    np.testing.assert_allclose(solver.configuration.q, initial)
    assert solver.solve(2 / 90, points(initial)).usable


@pytest.mark.parametrize(
    "field", ["max_residual", "max_joint_speed", "max_root_linear_speed"]
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_ik_quality_thresholds_fail_before_solving(field, value) -> None:
    with pytest.raises(ValueError, match=field):
        ik.IKConfig(**{field: value})


def test_noisy_keypoints_stop_early(arm: mujoco.MjModel) -> None:
    qpos = reaching_motion(arm, 30.0, 1.0, seed=4)
    rng = np.random.default_rng(0)
    frames = [
        {n: p + 0.003 * rng.standard_normal(3) for n, p in f.items()}
        for f in _points(arm, qpos, _ARM_POINTS)
    ]
    solver = ik.KeypointIK(arm, [ik.Keypoint(n, n) for n in _ARM_POINTS])
    results = [solver.solve(k / 30, f) for k, f in enumerate(frames)]
    # 3 mm noise never reaches the 0.1 mm tolerance; the step size ends the solve.
    assert np.mean([r.iterations for r in results[1:]]) < 10
    assert max(max(r.residual.values()) for r in results) < 0.02


def test_smoothing_prevents_flips_of_poorly_observed_joints(
    arm: mujoco.MjModel,
) -> None:
    # Pronation is the least observed joint; noise flips it between frames.
    qpos = reaching_motion(arm, 90.0, 6.0, seed=5)
    rng = np.random.default_rng(0)
    frames = [
        {n: p + 0.003 * rng.standard_normal(3) for n, p in f.items()}
        for f in _points(arm, qpos, _ARM_POINTS)
    ]
    glitches = {}
    for smoothing in (0.0, 1e-4):
        solver = ik.KeypointIK(
            arm,
            [ik.Keypoint(n, n) for n in _ARM_POINTS],
            ik.IKConfig(smoothing=smoothing),
        )
        results = [solver.solve(k / 90, f) for k, f in enumerate(frames)]
        glitches[smoothing] = sum(Flag.GLITCH in r.flags for r in results)
    assert glitches[1e-4] <= 0.5 * glitches[0.0] and glitches[0.0] >= 10


def test_preflight_frame_validation_and_qp_failure_recovery(monkeypatch) -> None:
    model = mujoco.MjModel.from_xml_string(_PLANAR)
    with pytest.raises(ValueError, match="frame_type"):
        ik.KeypointIK(model, [ik.Keypoint("hand", "hand", "unknown")])
    with pytest.raises(KeyError):
        ik.KeypointIK(model, [ik.Keypoint("hand", "missing_site", "site")])
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint("elbow", "fore"), ik.Keypoint("hand", "hand", "site")],
        qpos0=np.array([0.3, 1.0]),
    )
    before = solver.configuration.q.copy()

    def fail_solve(*args, **kwargs):
        raise ik.mink.NoSolutionFound("infeasible")

    monkeypatch.setattr(ik.mink, "solve_ik", fail_solve)
    result = solver.solve(
        0.0, {"elbow": np.array([0.3, 0, 0]), "hand": np.array([0.5, 0, 0])}
    )
    assert not result.usable and Flag.NOT_SOLVED in result.flags
    np.testing.assert_array_equal(solver.configuration.q, before)
    np.testing.assert_array_equal(result.qpos, before)


def test_coupled_and_narrow_slide_limits_reset_cost_and_optional_couplings() -> None:
    xml = (
        '<mujoco><compiler angle="radian"/><worldbody><body name="upper">'
        '<joint name="gh_ml" type="slide" axis="1 0 0" range="-0.0005 0.0035"/>'
        '<joint name="hinge" axis="0 1 0" range="-1 1"/>'
        '<joint name="coupled_slide" type="slide" axis="0 0 1" range="0 0.0016"/>'
        '<geom size=".05"/><site name="tip" pos="0.2 0 0"/></body></worldbody>'
        '<equality><joint joint1="coupled_slide" joint2="hinge" '
        'polycoef="0.0002 0.001 0 0 0"/></equality></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    solver = ik.KeypointIK(
        model,
        [ik.Keypoint("tip", "tip", "site")],
        ik.IKConfig(min_keypoints=1, smoothing=1e-2),
    )
    data = mujoco.MjData(model)
    q_rest = model.qpos0.copy()
    project_joint_couplings(JointCouplings.from_model(model), q_rest)
    data.qpos[:] = q_rest
    mujoco.mj_kinematics(model, data)
    tip = data.site_xpos[0].copy()
    r0 = solver.solve(0.0, {"tip": tip})
    assert r0.usable and Flag.JOINT_LIMIT not in r0.flags
    r1 = solver.solve(1 / 90, {"tip": tip})
    assert r1.usable and solver.posture.cost[0] == pytest.approx(0.9)
    solver.reset()
    assert solver.posture.cost[0] == pytest.approx(1e-4)
    with pytest.raises(ValueError, match="qpos"):
        solver.reset(np.array([np.nan, 0.0, 0.0]))

    uncoupled = ik.KeypointIK(
        model,
        [ik.Keypoint("tip", "tip", "site")],
        ik.IKConfig(min_keypoints=1, couplings=False),
        qpos0=np.array([0.0, 0.4, 0.001]),
    )
    assert uncoupled.configuration.q[2] == pytest.approx(0.001)
