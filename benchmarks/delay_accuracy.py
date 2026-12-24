"""Delay against accuracy of live muscle estimates for seated reaching on myoArm.

Random minimum-jerk reaches are generated at 1.8 kHz; their noise-free
kinematics and static optimization are the reference. The shadow model sees
the 90 Hz poses with Gaussian rotational tracking noise on hinge and ball
joints and estimates each frame ``lag`` poses behind the newest. Reported: RMS
error of the activations (all muscles and frames), 3-DOF glenohumeral shoulder
torque vector RMS, elbow torque RMS, and the median update cost. ``qacc = 0``
is the quasi-static alternative to waiting for accelerations::

    python benchmarks/delay_accuracy.py
"""

from __future__ import annotations

import argparse

import numpy as np
from myosuite.biomechanics.inverse_dynamics import clip_kinematics

from myosuite_shadow import (
    ShadowModel,
    ShadowModelConfig,
    add_tracking_noise,
    reaching_motion,
)
from myosuite_shadow._myo_sim import load_named_model
from myosuite_shadow.biomechanics.streaming_kinematics import StreamingKinematics
from myosuite_shadow.pipeline import configure_optimizer

CASES = ((7, 0), (11, 0), (7, 3), (11, 5), (15, 7), (21, 10), (31, 15))
EDGE = 30  # frames dropped at either end (window fill, clip boundary)


def main() -> None:
    """Run every window/lag case at two noise levels and print Markdown tables."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rate", type=float, default=90.0, help="tracking rate [Hz]")
    p.add_argument("--duration", type=float, default=10.0, help="motion length [s]")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model = load_named_model("myoArmReachRandom-v0")
    up = 20
    fine = reaching_motion(model, args.rate * up, args.duration, args.seed)
    truth = clip_kinematics(model, fine, 1.0 / (args.rate * up))
    idx = np.arange(0, len(fine), up)
    times = idx / (args.rate * up)
    ref_so, _, _ = configure_optimizer(model)
    ref_frames = [
        ref_so.solve(truth.qpos[i], truth.qvel[i], truth.qacc[i]) for i in idx
    ]
    ref_act = np.array([r.activation for r in ref_frames])
    ref_tau = np.array([r.joint_torque for r in ref_frames])
    joint_names = {model.joint(j).name for j in range(model.njnt)}
    if "gh_joint_r" in joint_names:
        gh_adr = int(model.joint("gh_joint_r").dofadr[0])
        gh_dofs = np.arange(gh_adr, gh_adr + 3)
    else:
        gh_dofs = np.array(
            [
                int(model.joint(n).dofadr[0])
                for n in ("elv_angle_r", "shoulder_elv_r", "shoulder_rot_r")
            ],
            dtype=int,
        )
    el_dof = int(model.joint("elbow_flexion_r").dofadr[0])
    peak_gh = float(np.linalg.norm(ref_tau[:, gh_dofs], axis=1).max())
    peak_el = float(np.abs(ref_tau[:, el_dof]).max())
    print(
        f"myoArm, {len(idx)} frames at {args.rate:g} Hz, peak torque shoulder "
        f"{peak_gh:.1f} N m, elbow {peak_el:.1f} N m\n"
    )

    def errors(k: np.ndarray, act: np.ndarray, tau: np.ndarray) -> tuple:
        keep = (k >= EDGE) & (k < len(idx) - EDGE)
        a = float(np.sqrt(np.mean((act[keep] - ref_act[k[keep]]) ** 2)))
        gh_diff = tau[keep][:, gh_dofs] - ref_tau[k[keep]][:, gh_dofs]
        ts = float(np.sqrt(np.mean(np.sum(gh_diff**2, axis=1))))
        te = float(
            np.sqrt(np.mean((tau[keep, el_dof] - ref_tau[k[keep], el_dof]) ** 2))
        )
        return a, ts, te

    for noise in (0.5, 1.0):
        noisy = add_tracking_noise(model, fine[idx], noise, args.seed + 1)
        print(f"Tracking noise {noise} deg per rotational axis\n")
        print(
            "| Window | Lag | Delay [ms] | Activation RMS | Shoulder torque "
            "RMS [N m] | Elbow torque RMS [N m] | Update [ms] |"
        )
        print("|---|---|---|---|---|---|---|")
        for window, lag in CASES:
            shadow = ShadowModel(
                model, ShadowModelConfig(window=window, lag=lag, fatigue=False)
            )
            frames = [shadow.push(t, q) for t, q in zip(times, noisy)]
            frames = [f for f in frames if f is not None]
            k = np.arange(len(frames)) + window - 1 - lag
            act = np.array([f.optimization.activation for f in frames])
            tau = np.array([f.optimization.joint_torque for f in frames])
            a, ts, te = errors(k, act, tau)
            ms = np.median([f.compute_ms for f in frames])
            print(
                f"| {window} | {lag} | {1e3 * lag / args.rate:.0f} | {a:.3f} | "
                f"{ts:.3f} | {te:.3f} | {ms:.2f} |"
            )
        # Quasi-static: no delay, accelerations dropped.
        stream = StreamingKinematics(model, window=7, lag=0)
        so, _, _ = configure_optimizer(model)
        act, tau = [], []
        for t, q in zip(times, noisy):
            s = stream.push(t, q)
            if s is not None:
                r = so.solve(s.qpos, s.qvel, np.zeros(model.nv))
                act.append(r.activation)
                tau.append(r.joint_torque)
        k = np.arange(len(act)) + 6
        a, ts, te = errors(k, np.array(act), np.array(tau))
        print(f"| 7, `qacc = 0` | 0 | 0 | {a:.3f} | {ts:.3f} | {te:.3f} | |\n")


if __name__ == "__main__":
    main()
