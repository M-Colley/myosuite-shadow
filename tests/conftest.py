"""Shared models."""

from __future__ import annotations

import mujoco
import pytest

from myosuite_shadow._myo_sim import load_named_model, load_welded_arm


@pytest.fixture(scope="session")
def elbow() -> mujoco.MjModel:
    """MyoSuite's 1-dof elbow with six muscles."""
    return load_named_model("myoElbowPose1D6MRandom-v0")


@pytest.fixture(scope="session")
def arm() -> mujoco.MjModel:
    """myoArm (myo_sim >= 0.3.0): welded-finger upper limb, fixed base."""
    return load_welded_arm(weld_wrist=False)
