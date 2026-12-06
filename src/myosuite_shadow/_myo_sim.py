"""Runtime helpers for ``myo_sim >= 0.3.0`` models and version verification."""

from __future__ import annotations

import importlib.util
import re
import warnings
from types import ModuleType

import mujoco

MIN_MYO_SIM_VERSION: tuple[int, int] = (0, 3)

# Glenohumeral socket-translation slide DOFs supported by glenoid bone contacts.
GH_SOCKET_PREFIXES: tuple[str, ...] = ("gh_ap_", "gh_si_", "gh_ml_")

# Scapuloclavicular coordinates stabilized primarily by passive ligaments/contacts.
GIRDLE_SPRING_PREFIXES: tuple[str, ...] = ("sternoclavicular_r1_", "acromioclavicular_")

# Scapulothoracic girdle coordinates unobservable from distal upper-limb keypoints.
GIRDLE_POSTURE_PREFIXES: tuple[str, ...] = ("sternoclavicular_", "acromioclavicular_")


def _parse_major_minor(version_str: str) -> tuple[int, int] | None:
    parts = re.findall(r"\d+", version_str)
    if len(parts) < 2:
        return None
    return int(parts[0]), int(parts[1])


def require_myo_sim() -> ModuleType:
    """Import ``myo_sim`` and enforce ``>= 0.3.0``."""
    import myo_sim

    ver = getattr(myo_sim, "__version__", "")
    parsed = _parse_major_minor(str(ver))
    if parsed == (0, 0) and "unknown" in str(ver):
        if importlib.util.find_spec("myo_sim.physics.gh_kinematics") is not None:
            return myo_sim
    if parsed is None or parsed < MIN_MYO_SIM_VERSION:
        raise RuntimeError(f"myosuite-shadow requires myo-sim >= 0.3.0, got {ver!r}")
    return myo_sim


def load_welded_arm(*, weld_wrist: bool = False) -> mujoco.MjModel:
    """Compile ``myoarm_r`` with fingers welded via ``myo_sim.build.hand``."""
    myo_sim = require_myo_sim()
    from myo_sim.build.hand import weld_hand_fingers

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attaching a spec with an empty prefix.*",
            category=UserWarning,
        )
        spec = myo_sim.load_spec("myoarm_r", build_kwargs={"postures": True})
        weld_hand_fingers(spec, sides=("r",), weld_wrist=weld_wrist)
        return spec.compile()


def load_named_model(name: str) -> mujoco.MjModel:
    """Load a ``myo_sim`` 0.3 registry model or registered MyoSuite environment."""
    myo_sim = require_myo_sim()
    if name in ("myoArmReachRandom-v0", "myoArmReachFixed-v0"):
        return load_welded_arm(weld_wrist=False)
    if name in myo_sim._COMPOSED_MODELS or name in myo_sim.REGISTRY:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Attaching a spec with an empty prefix.*",
                category=UserWarning,
            )
            return myo_sim.load_model(name)
    from myosuite import make_env

    env = make_env(name)
    model = env.unwrapped.model
    env.close()
    return model
