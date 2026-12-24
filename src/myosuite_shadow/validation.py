"""Comparing estimates with measurements: EMG, MVC probes, endurance times.

Building blocks for validating the shadow model against people (the prototype's
``docs/validation_study.md``, hypotheses H1-H3):

* :func:`load_xdf` reads a LabRecorder file (EMG, dynamometer, these estimates
  and markers on one LSL time base; needs ``pyxdf``);
* :func:`emg_envelope` and :func:`emg_median_frequency` process surface EMG
  (SENIAM-style band-pass, rectification, low-pass; Welch spectra);
* :func:`sample_at` resamples any stream onto estimate or probe times;
* :func:`residual_capacity` gives the model's ``1 - MF`` of a muscle group;
* :func:`concordance_correlation` (Lin) and
  :func:`repeated_measures_correlation`
  (Bakdash and Marusich) are the agreement statistics.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal, stats

from myosuite_shadow.flags import Flag
from myosuite_shadow.log import Session


def load_xdf(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Streams of an XDF file by name: ``(timestamps, samples)`` on the LSL clock.

    Args:
        path: LabRecorder ``.xdf`` file.

    Returns:
        Stream name -> ``(t, x)`` with ``x`` of shape ``(n, channels)`` (string
        streams such as markers keep their values as an object array).
    """
    import pyxdf  # noqa: PLC0415

    streams, _ = pyxdf.load_xdf(str(path))
    out = {}
    for s in streams:
        name = s["info"]["name"][0]
        if name in out:
            raise ValueError(
                f"XDF contains duplicate stream name {name!r}; "
                "select streams by identity before analysis"
            )
        out[name] = (
            np.asarray(s["time_stamps"], dtype=float),
            np.asarray(s["time_series"]),
        )
    return out


def emg_envelope(
    emg: np.ndarray,
    fs: float,
    *,
    band: tuple[float, float] = (20.0, 450.0),
    lowpass: float = 6.0,
    order: int = 4,
) -> np.ndarray:
    """Linear envelope: zero-phase band-pass, full-wave rectification, low-pass.

    Args:
        emg: ``(n,)`` or ``(n, channels)`` raw EMG.
        fs: Sampling rate [Hz].
        band: Band-pass corners [Hz]; the upper one is capped below Nyquist.
        lowpass: Envelope cut-off [Hz].
        order: Butterworth order of each filter.

    Returns:
        The envelope, same shape as *emg*.
    """
    hi = min(band[1], 0.45 * fs)
    bp = signal.butter(order, (band[0], hi), btype="bandpass", fs=fs, output="sos")
    lp = signal.butter(order, lowpass, btype="lowpass", fs=fs, output="sos")
    x = np.abs(signal.sosfiltfilt(bp, np.asarray(emg, dtype=float), axis=0))
    return signal.sosfiltfilt(lp, x, axis=0)


def emg_median_frequency(
    emg: np.ndarray,
    fs: float,
    *,
    window_s: float = 0.5,
    step_s: float = 0.25,
    band: tuple[float, float] = (20.0, 450.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Median frequency of the EMG spectrum over sliding windows (falls with fatigue).

    Args:
        emg: ``(n,)`` raw EMG of one channel.
        fs: Sampling rate [Hz].
        window_s: Window length [s].
        step_s: Step between windows [s].
        band: Frequencies considered [Hz].

    Returns:
        Window centre times [s from the first sample] and median frequencies [Hz].
    """
    x = np.asarray(emg, dtype=float)
    if x.ndim != 1 or not np.isfinite(fs) or fs <= 0:
        raise ValueError("one EMG channel and a positive finite sample rate required")
    if not np.isfinite([window_s, step_s, *band]).all() or min(window_s, step_s) <= 0:
        raise ValueError("window/step and frequency band must be finite and positive")
    n, step = int(window_s * fs), int(step_s * fs)
    if n < 2 or step < 1 or not 0 <= band[0] < min(band[1], fs / 2):
        raise ValueError(
            "window, step and frequency band must resolve at this sample rate"
        )
    centres, mdf = [], []
    for start in range(0, len(x) - n + 1, step):
        centres.append((start + n / 2) / fs)
        segment = x[start : start + n]
        if not np.isfinite(segment).all():
            mdf.append(float("nan"))
            continue
        f, p = signal.welch(segment, fs=fs, nperseg=min(n, 256))
        keep = (f >= band[0]) & (f <= min(band[1], fs / 2))
        cum = np.cumsum(p[keep])
        if not len(cum) or not np.isfinite(cum[-1]) or cum[-1] <= 0:
            mdf.append(float("nan"))
            continue
        mdf.append(float(f[keep][np.searchsorted(cum, cum[-1] / 2)]))
    return np.array(centres), np.array(mdf)


def sample_at(
    t_src: np.ndarray,
    values: np.ndarray,
    t_dst: np.ndarray,
    *,
    max_gap: float | None = None,
    break_before: np.ndarray | None = None,
) -> np.ndarray:
    """Linear interpolation of a stream onto other times (NaN outside it or in gaps).

    Args:
        t_src: ``(n,)`` increasing source times.
        values: ``(n,)`` or ``(n, k)`` source values.
        t_dst: ``(m,)`` target times.
        max_gap: Source gaps longer than this [s] give NaN instead of a bridge.
        break_before: Boolean per source sample; do not interpolate across a
            reset immediately before that sample. Exact samples are retained.

    Returns:
        ``(m,)`` or ``(m, k)`` values.
    """
    t_src, t_dst = np.asarray(t_src, dtype=float), np.asarray(t_dst, dtype=float)
    v = np.asarray(values, dtype=float)
    if t_src.ndim != 1 or t_dst.ndim != 1 or v.ndim not in (1, 2):
        raise ValueError("times must be vectors and values a vector or matrix")
    if len(t_src) != len(v) or not np.isfinite(t_src).all():
        raise ValueError("source times must be finite and match values")
    if np.any(np.diff(t_src) <= 0):
        raise ValueError("source times must increase strictly")
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap <= 0):
        raise ValueError("max_gap must be finite and positive")
    breaks = (
        np.zeros(len(t_src), dtype=bool)
        if break_before is None
        else np.asarray(break_before, dtype=bool)
    )
    if breaks.shape != t_src.shape:
        raise ValueError("break_before must match source times")
    flat = v.ndim == 1
    v = v[:, None] if flat else v
    if not len(t_src):
        shape = (len(t_dst),) if flat else (len(t_dst), v.shape[1])
        return np.full(shape, np.nan)
    if len(t_src) == 1:
        out = np.full((len(t_dst), v.shape[1]), np.nan, dtype=float)
        hit = t_dst == t_src[0]
        if hit.any():
            out[hit] = v[0]
    else:
        idx = np.clip(np.searchsorted(t_src, t_dst, side="left"), 1, len(t_src) - 1)
        hit_lo = t_dst == t_src[idx - 1]
        hit_hi = t_dst == t_src[idx]
        inside = (t_dst > t_src[idx - 1]) & (t_dst < t_src[idx])
        invalid = breaks[idx].copy()
        if max_gap is not None:
            invalid |= (t_src[idx] - t_src[idx - 1]) > max_gap
        interp_mask = inside & ~invalid
        if interp_mask.all():
            alpha = ((t_dst - t_src[idx - 1]) / (t_src[idx] - t_src[idx - 1]))[:, None]
            u = v[idx - 1]
            out = v[idx] - u
            out *= alpha
            out += u
        else:
            out = np.full((len(t_dst), v.shape[1]), np.nan, dtype=float)
            if hit_lo.any():
                out[hit_lo] = v[idx[hit_lo] - 1]
            if hit_hi.any():
                out[hit_hi] = v[idx[hit_hi]]
            if interp_mask.any():
                j = idx[interp_mask]
                alpha = (
                    (t_dst[interp_mask] - t_src[j - 1]) / (t_src[j] - t_src[j - 1])
                )[:, None]
                u = v[j - 1]
                diff = v[j] - u
                diff *= alpha
                diff += u
                out[interp_mask] = diff
    return out[:, 0] if flat else out


def residual_capacity(
    session: Session, muscles: Sequence[str], times: np.ndarray
) -> np.ndarray:
    """Descriptive mean ``1 - MF``; use ``mvc_capacity`` for predicted joint MVC.

    Args:
        session: A session read with :func:`~myosuite_shadow.read_session`.
        muscles: Actuator names of the group (e.g. the elbow flexors).
        times: Session times [s].

    Returns:
        ``(len(times),)`` residual capacity in [0, 1].
    """
    if session.fatigue is None:
        raise ValueError("the session has no fatigue estimates")
    idx = [session.actuators.index(m) for m in muscles]
    rc = 1.0 - session.fatigue[:, idx].mean(axis=1)
    return sample_at(
        session.time,
        rc,
        times,
        max_gap=session.record["config"].get("max_gap", 0.25),
        break_before=(session.flags & int(Flag.AFTER_GAP)) != 0,
    )


def mvc_capacity(
    session: Session,
    model: Any,
    joint: str,
    times: np.ndarray,
    postures: np.ndarray,
    *,
    direction: float = 1.0,
    reject_flags: int = int(
        Flag.INFERRED
        | Flag.LOW_CONFIDENCE
        | Flag.MISSING
        | Flag.IK_RESIDUAL
        | Flag.GLITCH
        | Flag.NOT_SOLVED
        | Flag.ROOT_RESIDUAL
    ),
) -> np.ndarray:
    """Predict signed maximal joint torque at independent MVC probe postures.

    Uses muscle strength, moment arms, passive torque and each muscle's fatigue
    cap. Missing, flagged or untracked intervals return NaN.

    Args:
        session: Recorded estimates and model provenance.
        model: The session's calibrated model.
        joint: Measured scalar joint.
        times: Probe times on the session clock [s].
        postures: Actual measured probe postures, shape ``(len(times), nq)``.
        direction: Signed contraction direction.
        reject_flags: Quality bits excluded from probe prediction.

    Returns:
        Signed predicted net joint torques [N m or N], NaN if unsupported.
    """
    from myosuite_shadow.calibration import max_joint_torque
    from myosuite_shadow.log import model_sha256

    times, postures = np.asarray(times, float), np.asarray(postures, float)
    if postures.shape != (len(times), model.nq) or not np.isfinite(postures).all():
        raise ValueError("probe postures must be finite with shape (n, model.nq)")
    if model_sha256(model) != session.record["model_sha256"]:
        raise ValueError("MVC predictions require the session's calibrated model")
    if session.fatigue is None:
        raise ValueError("the session has no fatigue estimates")
    mf = session.fatigue.copy()
    mf[(session.flags & reject_flags) != 0] = np.nan
    sampled = sample_at(
        session.time,
        mf,
        times,
        max_gap=session.record["config"].get("max_gap", 0.25),
        break_before=(session.flags & int(Flag.AFTER_GAP)) != 0,
    )
    torque = np.full(len(times), np.nan)
    for i, (qpos, fatigue) in enumerate(zip(postures, sampled)):
        if np.isfinite(fatigue).all():
            torque[i] = max_joint_torque(
                model, qpos, joint, direction, max_activation=1.0 - fatigue
            )[0]
    return torque


def concordance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's concordance correlation coefficient (agreement, not just correlation)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 2:
        return float("nan")
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    denominator = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return float(2 * cov / denominator) if denominator > 0 else float("nan")


def repeated_measures_correlation(
    x: np.ndarray, y: np.ndarray, subject: Sequence[Any]
) -> dict[str, float]:
    """Within-participant correlation of paired measurements (needs ``pandas``).

    Implements the repeated measures correlation of Bakdash and Marusich (2017),
    the same estimator as ``rmcorr`` in R. It is the correlation of ``x`` and
    ``y`` after removing each participant's mean, with the degrees of freedom
    reduced by the number of participants. Pairs with a non-finite value or a
    missing participant are dropped.

    Args:
        x, y: Paired values (e.g. model residual capacity and normalised MVC).
        subject: Participant of each pair.

    Returns:
        ``r``, ``dof``, ``pval`` (two-sided) and the 95 % confidence interval
        (``ci_low``, ``ci_high``; Fisher z with standard error
        ``1 / sqrt(dof - 1)``, not rounded).

    Raises:
        ValueError: With fewer than 3 participants, with fewer than 2 residual
            degrees of freedom, or if a variable has no within-participant
            variance.
    """
    import pandas as pd  # noqa: PLC0415

    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    group, _ = pd.factorize(pd.Series(list(subject)))  # -1 marks a missing subject
    keep = np.isfinite(x_arr) & np.isfinite(y_arr) & (group >= 0)
    x_arr, y_arr = x_arr[keep], y_arr[keep]
    group, _ = pd.factorize(group[keep])
    n_subjects = int(group.max()) + 1 if len(group) else 0
    if n_subjects < 3:
        raise ValueError("repeated measures correlation needs at least 3 participants")
    dof = len(x_arr) - n_subjects - 1
    if dof < 2:
        raise ValueError("repeated measures correlation needs at least 2 residual dof")

    counts = np.bincount(group, minlength=n_subjects)
    xc = x_arr - (np.bincount(group, x_arr, n_subjects) / counts)[group]
    yc = y_arr - (np.bincount(group, y_arr, n_subjects) / counts)[group]
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    if sxx <= 0 or syy <= 0:
        raise ValueError("no within-participant variance in x or y")
    r = float(np.clip(sxy / np.sqrt(sxx * syy), -1.0, 1.0))

    # F test of the common slope in the ANCOVA y ~ subject + x, i.e. t with dof.
    t_stat = r * np.sqrt(dof / max(1.0 - r * r, np.finfo(float).tiny))
    pval = float(2 * stats.t.sf(abs(t_stat), dof))
    z, half = np.arctanh(r), stats.norm.ppf(0.975) / np.sqrt(dof - 1)
    return {
        "r": r,
        "dof": float(dof),
        "pval": pval,
        "ci_low": float(np.tanh(z - half)),
        "ci_high": float(np.tanh(z + half)),
    }
