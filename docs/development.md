# Installing and developing study support

The runtime requires Python `>= 3.11`, MuJoCo `>= 3.16,<5` (`4.1.0` in `uv.lock` on Linux, Windows, and Apple Silicon macOS), `myo-sim >= 0.3.0`, and the MyoSuite `dev` commit [`9e80ef3d688d36d9607dc265bb7c16c39c0ff66d`](https://github.com/MyoHub/myosuite/commit/9e80ef3d688d36d9607dc265bb7c16c39c0ff66d). Specifically, MyoSuite provides inverse dynamics, static optimization, joint couplings and landmark definitions, and `myo-sim >= 0.3.0` provides the musculoskeletal models, spherical glenohumeral kinematics, and 3CC-r fatigue implementation. Software checks remain alpha-stage verification and require separate participant validation.

## Frozen installation and local checks

Synchronize the frozen environment, which includes `myo-sim` `0.3.0` from PyPI, and run the checks:

```bash
uv sync --frozen --extra test --python 3.12
uv lock --check
uv run --no-sync python -m pytest
uv run --no-sync python -m ruff check src tests benchmarks examples
uv run --no-sync python -m ruff format --check src tests benchmarks examples
```

For study use without test tools, select `--extra all` instead. Standard package
metadata also supports `python -m pip install ".[all]"`: it resolves the same
MyoSuite Git commit, but other dependencies are not frozen by that pip command.

Archive the shadow revision, lockfile, prepared model, acquisition configuration
and protocol. Session provenance records dependency/source commits and dirty
state. `myosuite-shadow` runs replay/report tools, `myosuite-shadow-track` runs
acquisition and `myosuite-shadow-validate` evaluates independent probes.
`myosuite-shadow-preflight` checks tracking configuration and geometry;
`myosuite-shadow-recordings` freezes, audits and reprocesses external recordings.

## Optional editable MyoSuite development

Realtime model calculations live in `myosuite_shadow.biomechanics`, acquisition and
logs in the rest of `myosuite_shadow`, and study protocols in
`myosuite_shadow_studies`. Offline analyses such as static optimization stay in
MyoSuite.
An optional sibling checkout can use this layout:

```text
parent/
  myosuite-shadow/
  myosuite/
```

Start that checkout from the pinned commit, then override only the installed
model package after synchronizing the frozen environment:

```bash
git clone https://github.com/MyoHub/myosuite.git ../myosuite
git -C ../myosuite checkout 9e80ef3d688d36d9607dc265bb7c16c39c0ff66d
uv pip install --no-deps --editable ../myosuite
uv run --no-sync python -m pytest
```

Use `uv run --no-sync` while editing. The next `uv sync` restores the published
pin; the editable override does not change the committed dependency or lock.
`--no-deps` assumes the already frozen dependencies remain compatible. Review
dependency changes explicitly.

Before a study uses edited model code, commit/archive its revision and local
changes, then update the published pin and lock together. Editable source files
are not frozen by `uv.lock`. Avoid silently mixing participants across model
revisions.

## CI and dependency updates

CI uses Ubuntu 24.04 and Windows 2025 with Python 3.12 and 3.15. The runner images
are pinned because their Conda installations supply HDF5 1.14 for source-built
Python 3.15 dependencies. Linux exposes that prefix through `LD_LIBRARY_PATH`;
Windows registers its DLL directory before importing h5py. The required-interface
step imports both h5py and pylsl, so missing native libraries cannot silently
reduce the all-extras test coverage. HDF5 provisioning does not depend on APT
mirrors, and the Linux setup step has a bounded duration.

The Checks workflow installs with `uv sync --frozen --extra test` and checks that
the installed MyoSuite commit is the one pinned in `pyproject.toml`. It then tests
the required interfaces and this package.

To update MyoSuite, change the commit in `pyproject.toml`, regenerate `uv.lock` and
run the tests. A MyoSuite release that contains the pinned `dev` state can replace
the Git pin. Local results below do not imply
that remote CI has passed.

## Local verification baseline

Shadow's combined local suite passed **522 tests** (Linux, Python 3.12, 2026-12-24), with Ruff lint/format and
`uv lock --check` passing. The publication audit found no credentials, generated
binaries, participant recordings or model weights among the candidate shadow
changes.

Before the realtime modules moved from MyoSuite to this package, the combined
MyoSuite checks on Windows, Python 3.12.7, MuJoCo 3.17.0 and NumPy
2.5.4 produced **372 passed, 4 expected failures and 5 failures**, including the
54 study-support tests. The five failures are four parity mismatches and a
registry check requiring unavailable KIT clips 971/972. All five were reproduced
against the unchanged original `dev` checkout at
`87f8ac4adb3498cefbbbb6b0fcabb76d16475d4f`, with tracked files clean and imports
verified to come from that original checkout. No study-support regression was
observed in those comparisons; the baseline/platform/data failures remain
unresolved. Frozen baselines and tolerances were retained.

The four parity node IDs are in `myosuite/tests/test_parity.py`:

| Test | First mismatch | Difference and tolerance |
|---|---|---|
| `test_parity[myoChallengeBaodingP2-v1]` | Step 34 reward | `1.0183083e-6`, tolerance `1e-6` |
| `test_parity[myoChallengeRelocateP1-v0]` | Step 4 observations | Maximum violating difference `0.00034794`, tolerance `0.0001` |
| `test_parity[myoHandReorient8-v0]` | Step 42 observations | Maximum violating difference `2.19520569`, tolerance `0.01` |
| `test_parity[myoLegRoughTerrainWalk-v0]` | Step 1 observations | Maximum violating difference `0.02777147`, tolerance `0.001` |

The missing dataset is an environment/data prerequisite, not a passing registry
check. Keep these limitations alongside local results and check the actual
remote workflow results separately.
