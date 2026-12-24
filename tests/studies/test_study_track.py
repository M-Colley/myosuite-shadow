"""Study runs guard tracked captures without study code in the functional package."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

import myosuite_shadow
from myosuite_shadow.log import read_session
from myosuite_shadow.track_cli import main as track_main
from myosuite_shadow.tracking import RawFrameWriter, TrackerFrame
from myosuite_shadow_studies.cli import main
from myosuite_shadow_studies.protocol import StudyDefinition, TrialJournal


def test_functional_package_never_imports_study_code():
    for path in Path(myosuite_shadow.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(n.startswith("myosuite_shadow_studies") for n in names), path


def _fixture(model: mujoco.MjModel, root: Path) -> tuple[Path, Path]:
    model_path = root / "subject.mjb"
    mujoco.mj_saveModel(model, str(model_path), None)
    settings = {
        "model": "subject.mjb",
        "keypoints": [
            {"name": "elbow", "frame": "r_ulna_radius_hand"},
            {"name": "wrist", "frame": "wrist", "frame_type": "site"},
        ],
        "shadow": {"window": 5, "fatigue": False, "checkpoint_every": 0},
    }
    config = root / "config.json"
    config.write_text(json.dumps(settings), encoding="utf-8")
    data = mujoco.MjData(model)
    data.qpos[:] = 1.2
    mujoco.mj_forward(model, data)
    raw = root / "frames.jsonl"
    with RawFrameWriter(raw) as writer:
        for k in range(20):
            writer.write(
                TrackerFrame(
                    time_s=k / 20,
                    source_id="recorded_camera",
                    sequence=k,
                    person_id="P07",
                    coordinate_frame="model_world",
                    positions={
                        "elbow": data.xpos[model.body("r_ulna_radius_hand").id],
                        "wrist": data.site_xpos[model.site("wrist").id],
                    },
                    position_tracked={"elbow": True, "wrist": True},
                )
            )
    return config, raw


def test_study_capture_context_and_automatic_trial_report(elbow, tmp_path):
    from myosuite_shadow_studies.analysis import study_report
    from myosuite_shadow_studies.catalog import StudyCatalog

    config, raw = _fixture(elbow, tmp_path)
    definition = StudyDefinition.from_dict(
        {
            "schema_version": 1,
            "study_id": "synthetic_capture",
            "protocol_version": "1",
            "conditions": {"hold": {"mass_kg": 0}},
            "trials": [{"trial_id": "hold1", "condition": "hold"}],
            "quality": {"min_coverage": 0.5},
            "outcomes": [
                {
                    "name": "torque",
                    "selector": "tau_0",
                    "semantic_id": "synthetic.elbow.required_torque",
                    "unit": "Nm",
                    "coordinate_frame": "model_joint",
                    "normalization": "none",
                    "method_version": "synthetic_v1",
                    "statistic": "time_mean",
                }
            ],
        }
    )
    journal = TrialJournal.create(
        tmp_path / "study.sqlite",
        definition,
        participant_id="SYNTHETIC_P01",
        run_id="r1",
    )
    journal.start("hold1", 0.0)
    journal.end(1.0)
    log = tmp_path / "session"
    main(
        [
            "track",
            str(journal.path),
            "--config",
            str(config),
            "--frames",
            str(raw),
            "--log-dir",
            str(log),
        ]
    )
    report = study_report(journal.path)
    assert read_session(log).record["metadata"]["study"] == journal.context
    assert report["trials"][0]["quality"]["raw_frames"] == 20
    assert report["trials"][0]["quality"]["status"] == "usable"
    assert "study_preflight" in read_session(log).record["metadata"]
    assert np.isfinite(report["trials"][0]["outcomes"]["torque"]["value"])
    with StudyCatalog(tmp_path / "catalog.sqlite") as catalog:
        assert len(catalog.add(report)) == 64
        assert catalog.list()[0]["definition_sha256"] == definition.sha256


def test_study_model_requirement_fails_before_capture_or_binding(elbow, tmp_path):
    config, raw = _fixture(elbow, tmp_path)
    definition = StudyDefinition.from_dict(
        {
            "schema_version": 1,
            "study_id": "wrong_model",
            "protocol_version": "1",
            "conditions": {"a": {}},
            "trials": [{"trial_id": "a1", "condition": "a"}],
            "outcomes": [],
            "requirements": {"model_sha256": "0" * 64},
        }
    )
    journal = TrialJournal.create(
        tmp_path / "study.sqlite",
        definition,
        participant_id="SYNTHETIC_P01",
        run_id="r1",
    )
    log = tmp_path / "never_opened"
    with pytest.raises(SystemExit):
        main(
            [
                "track",
                str(journal.path),
                "--config",
                str(config),
                "--frames",
                str(raw),
                "--log-dir",
                str(log),
            ]
        )
    assert not log.exists()
    assert journal.session_path is None


def test_study_resume_cannot_omit_journal_or_change_frozen_config(elbow, tmp_path):
    config, raw = _fixture(elbow, tmp_path)
    definition = StudyDefinition.from_dict(
        {
            "schema_version": 1,
            "study_id": "frozen",
            "protocol_version": "1",
            "conditions": {"a": {}},
            "trials": [{"trial_id": "a1", "condition": "a"}],
            "outcomes": [],
            "requirements": {
                "tracking_config_sha256": hashlib.sha256(
                    config.read_bytes()
                ).hexdigest()
            },
        }
    )
    journal = TrialJournal.create(
        tmp_path / "study.sqlite",
        definition,
        participant_id="SYNTHETIC_P01",
        run_id="r1",
    )
    log = tmp_path / "session"
    args = ["--config", str(config), "--frames", str(raw), "--log-dir", str(log)]
    main(["track", str(journal.path)] + args)
    before = {p.name: p.read_bytes() for p in log.iterdir() if p.is_file()}
    with pytest.raises(SystemExit):
        track_main(args + ["--resume"])
    settings = json.loads(config.read_text())
    settings["acquisition"] = {"max_age_s": 0.5}
    config.write_text(json.dumps(settings))
    with pytest.raises(SystemExit):
        main(["track", str(journal.path)] + args + ["--resume"])
    assert before == {p.name: p.read_bytes() for p in log.iterdir() if p.is_file()}


@pytest.mark.parametrize("evidence", [None, {}, [], "", False, 0])
def test_empty_required_calibration_is_rejected_before_binding(
    elbow, tmp_path, evidence
):
    config, raw = _fixture(elbow, tmp_path)
    settings = json.loads(config.read_text())
    settings["calibration"] = {"strength": evidence}
    config.write_text(json.dumps(settings))
    definition = StudyDefinition.from_dict(
        {
            "schema_version": 1,
            "study_id": "calibration",
            "protocol_version": "1",
            "conditions": {"a": {}},
            "trials": [{"trial_id": "a1", "condition": "a"}],
            "outcomes": [],
            "requirements": {"required_calibrations": ["strength"]},
        }
    )
    journal = TrialJournal.create(
        tmp_path / "study.sqlite",
        definition,
        participant_id="SYNTHETIC_P01",
        run_id="r1",
    )
    log = tmp_path / "never_opened"
    with pytest.raises(SystemExit):
        main(
            [
                "track",
                str(journal.path),
                "--config",
                str(config),
                "--frames",
                str(raw),
                "--log-dir",
                str(log),
            ]
        )
    assert not log.exists()
    assert journal.session_path is None
