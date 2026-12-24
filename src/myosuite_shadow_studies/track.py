"""Bind a tracked capture to a frozen study run."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

from myosuite_shadow.log import model_sha256
from myosuite_shadow.preflight import preflight
from myosuite_shadow.tracking_config import TrackingSetup
from myosuite_shadow_studies.protocol import TrialJournal


class StudyGuard:
    """Capture guard that enforces the requirements of a trial journal."""

    def __init__(self, journal: TrialJournal) -> None:
        self.journal = journal
        self.identity = {
            "tool": "myosuite-shadow-studies track",
            "study": journal.context,
        }

    def check(self, args: argparse.Namespace, setup: TrackingSetup) -> dict[str, Any]:
        """Check model, configuration, calibrations and preflight before capture."""
        requirements = self.journal.definition.data["requirements"]
        if requirements.get("model_sha256") not in (None, model_sha256(setup.model)):
            raise ValueError("study requires a different calibrated model")
        if requirements.get("tracking_config_sha256") not in (
            None,
            hashlib.sha256(args.config.read_bytes()).hexdigest(),
        ):
            raise ValueError("tracking configuration does not match the frozen study")
        calibration = setup.settings.get("calibration", {})
        if not isinstance(calibration, dict) or any(
            not calibration.get(name) for name in requirements["required_calibrations"]
        ):
            raise ValueError("study is missing required calibration records")
        report = preflight(args.config, live=args.frames is None)
        if report["status"] == "blocked":
            raise ValueError(
                "study preflight is blocked; run myosuite-shadow-preflight for details"
            )
        context = self.journal.context
        if setup.settings.get("metadata", {}).get("study", context) != context:
            raise ValueError("configured study context disagrees with the study run")
        bound = self.journal.session_path
        if bound and Path(bound).resolve() != args.log_dir.resolve():
            raise ValueError("study run is already bound to another session")
        return {"study": context, "study_preflight": report}

    def bind(self, log_dir: Path) -> None:
        """Record the session directory in the journal."""
        self.journal.bind_session(log_dir)
