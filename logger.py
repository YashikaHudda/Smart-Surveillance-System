from pathlib import Path

from cv_project.cv_utils import format_detection_message, log_event as _log_event


def log_event(snapshot_name, identity="Unknown"):
    """Record a detected identity and its snapshot path."""
    _log_event(
        "legacy",
        Path(snapshot_name),
        details=format_detection_message(identity),
        identity=identity,
    )
