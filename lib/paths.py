"""Canonical repository paths — single source of truth.

The projects root is the most load-bearing path in the system: checkpoints
are written under it, tool events are attributed against it, and the Backlot
board watches it. Define it once.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# Overridable for staging/screenshots/tests. Everything — checkpoint writes,
# event attribution, the Backlot board — follows the same root.
PROJECTS_DIR = Path(os.environ.get("OPENMONTAGE_PROJECTS_DIR") or (REPO_ROOT / "projects"))


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON through a temp file so a crash never truncates ``path``."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: a reader still holds the file open
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)  # a no-op once published


_MEDIA_SUFFIXES = frozenset(
    ".mp4 .mov .mkv .avi .webm .m4v .wav .mp3 .m4a .aac .flac .ogg".split()
)


def transcript_filename(media: Path) -> str:
    """``<stem>_transcript.json``, keeping the extension if two media share a stem."""
    twins = [
        p for p in media.parent.glob("*")
        if p.stem == media.stem and p.name != media.name
        and p.suffix.lower() in _MEDIA_SUFFIXES
    ]
    return f"{media.name if twins else media.stem}_transcript.json"
