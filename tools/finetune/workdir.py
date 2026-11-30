"""Per-run work directories.

Every run is built in its own temporary directory, so several finetunes can run
at the same time and nothing is written next to the benchmark sources.
Directories still alive at exit (Ctrl-C, crash) are removed by an atexit hook.
"""

import atexit
import logging
import shutil
import tempfile

from pathlib import Path
from typing import Optional

logger = logging.getLogger("finetune")

_live: set[Path] = set()


def create_workdir(root: Optional[Path] = None) -> Path:
    """Create a new work directory under root (default: the system temp dir)."""
    path = Path(tempfile.mkdtemp(prefix="finetune_", dir=root))
    _live.add(path)
    return path


def remove_workdir(path: Path) -> None:
    """Remove a work directory created by create_workdir()."""
    _live.discard(path)
    shutil.rmtree(path, ignore_errors=True)


def forget_workdir(path: Path) -> None:
    """Stop tracking a work directory (it was moved or must be kept)."""
    _live.discard(path)


@atexit.register
def remove_all_workdirs() -> None:
    """Remove every work directory not cleaned up yet."""
    for path in list(_live):
        remove_workdir(path)
