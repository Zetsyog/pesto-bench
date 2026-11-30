"""Allows `python3 -m finetune` and `python3 tools/finetune`."""

import sys

if not __package__:
    # Run as `python3 tools/finetune`: sys.path[0] is this directory.
    # Replace it with its parent so the package imports as `finetune`.
    from pathlib import Path

    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from finetune.cli import main  # pylint: disable=wrong-import-position

main()
