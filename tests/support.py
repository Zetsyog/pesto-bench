"""Shared test helpers: puts tools/ on sys.path so `import finetune` works."""

import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

# keep the expected parse errors out of the test output
import logging  # noqa: E402  # pylint: disable=wrong-import-position

logging.getLogger("finetune").addHandler(logging.NullHandler())
logging.getLogger("finetune").propagate = False
