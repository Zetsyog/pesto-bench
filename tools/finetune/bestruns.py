"""Best runs of the sweep (`--save-best`, `--load-best`).

The file lets an experiment restart from the sweep's top-N configurations without
redoing the sweep. See doc/Finetune.md, section "Restarting from the best runs".
"""

import json
import logging
import math

from pathlib import Path

from .options import FTOptions
from .params import FTParamInstance
from .results import _clean, options_dict, params_dict

logger = logging.getLogger("finetune")

FORMAT_VERSION = 1

BestRun = tuple[float, tuple[FTParamInstance, ...]]


def best_runs_dict(
    best_runs: list[BestRun], options: FTOptions, complete: bool
) -> dict:
    """The JSON document."""
    if best_runs:
        param_names = [p.name for p in best_runs[0][1]]
    else:
        # same order as the sweep tuples: non-dynamic parameters first
        param_names = [p.name for p in options.parameters if not p.dynamic]
        param_names += [p.name for p in options.parameters if p.dynamic]
    return _clean(
        {
            "version": FORMAT_VERSION,
            "complete": complete,
            "options": options_dict(options),
            "param_names": param_names,
            "runs": [
                {"params": params_dict(params), "time": time}
                for time, params in best_runs
            ],
        }
    )


def write_best_runs(
    path: Path, best_runs: list[BestRun], options: FTOptions, complete: bool
) -> None:
    """Write the best runs to path. Errors are logged, not raised."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(best_runs_dict(best_runs, options, complete), f, indent=2)
            f.write("\n")
        logger.info("Best runs written to '%s'.", path)
    except OSError as e:
        logger.error("Failed to write best runs to '%s': %s", path, e)


def parse_best_runs(doc: object) -> tuple[list[str], list[BestRun], bool]:
    """Validate a best-runs document. Returns (param_names, runs, complete).

    Raises ValueError on any problem."""
    if not isinstance(doc, dict):
        raise ValueError("not a JSON object")
    if doc.get("version") != FORMAT_VERSION:
        raise ValueError(
            f"unsupported version {doc.get('version')!r} (expected {FORMAT_VERSION})"
        )
    names = doc.get("param_names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("'param_names' must be a non-empty list of distinct names")
    runs = doc.get("runs")
    if not isinstance(runs, list):
        raise ValueError("'runs' must be a list")

    parsed: list[BestRun] = []
    for i, run in enumerate(runs):
        if not isinstance(run, dict):
            raise ValueError(f"run {i}: not an object")
        params = run.get("params")
        if not isinstance(params, dict) or set(params) != set(names):
            raise ValueError(f"run {i}: 'params' must have exactly {names}")
        for name in names:
            value = params[name]
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"run {i}: {name}={value!r} is not an integer")
        time = run.get("time")
        if (
            not isinstance(time, (int, float))
            or isinstance(time, bool)
            or not math.isfinite(time)
        ):
            raise ValueError(f"run {i}: 'time' must be a number")
        parsed.append(
            (float(time), tuple(FTParamInstance(n, params[n]) for n in names))
        )
    parsed.sort(key=lambda r: r[0])
    return names, parsed, bool(doc.get("complete", True))


def read_best_runs(path: Path) -> tuple[list[str], list[BestRun], bool]:
    """Read a best-runs file. Raises OSError or ValueError."""
    with open(path, "r", encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e}") from e
    return parse_best_runs(doc)
