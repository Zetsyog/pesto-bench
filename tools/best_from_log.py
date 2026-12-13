#!/usr/bin/env python3
"""Build a finetune best-runs file (--load-best) from a finetune log.

The sweep lines of the log (between `Starting finetuning...` and
`Measuring performance of the best runs...`) give one time per configuration;
the fastest --top-n are written in the format of `finetune --save-best`.

    python3 tools/best_from_log.py run.log -o best.json
    python3 tools/finetune ... --load-best best.json

A log file can hold several experiments (--log-file appends): the last one with a
sweep is used, see --list and --experiment. See doc/Finetune.md, section
"Restarting from the best runs".
"""

import argparse
import json
import re
import sys

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

# pylint: disable=wrong-import-position
from finetune.bestruns import FORMAT_VERSION, parse_best_runs  # noqa: E402

LINE_RE = re.compile(
    r"^\d+-\d+-\d+ (?P<time>\d+:\d+:\d+) \[(?P<level>\w+)\] finetune: (?P<msg>.*)$"
)
DATE_RE = re.compile(r"^(?P<date>\d+-\d+-\d+ \d+:\d+:\d+) ")
OPTION_RE = re.compile(r"^\t(?P<key>[^\t:][^:]*):\s*(?P<value>.*)$")
PARAM_RE = re.compile(r"^\t\t(?P<name>[^:\s]+):\t")

EXPERIMENT_START = "Starting finetune script..."
OPTIONS_START = "Parsed options:"
OPTIONS_END = "Starting experiment..."
SWEEP_START = "Starting finetuning..."
SWEEP_END = "Measuring performance of the best runs..."
NAME_WIDTH = 15  # finetune truncates names and values to 15 characters


@dataclass
class LogExperiment:
    """One experiment of the log."""

    start: str = ""
    options: dict[str, str] = field(default_factory=dict)
    param_names: list[str] = field(default_factory=list)  # from the options block
    header: Optional[list[str]] = None  # sweep header, None if there is no sweep
    sweep: list[tuple[float, list[int]]] = field(default_factory=list)
    n_failed: int = 0
    n_pruned: int = 0  # --sweep-timeout-ratio: too slow for the top N, not failed
    complete: bool = False

    @property
    def has_sweep(self) -> bool:
        """True if the experiment ran a sweep (not one restarted with --load-best)."""
        return self.header is not None


def parse_log(lines) -> list[LogExperiment]:  # pylint: disable=too-many-branches
    """Split the log into experiments and parse their options and sweep."""
    experiments: list[LogExperiment] = []
    exp: Optional[LogExperiment] = None
    state = None  # None, "options", "sweep_header", "sweep"
    for raw in lines:
        raw = raw.rstrip("\n")
        m = LINE_RE.match(raw)
        if not m:
            continue
        msg = m.group("msg")
        if msg == EXPERIMENT_START or exp is None:
            exp = LogExperiment(start=DATE_RE.match(raw).group("date"))
            experiments.append(exp)
            state = None
            if msg == EXPERIMENT_START:
                continue

        if msg == OPTIONS_START:
            state = "options"
        elif msg == OPTIONS_END:
            state = None
        elif msg == SWEEP_START:
            state = "sweep_header"
        elif msg == SWEEP_END:
            if state in ("sweep_header", "sweep"):
                exp.complete = True
            state = None
        elif state == "options":
            p = PARAM_RE.match(msg)
            if p:
                exp.param_names.append(p.group("name"))
                continue
            o = OPTION_RE.match(msg)
            if o:
                exp.options[o.group("key").strip()] = o.group("value").strip()
        elif state == "sweep_header" and msg.startswith("\t"):
            # "<name> <name> ... score": names padded to 15 characters, and
            # "score" glued to a 15-character last name
            header = msg.rstrip()
            if header.endswith("score"):
                header = header[: -len("score")]
            exp.header = header.split()
            state = "sweep"
        elif state == "sweep" and m.group("level") == "INFO" and msg.startswith("\t"):
            _parse_sweep_line(exp, msg)
    return experiments


def _parse_sweep_line(exp: LogExperiment, msg: str) -> None:
    assert exp.header is not None
    n = len(exp.header)
    tokens = msg.split()
    if len(tokens) < n + 1:
        return
    try:
        values = [int(t) for t in tokens[:n]]
    except ValueError:
        return
    if len(tokens) != n + 1:
        if tokens[n + 1 :] == ["(Pruned)"]:
            exp.n_pruned += 1
        else:
            exp.n_failed += 1  # "N/A (...)", "S.00 (Timeout expired)"
        return
    try:
        time = float(tokens[n])
    except ValueError:
        exp.n_failed += 1
        return
    exp.sweep.append((time, values))


def full_param_names(exp: LogExperiment) -> list[str]:
    """Sweep header names, with the names truncated to 15 characters restored
    from the Parameters block of the options."""
    assert exp.header is not None
    names = []
    for short in exp.header:
        if len(short) < NAME_WIDTH:
            names.append(short)
            continue
        matches = [n for n in exp.param_names if n[:NAME_WIDTH] == short]
        if len(matches) != 1:
            raise ValueError(
                f"cannot recover the full name of parameter '{short}' "
                "(truncated to 15 characters in the sweep header)"
            )
        names.append(matches[0])
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate parameter names in the sweep header: {names}")
    return names


def best_runs_doc(
    exp: LogExperiment, top_n: int, log_path: Path
) -> dict:
    """The best-runs document of an experiment (fastest top_n sweep runs)."""
    names = full_param_names(exp)
    ranked = sorted(exp.sweep, key=lambda r: r[0])[:top_n]
    return {
        "version": FORMAT_VERSION,
        "complete": exp.complete,
        "options": {"log_file": str(log_path), "log_start": exp.start, **exp.options},
        "param_names": names,
        "runs": [
            {"params": dict(zip(names, values)), "time": time}
            for time, values in ranked
        ],
    }


def main(argv: Optional[list[str]] = None) -> int:  # pylint: disable=too-many-return-statements
    """Entry point. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="best_from_log",
        description="Build a finetune --load-best file from the sweep of a finetune log.",
    )
    parser.add_argument("log", type=Path, help="finetune log file (--log-file)")
    parser.add_argument(
        "-o", "--output", type=Path, metavar="FILE",
        help="best-runs file to write (required unless --list)",
    )
    parser.add_argument(
        "--top-n", type=int, default=None, metavar="N",
        help="number of configurations to keep (default: the experiment's "
        "'Top N runs', else 20)",
    )
    parser.add_argument(
        "--experiment", type=int, default=-1, metavar="K",
        help="experiment with a sweep to use, as numbered by --list; negative "
        "values count from the end (default: -1, the last one)",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="list the experiments of the log that have a sweep, then exit",
    )
    args = parser.parse_args(argv)

    try:
        with open(args.log, encoding="utf-8", errors="replace") as f:
            experiments = [e for e in parse_log(f) if e.has_sweep]
    except OSError as e:
        print(f"error: cannot read '{args.log}': {e}", file=sys.stderr)
        return 1

    if args.list:
        for i, e in enumerate(experiments):
            print(
                f"{i}\t{e.start}\t{e.options.get('Sources', '?')}\t"
                f"{len(e.sweep)} runs, {e.n_failed} failed"
                f"{f', {e.n_pruned} pruned' if e.n_pruned else ''}"
                f"{'' if e.complete else ', interrupted'}"
            )
        return 0

    if args.output is None:
        parser.error("-o/--output is required")
    if not experiments:
        print(f"error: no sweep found in '{args.log}'", file=sys.stderr)
        return 1
    try:
        exp = experiments[args.experiment]
    except IndexError:
        print(
            f"error: experiment {args.experiment} out of range "
            f"({len(experiments)} with a sweep, see --list)",
            file=sys.stderr,
        )
        return 1

    top_n = args.top_n
    if top_n is None:
        try:
            top_n = int(exp.options.get("Top N runs", 20))
        except ValueError:
            top_n = 20
    if top_n < 1:
        parser.error("--top-n must be at least 1")

    try:
        doc = best_runs_doc(exp, top_n, args.log)
        if not doc["runs"]:
            raise ValueError("the sweep has no successful run")
        parse_best_runs(doc)  # same checks as --load-best
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    try:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    except OSError as e:
        print(f"error: cannot write '{args.output}': {e}", file=sys.stderr)
        return 1

    print(
        f"{len(doc['runs'])} best of {len(exp.sweep)} runs "
        f"({exp.n_failed} failed{f', {exp.n_pruned} pruned' if exp.n_pruned else ''}) "
        f"written to '{args.output}'"
        f"{'' if exp.complete else ' (interrupted sweep)'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
