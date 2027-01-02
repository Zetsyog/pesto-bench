#!/usr/bin/env python3
"""Show the best results of the article experiments (scripts/article/run.py).

Scans every date of results/article/<date>/<suite>/<size>/<experiment>/<bench>[_<schedule>].json,
from ARTICLE_SINCE on, keeps one result per run (suite, size, experiment, bench, schedule) and
prints a table:

    scripts/article/results.py                          # best correct result of every run
    scripts/article/results.py --pick latest -s npdp    # most recent result instead
    scripts/article/results.py --pick all -b gemm       # every result, oldest first
    scripts/article/results.py --view long --params     # one line per run, with parameters
    scripts/article/results.py --incorrect              # also the best incorrect result
    scripts/article/results.py --format csv > best.csv
    scripts/article/results.py --format ods -o results/article/data_article.generated.ods

See doc/Experiments.md, section "Results".
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import statistics
import sys
import tomllib

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

_spec = importlib.util.spec_from_file_location(
    "article_run", Path(__file__).resolve().parent / "run.py"
)
article = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(article)
_spec = importlib.util.spec_from_file_location(
    "article_ods", Path(__file__).resolve().parent / "ods.py"
)
ods = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ods)

TIMEOUT_ERROR = "Timeout expired"  # tools/finetune/run.py
IGNORED_OPTIONS = {"save_best", "load_best"}  # don't change what is measured
POLICIES = ("best", "latest", "median", "all")
STATUS_LABELS = {
    "no-correct": "no correct result",
    "baseline-error": "baseline error",
    "interrupted": "interrupted",
    "unreadable": "unreadable",
}
PROTECTED_OUTPUT = "data_article.ods"  # the hand-maintained spreadsheet: never written
DEFAULT_LOADBALANCE = article.ROOT / "results" / "loadbalance"  # summaries of loadbalance.py
NO_PARALLEL_LOOP = "no '#pragma omp parallel for' region found"  # tools/loadbalance
# Runs whose older results are not comparable: (suite, size, experiment, bench) -> since
RUN_SINCE = {
    # faster on 2026-12-15, but with older sources, and the balance is that of 2026-12-28
    ("polybench", "xl2", "polybench-pesto-tpz", "trisolv"): "2026-12-28",
    # 1% faster on 2026-12-14, with the same tile sizes, but before the last campaign
    ("polybench", "xl", "polybench-pesto-tpz", "seidel-2d"): "2026-12-24",
}
RECTANGULAR = "-pesto-rect"  # experiments of the rectangular baseline, never the best volume-guided
ARTICLE_SINCE = "2026-12-14"  # older runs used older Pesto sources
LEGEND = {
    "*": "interrupted run (partial results)",
    "!": "stddev above the --noise threshold",
    "~": "the results of this run were not all made with the same options",
    "s": "sequential: Pluto found no parallel loop, not in the geometric means",
}


@dataclass
class Result:  # pylint: disable=too-many-instance-attributes
    """One finetune JSON result."""

    suite: str
    size: str
    experiment: str
    bench: str
    schedule: Optional[str]
    date: str
    mtime: float
    path: Path
    tool: str = ""
    status: str = "ok"  # ok, no-correct, all-timeout, baseline-error, interrupted, unreadable
    detail: str = ""
    interrupted: bool = False
    time: Optional[float] = None  # best correct trimmed mean
    params: dict[str, int] = field(default_factory=dict)
    stddev_pct: Optional[float] = None
    n_sweep: int = 0
    n_timeout: int = 0
    timeout: Any = None
    incorrect_time: Optional[float] = None  # best incorrect trimmed mean, if faster
    incorrect_params: dict[str, int] = field(default_factory=dict)
    incorrect_rel_err: Optional[float] = None
    fingerprint: str = ""

    @property
    def key(self) -> tuple:
        """The run this result belongs to."""
        return (self.suite, self.size, self.experiment, self.bench, self.schedule)

    @property
    def recency(self) -> tuple[str, float]:
        """Sort key: date directory, then file modification time."""
        return (self.date, self.mtime)

    @property
    def label(self) -> str:
        """Status as printed when there is no correct result."""
        if self.status == "all-timeout":
            return f"all timed out ({self.timeout} s)" if self.timeout else "all timed out"
        return STATUS_LABELS.get(self.status, self.status)


# ---------------------------------------------------------------- loading


def known_schedules(config: dict) -> list[str]:
    """Every OpenMP schedule the config mentions, to split file names."""
    out: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, dict):
            for v in value.values():
                add(v)
        elif isinstance(value, list):
            out.extend(str(v) for v in value)

    for suite in config.get("suite", {}).values():
        add(suite.get("pluto_schedules", []))
    for exp in config.get("experiment", {}).values():
        add(exp.get("schedules"))
        for bench in exp.get("bench", {}).values():
            add(bench.get("schedules"))
    return list(dict.fromkeys(out))


def split_stem(stem: str, schedule: Optional[str], known: list[str]) -> tuple[str, Optional[str]]:
    """(bench, schedule) of a result file name `<bench>[_<schedule slug>]`."""
    for s in [schedule] if schedule else known:
        suffix = "_" + article.schedule_slug(s)
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)], s
    return stem, schedule


def fingerprint(options: dict) -> str:
    """Short hash of the options that define what was measured."""
    kept = {k: v for k, v in options.items() if k not in IGNORED_OPTIONS}
    return hashlib.sha1(json.dumps(kept, sort_keys=True).encode()).hexdigest()[:8]


def load_result(path: Path, root: Path, known: list[str]) -> Result:
    """Parse one JSON result; never raises on a bad file."""
    date, suite, size, experiment, _ = path.relative_to(root).parts
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    bench, schedule = split_stem(path.stem, None, known)
    r = Result(suite, size, experiment, bench, schedule, date, mtime, path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a finetune result")
    except (OSError, ValueError) as e:
        r.status, r.detail = "unreadable", str(e)
        return r

    opts = data.get("options") or {}
    r.bench, r.schedule = split_stem(path.stem, opts.get("force_omp_schedule") or None, known)
    r.tool = "pluto" if (opts.get("pluto") or {}).get("enabled") else "pesto"
    r.interrupted = bool(data.get("interrupted"))
    r.timeout = opts.get("timeout")
    r.fingerprint = fingerprint(opts)
    sweep = data.get("sweep") or []
    r.n_sweep = len(sweep)
    r.n_timeout = sum(1 for s in sweep if s.get("time") is None and s.get("error") == TIMEOUT_ERROR)

    best_correct = data.get("best_correct")
    if best_correct and best_correct.get("trimmed_mean") is not None:
        r.time = best_correct["trimmed_mean"]
        r.params = best_correct.get("params") or {}
        perf = next((p for p in data.get("perf") or [] if p.get("params") == r.params), None)
        r.stddev_pct = perf.get("stddev_pct") if perf else None

    best = data.get("best")
    if best and best.get("trimmed_mean") is not None and (r.time is None or best.get("params") != r.params):
        r.incorrect_time = best["trimmed_mean"]
        r.incorrect_params = best.get("params") or {}
        comparison = data.get("comparison") or {}
        comp = next(
            (c for c in comparison.get("runs") or [] if c.get("params") == r.incorrect_params),
            None,
        )
        r.incorrect_rel_err = comp.get("max_rel_err") if comp else None

    baseline_error = (data.get("comparison") or {}).get("baseline_error")
    if r.time is not None:
        r.status = "ok"
    elif r.n_sweep and r.n_timeout == r.n_sweep:
        r.status = "all-timeout"
    elif baseline_error:
        r.status, r.detail = "baseline-error", str(baseline_error)
    elif r.interrupted:
        r.status = "interrupted"
    else:
        r.status = "no-correct"
    return r


def scan(root: Path, config: dict) -> list[Result]:
    """Every result under root/<date>/<suite>/<size>/<experiment>/, except those of the
    benchmarks that were removed from their experiment in the config."""
    known = known_schedules(config)
    experiments = config.get("experiment", {})
    results = []
    for path in sorted(root.glob("*/*/*/*/*.json")):
        r = load_result(path, root, known)
        if r.experiment in experiments:
            listed = {b.rstrip("/").split("/")[-1] for b in experiments[r.experiment]["benchmarks"]}
            if r.bench not in listed:
                continue
            r.tool = experiments[r.experiment]["tool"]
        elif not r.tool:
            r.tool = "pluto" if "pluto" in r.experiment else "pesto"
        results.append(r)
    return results


def selected(r: Result, args: argparse.Namespace) -> bool:
    """True if the result passes the command-line filters."""
    benches = {b.rstrip("/").split("/")[-1] for b in args.bench}
    return not (
        (args.suite and r.suite not in args.suite)
        or (args.experiment and r.experiment not in args.experiment)
        or (benches and r.bench not in benches)
        or (args.size and r.size not in args.size)
        or (args.schedule and r.schedule not in args.schedule)
        or (args.date and r.date not in args.date)
        or (args.since and r.date < args.since)
        or (args.until and r.date > args.until)
    )


# ---------------------------------------------------------------- selection


@dataclass
class Entry:
    """What is shown for one run: the picked correct and incorrect results."""

    key: tuple  # (suite, size, experiment, bench, schedule)
    tool: str
    runs: list[Result]  # every result of the run, oldest first
    chosen: Optional[Result] = None
    incorrect: Optional[Result] = None
    mixed: bool = False  # the runs' options differ
    collapsed: bool = False  # best of several schedules
    sequential: bool = False  # correct, but Pluto found no parallel loop

    @property
    def latest(self) -> Result:
        """Most recent result of the run."""
        return self.runs[-1]

    @property
    def shown(self) -> Result:
        """The result whose date, timeouts... are printed."""
        return self.chosen or self.latest


def pick(
    results: list[Result],
    policy: str,
    time_of: Callable[[Result], Optional[float]],
    complete_only: bool,
) -> Optional[Result]:
    """The result chosen by policy among those that have a time."""
    usable = [r for r in results if time_of(r) is not None and not (complete_only and r.interrupted)]
    if not usable:
        return None
    if policy == "latest":
        complete = [r for r in usable if not r.interrupted] or usable
        return max(complete, key=lambda r: r.recency)
    if policy == "median":
        t = statistics.median_low([time_of(r) for r in usable])
        return next(r for r in usable if time_of(r) == t)
    return min(usable, key=time_of)  # best


def build_entries(results: list[Result], policy: str, complete_only: bool) -> list[Entry]:
    """One entry per run, or per result with the 'all' policy."""
    groups: dict[tuple, list[Result]] = {}
    for r in sorted(results, key=lambda r: r.recency):
        groups.setdefault(r.key, []).append(r)
    entries = []
    for key, runs in groups.items():
        if policy != "all":  # older results only if there is nothing else (--date, --until)
            runs = [r for r in runs if r.date >= RUN_SINCE.get(key[:4], "")] or runs
        mixed = len({r.fingerprint for r in runs if r.fingerprint}) > 1
        if policy == "all":
            for r in runs:
                usable = not (complete_only and r.interrupted)
                entries.append(Entry(
                    key, r.tool, [r],
                    chosen=r if usable and r.time is not None else None,
                    incorrect=r if usable and r.incorrect_time is not None else None,
                    mixed=mixed,
                ))
            continue
        entries.append(Entry(
            key, runs[0].tool, runs,
            chosen=pick(runs, policy, lambda r: r.time, complete_only),
            incorrect=pick(runs, policy, lambda r: r.incorrect_time, complete_only),
            mixed=mixed,
        ))
    return entries


def sequential_runs(root: Path) -> set[tuple]:
    """Keys of the Pluto runs whose code has no parallel loop, from the latest summaries
    root/<date>/.../summary.json of loadbalance.py."""
    latest: dict[tuple, bool] = {}
    for path in sorted(root.glob("*/*/*/*/*/summary.json")):
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
            e = s["entry"]
            key = (e["suite"], e["size"], e["experiment"], e["bench"], e["schedule"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        latest[key] = e.get("tool") == "pluto" and any(
            NO_PARALLEL_LOOP in (v.get("error") or "") for v in (s.get("variants") or {}).values())
    return {key for key, sequential in latest.items() if sequential}


def mark_sequential(entries: list[Entry], root: Path) -> None:
    """Set Entry.sequential."""
    keys = sequential_runs(root)
    for e in entries:
        e.sequential = e.chosen is not None and e.key in keys


def collapse_schedules(entries: list[Entry]) -> list[Entry]:
    """Keep the fastest schedule of each (suite, size, experiment, bench)."""
    groups: dict[tuple, list[Entry]] = {}
    for e in entries:
        groups.setdefault(e.key[:4], []).append(e)
    out = []
    for key, group in groups.items():
        if group[0].key[4] is None:  # no schedule (Pesto): nothing to collapse
            out += group
            continue
        timed = [e for e in group if e.chosen]
        best = min(timed, key=lambda e: e.chosen.time) if timed else group[0]
        incorrect = [e.incorrect for e in group if e.incorrect]
        out.append(Entry(
            key + (best.key[4],), best.tool,
            sorted((r for e in group for r in e.runs), key=lambda r: r.recency),
            chosen=best.chosen,
            incorrect=min(incorrect, key=lambda r: r.incorrect_time) if incorrect else None,
            mixed=best.mixed,
            collapsed=True,
            sequential=best.sequential,
        ))
    return out


# ---------------------------------------------------------------- tables


class Order:
    """Config order of suites, sizes, experiments, benchmarks and schedules."""

    def __init__(self, config: dict):
        suites = config.get("suite", {})
        exps = config.get("experiment", {})
        self.idx = {
            "suite": list(suites),
            "size": list(dict.fromkeys(z for s in suites.values() for z in s.get("sizes", {}))),
            "experiment": list(exps),
            "bench": list(dict.fromkeys(
                b.rstrip("/").split("/")[-1] for e in exps.values() for b in e.get("benchmarks", [])
            )),
            "schedule": known_schedules(config),
        }

    def __call__(self, kind: str, value: Optional[str]) -> tuple:
        names = self.idx[kind]
        if value is None:
            return (-1, "")
        return (names.index(value) if value in names else len(names), value)

    def entry(self, key: tuple) -> tuple:
        """Sort key of an entry key."""
        kinds = ("suite", "size", "experiment", "bench", "schedule")
        return tuple(self(k, v) for k, v in zip(kinds, key))


@dataclass
class Table:
    """A titled table of strings."""

    title: str
    header: list[str]
    rows: list[list[str]]


def fmt_time(t: Optional[float]) -> str:
    """Seconds, as in the run.py summary."""
    return "" if t is None else f"{t:.6f}"


def fmt_params(params: dict) -> str:
    """name=value list."""
    return " ".join(f"{k}={v}" for k, v in params.items())


def flags_of(e: Entry, noise: float) -> str:
    """The legend markers of an entry."""
    r = e.chosen
    out = ""
    if r and r.interrupted:
        out += "*"
    if r and r.stddev_pct is not None and r.stddev_pct > noise:
        out += "!"
    if e.mixed:
        out += "~"
    if e.sequential:
        out += "s"
    return out


def time_cell(e: Entry, noise: float, plain: bool) -> str:
    """Correct time with its markers, or why there is none."""
    if not e.chosen:
        return e.latest.label
    cell = fmt_time(e.chosen.time)
    if plain:
        return cell
    if e.collapsed and e.chosen.schedule:
        cell += f" [{e.chosen.schedule}]"
    return cell + flags_of(e, noise)


def incorrect_cell(e: Entry) -> str:
    """Best incorrect time and its max relative error."""
    r = e.incorrect
    if not r:
        return ""
    err = f" (rel err {r.incorrect_rel_err:.2g})" if r.incorrect_rel_err is not None else ""
    return f"{fmt_time(r.incorrect_time)}{err}"


def long_table(entries: list[Entry], args: argparse.Namespace) -> Table:
    """One row per entry."""
    header = ["suite", "size", "experiment", "bench", "schedule", "time", "stddev%",
              "flags", "date", "results", "timeouts"]
    if args.params:
        header.append("params")
    if args.incorrect:
        header += ["incorrect time", "incorrect rel err", "incorrect date"]
        if args.params:
            header.append("incorrect params")
    rows = []
    for e in entries:
        r = e.shown
        stddev = r.stddev_pct if e.chosen else None
        row = [
            *e.key[:4],
            (r.schedule or "") if e.collapsed else (e.key[4] or ""),
            time_cell(e, args.noise, plain=True),
            "" if stddev is None else f"{stddev:.1f}",
            flags_of(e, args.noise),
            r.date,
            str(len(e.runs)),
            f"{r.n_timeout}/{r.n_sweep}" if r.n_sweep else "",
        ]
        if args.params:
            row.append(fmt_params(e.chosen.params) if e.chosen else "")
        if args.incorrect:
            i = e.incorrect
            row += [
                fmt_time(i.incorrect_time) if i else "",
                f"{i.incorrect_rel_err:.3g}" if i and i.incorrect_rel_err is not None else "",
                i.date if i else "",
            ]
            if args.params:
                row.append(fmt_params(i.incorrect_params) if i else "")
        rows.append(row)
    return Table("", header, rows)


def pivot_tables(entries: list[Entry], args: argparse.Namespace, plain: bool, order: Order) -> list[Table]:
    """Per suite: one row per (size, bench), one column per experiment [schedule]."""
    tables = []
    for suite in sorted({e.key[0] for e in entries}, key=lambda s: order("suite", s)):
        mine = [e for e in entries if e.key[0] == suite]
        columns = sorted(
            {(e.key[2], None if e.collapsed else e.key[4]) for e in mine},
            key=lambda c: (order("experiment", c[0]), order("schedule", c[1])),
        )
        tools = {e.key[2]: e.tool for e in mine}
        pesto_cols = [c for c in columns if tools[c[0]] == "pesto"]
        has_pluto = any(tools[c[0]] == "pluto" for c in columns)

        def label(col: tuple) -> str:
            return col[0] + (f"[{col[1]}]" if col[1] else "")

        header = ["size", "bench"]
        for col in columns:
            header.append(label(col))
            if args.params:
                header.append(f"{label(col)} params")
            if args.incorrect:
                header.append(f"{label(col)} incorrect")
        if has_pluto:
            header += [f"speedup {label(c)}" for c in pesto_cols]

        cells: dict[tuple, dict[tuple, Entry]] = {}
        for e in mine:
            col = (e.key[2], None if e.collapsed else e.key[4])
            cells.setdefault((e.key[1], e.key[3]), {})[col] = e
        rows = []
        for (size, bench), row_cells in sorted(
            cells.items(), key=lambda kv: (order("size", kv[0][0]), order("bench", kv[0][1]))
        ):
            row = [size, bench]
            for col in columns:
                e = row_cells.get(col)
                row.append(time_cell(e, args.noise, plain) if e else "-")
                if args.params:
                    row.append(fmt_params(e.chosen.params) if e and e.chosen else "")
                if args.incorrect:
                    row.append(incorrect_cell(e) if e else "")
            if has_pluto:
                pluto = [e.chosen.time for c, e in row_cells.items()
                         if tools[c[0]] == "pluto" and e.chosen and e.chosen.time]
                for col in pesto_cols:
                    e = row_cells.get(col)
                    ok = pluto and e and e.chosen and e.chosen.time
                    row.append(f"{min(pluto) / e.chosen.time:.2f}" if ok else "")
            rows.append(row)
        tables.append(Table(suite, header, rows))
    return tables


def render(tables: list[Table], fmt: str) -> str:
    """Tables as aligned text, Markdown or CSV."""
    out: list[str] = []
    for i, t in enumerate(tables):
        if i:
            out.append("")
        if fmt == "csv":
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(t.header)
            w.writerows(t.rows)
            out.append(buf.getvalue().rstrip("\n"))
        elif fmt == "markdown":
            if t.title:
                out += [f"### {t.title}", ""]
            out.append("| " + " | ".join(t.header) + " |")
            out.append("|" + "|".join("---" for _ in t.header) + "|")
            out += ["| " + " | ".join(c or " " for c in row) + " |" for row in t.rows]
        else:
            if t.title:
                out.append(f"{t.title}:")
            widths = [max(len(r[j]) for r in [t.header] + t.rows) for j in range(len(t.header))]
            for row in [t.header, ["-" * w for w in widths]] + t.rows:
                out.append("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    return "\n".join(out)


# ---------------------------------------------------------------- ods


def categories(config: dict, suite: str) -> dict[str, str]:
    """bench -> its directory in the config (linear-algebra/blas), or the suite name."""
    out: dict[str, str] = {}
    for exp in config.get("experiment", {}).values():
        if exp.get("suite") != suite:
            continue
        for path in exp.get("benchmarks", []):
            parts = path.rstrip("/").split("/")
            out.setdefault(parts[-1], "/".join(parts[:-1]) or suite)
    return out


def tile_size(params: dict) -> str:
    """Parameter values in their order: 64,128,16."""
    return ",".join(str(v) for v in params.values())


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ods_time_cells(e: Optional[Entry], noise: float) -> list:
    """Time and Best Tile Size cells of one run. A run that only timed out shows its timeout
    as text (">10 s"): the formulas skip it, so it gives no best time and no speedup."""
    if e is None:
        return [ods.Cell(), ods.Cell()]
    notes = [LEGEND[m] for m in flags_of(e, noise)]
    if e.chosen:
        r = e.chosen
        if r.stddev_pct is not None:
            notes.append(f"stddev {r.stddev_pct:.1f}%")
        notes.append(f"date {r.date}")
        return [ods.Cell(r.time, note="\n".join(notes)), ods.Cell(tile_size(r.params))]
    r = e.latest
    notes.insert(0, r.label)
    timed_out = r.status == "all-timeout" and r.timeout
    return [ods.Cell(f">{r.timeout} s" if timed_out else None, note="\n".join(notes)), ods.Cell()]


def ods_geomean_row(rows: list, used: list[tuple[list[int], bool]], first: int) -> list:
    """Geometric mean of each speedup column (from column first): its rows, and whether it is
    over Pluto."""
    row = [ods.Cell(), ods.Cell("Geometric mean")] + [ods.Cell() for _ in range(first - 2)]
    for col, (lines, over_pluto) in enumerate(used, first):
        values = [rows[n][col].value for n in lines]
        values = [v for v in values if isinstance(v, (int, float))]
        refs = ";".join(ods.ref(col, n) for n in lines)
        row.append(ods.Cell(
            statistics.geometric_mean(values) if values else "", style="speedup",
            formula=f'IF(COUNT({refs})=0;"";GEOMEAN({refs}))' if refs else None,
            note=f"over {len(values)} benchmarks: those where both have a time"
            + (" and Pluto found a parallel loop" if over_pluto else ""),
        ))
    return row


def ods_sheets(entries: list[Entry], config: dict, order: Order, noise: float) -> list:
    """One sheet per suite and size: a row per benchmark, Time and Best Tile Size per
    experiment (and schedule for Pluto), then as formulas Best volume-guided (every Pesto
    experiment but the rectangular baseline), its speedups over Pluto and over the baseline, those
    of the baseline over Pluto with the same schedule, and their geometric means."""
    sheets = []
    for suite in sorted({e.key[0] for e in entries}, key=lambda s: order("suite", s)):
        mine = [e for e in entries if e.key[0] == suite]
        tools = {e.key[2]: e.tool for e in mine}
        columns = sorted(
            {(e.key[2], e.key[4]) for e in mine},
            key=lambda c: (tools[c[0]] != "pluto", order("experiment", c[0]), order("schedule", c[1])),
        )
        n_pluto_exps = len({c[0] for c in columns if tools[c[0]] == "pluto"})

        def label(col: tuple) -> str:
            exp, schedule = col
            if tools[exp] == "pluto" and schedule:
                return f"Pluto {schedule}" if n_pluto_exps == 1 else f"{exp} {schedule}"
            if exp.endswith(RECTANGULAR) and schedule:
                return f"Rectangular {schedule}"
            return exp + (f" {schedule}" if schedule else "")

        pluto_cols = [i for i, c in enumerate(columns) if tools[c[0]] == "pluto"]
        rect_cols = [i for i, c in enumerate(columns) if c[0].endswith(RECTANGULAR)]
        guided_cols = [i for i, c in enumerate(columns) if i not in pluto_cols + rect_cols]
        summary = bool(guided_cols and pluto_cols + rect_cols)
        best_col = 2 + 2 * len(columns)
        first_speedup = best_col + summary
        # speedup columns: (title, slower column, faster column or None for the best volume-guided)
        speedups = [(f"Speedup over {label(columns[i]).lower()}", i, None)
                    for i in pluto_cols + rect_cols if summary]
        speedups += [(f"{label(columns[r])}: speedup over {label(columns[i]).lower()}", i, r)
                     for r in rect_cols for i in pluto_cols if columns[r][1] == columns[i][1]]
        category = categories(config, suite)

        for size in sorted({e.key[1] for e in mine}, key=lambda z: order("size", z)):
            cells = {(e.key[3], (e.key[2], e.key[4])): e for e in mine if e.key[1] == size}
            benches = sorted({b for b, _ in cells}, key=lambda b: order("bench", b))
            top = [ods.Cell(style="header"), ods.Cell(style="header")]
            sub = [ods.Cell("Category", style="header"), ods.Cell("Benchmark", style="header")]
            for col in columns:
                top.append(ods.Cell(label(col), span=2, style="header"))
                sub += [ods.Cell("Time", style="header"), ods.Cell("Best Tile Size", style="header")]
            titles = ["Best volume-guided"] * summary + [title for title, _, _ in speedups]
            top += [ods.Cell(title, style="header") for title in titles]
            sub += [ods.Cell(style="header") for _ in titles]
            rows = [top, sub]
            used: list[tuple[list[int], bool]] = [([], i in pluto_cols) for _, i, _ in speedups]
            for bench in benches:
                n = len(rows)
                row = [ods.Cell(category.get(bench, suite)), ods.Cell(bench)]
                for col in columns:
                    row += ods_time_cells(cells.get((bench, col)), noise)
                time_col = lambda i: 2 + 2 * i  # noqa: E731
                if summary:
                    guided = [row[time_col(i)].value for i in guided_cols]
                    guided = [v for v in guided if isinstance(v, (int, float))]
                    refs = ";".join(ods.ref(time_col(i), n) for i in guided_cols)
                    row.append(ods.Cell(min(guided) if guided else "",
                                        formula=f'IF(COUNT({refs})=0;"";MIN({refs}))'))
                for (_, slow, fast), (lines, _) in zip(speedups, used):
                    fast_col = best_col if fast is None else time_col(fast)
                    p, b = ods.ref(time_col(slow), n), ods.ref(fast_col, n)
                    pv, bv = row[time_col(slow)].value, row[fast_col].value
                    ok = isinstance(pv, (int, float)) and isinstance(bv, (int, float)) and bv != 0
                    entry = cells.get((bench, columns[slow]))
                    if not (entry and entry.sequential):
                        lines.append(n)
                    row.append(ods.Cell(
                        pv / bv if ok else "", style="speedup",
                        formula=f'IF(AND(ISNUMBER({p});ISNUMBER({b});{b}<>0);{p}/{b};"")',
                    ))
                rows.append(row)
            if speedups:
                rows.append(ods_geomean_row(rows, used, first_speedup))
            sheets.append(ods.Sheet(ods.sheet_name(f"{suite} {size}"), rows))
    return sheets


def ods_long_sheet(table: Table) -> list:
    """The long view as a single sheet, numbers as numbers."""
    def cell(text: str) -> Any:
        value = _float(text) if text and text[0] in "0123456789.-" else None
        return ods.Cell(text if value is None else value)

    rows = [[ods.Cell(h, style="header") for h in table.header]]
    rows += [[cell(c) for c in row] for row in table.rows]
    return [ods.Sheet("runs", rows)]


def check_output(path: Optional[Path], force: bool) -> Optional[str]:
    """Why the ods cannot be written to path, or None."""
    if path is None:
        return "--format ods needs -o/--output FILE"
    if path.name.lower() == PROTECTED_OUTPUT or path.resolve() == (article.ROOT / PROTECTED_OUTPUT).resolve():
        return f"refusing to write {path}: {PROTECTED_OUTPUT} is maintained by hand"
    if path.exists() and not force:
        return f"{path} exists: use --force to overwrite it"
    return None


# ---------------------------------------------------------------- main


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Command line."""
    ap = argparse.ArgumentParser(
        description="Show the best results of the article experiments, over every date since --since.",
    )
    ap.add_argument("-c", "--config", type=Path, default=article.DEFAULT_CONFIG)
    ap.add_argument("--results-dir", type=Path,
                    help="results root (default: results_dir of the config)")
    ap.add_argument("--loadbalance-dir", type=Path, default=DEFAULT_LOADBALANCE,
                    help="summaries of loadbalance.py, which tell the sequential Pluto codes")
    ap.add_argument("-s", "--suite", action="append", default=[])
    ap.add_argument("-e", "--experiment", action="append", default=[])
    ap.add_argument("-b", "--bench", action="append", default=[], help="name or path")
    ap.add_argument("-z", "--size", action="append", default=[])
    ap.add_argument("--schedule", action="append", default=[], help='e.g. "guided, 4"')
    ap.add_argument("--date", action="append", default=[], help="only this date directory")
    ap.add_argument("--since", help="only date directories >= SINCE (default: "
                    f"{ARTICLE_SINCE}, or no limit with --date or --until; '' for no limit)")
    ap.add_argument("--until", help="only date directories <= UNTIL")
    ap.add_argument("-p", "--pick", choices=POLICIES, default="best",
                    help="result kept per run when there are several: fastest (best, default), "
                    "most recent complete one (latest), median time (median), or all of them")
    ap.add_argument("--complete-only", action="store_true",
                    help="ignore interrupted runs")
    ap.add_argument("--collapse-schedules", action="store_true",
                    help="keep only the fastest OpenMP schedule of each benchmark")
    ap.add_argument("--incorrect", action="store_true",
                    help="also show the best incorrect result (faster than the best correct one)")
    ap.add_argument("--params", action="store_true", help="show the parameters")
    ap.add_argument("--view", choices=("pivot", "long"), default="pivot",
                    help="pivot (default): one row per size and benchmark, one column per "
                    "experiment; long: one row per run (forced by --pick all)")
    ap.add_argument("-f", "--format", choices=("table", "markdown", "csv", "ods"), default="table",
                    help="ods: a spreadsheet, one sheet per suite and size, written to --output")
    ap.add_argument("-o", "--output", type=Path,
                    help="file written by --format ods, e.g. results/article/data_article.generated.ods "
                    f"(never {PROTECTED_OUTPUT})")
    ap.add_argument("--force", action="store_true", help="overwrite the --output file")
    ap.add_argument("--noise", type=float, default=5.0, metavar="PCT",
                    help="mark results whose stddev is above PCT%% (default 5)")
    args = ap.parse_args(argv)
    if args.since is None and not args.date and not args.until:
        args.since = ARTICLE_SINCE
    return args


def write_ods_output(entries: list[Entry], config: dict, order: Order, args: argparse.Namespace) -> int:
    """--format ods: schedules stay separate columns (--collapse-schedules is ignored)."""
    entries.sort(key=lambda e: (order.entry(e.key), e.shown.recency))
    if args.view == "long" or args.pick == "all":
        sheets = ods_long_sheet(long_table(entries, args))
    else:
        sheets = ods_sheets(entries, config, order, args.noise)
    try:
        ods.write_ods(args.output, sheets)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.output} ({', '.join(s.name for s in sheets)})")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        config = article.load_config(args.config)
    except (article.ConfigError, OSError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.format == "ods":
        problem = check_output(args.output, args.force)
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
    root = args.results_dir or article.ROOT / config.get("defaults", {}).get(
        "results_dir", "results/article"
    )
    if not root.is_dir():
        print(f"No results directory {root}", file=sys.stderr)
        return 1
    results = [r for r in scan(root, config) if selected(r, args)]
    if not results:
        since = f" since {args.since}" if args.since else ""
        print(f"No result found in {root}{since}", file=sys.stderr)
        return 1

    order = Order(config)
    entries = build_entries(results, args.pick, args.complete_only)
    mark_sequential(entries, args.loadbalance_dir)
    if args.format == "ods":
        return write_ods_output(entries, config, order, args)
    if args.collapse_schedules:
        entries = collapse_schedules(entries)
    entries.sort(key=lambda e: (order.entry(e.key), e.shown.recency))

    plain = args.format == "csv"
    if args.view == "long" or args.pick == "all":
        tables = [long_table(entries, args)]
    else:
        tables = pivot_tables(entries, args, plain, order)
    print(render(tables, args.format))

    if args.format != "csv":
        used = {m for e in entries for m in flags_of(e, args.noise)}
        if used:
            print()
            for marker, text in LEGEND.items():
                if marker in used:
                    print(f"{marker} {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
