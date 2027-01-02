#!/usr/bin/env python3
"""Draw the figures of the article: Pesto against Pluto.

    scripts/article/plots.py all                      # every figure -> export/article/
    scripts/article/plots.py time speedup -s npdp     # some figures of one suite
    scripts/article/plots.py tuning-heatmap -b gemm --format png

Times come from results.py (best correct result of every run) and balances from the
summaries of loadbalance.py, so that the figures show the numbers of the spreadsheets.
Each figure has its folder, with the plotted values in data/*.csv. What has no value is drawn as a
marker that says why. See doc/Experiments.md, section "Figures".
"""

import argparse
import csv
import functools
import importlib.util
import json
import math
import re
import statistics
import sys
import tomllib

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

_spec = importlib.util.spec_from_file_location(
    "article_loadbalance", Path(__file__).resolve().parent / "loadbalance.py"
)
lb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lb)
res = lb.results  # scripts/article/results.py
article = res.article  # scripts/article/run.py

SINCE = res.ARTICLE_SINCE
DEFAULT_OUT = article.ROOT / "export" / "article"
OVERHEAD_DIR = article.ROOT / "results" / "overhead"  # overhead.py
MAXCUT_DIR = article.ROOT / "results" / "maxcut"  # maxcut_eval.py
SCALING_CONFIG = article.ROOT / "experiments" / "scaling.toml"
PESTO = "pesto"
HYBRID, ATILING = "-pesto-hybrid", "-pesto-atiling"  # ablation
# Experiments drawn as "Pesto": the fastest one, as "Best volume-guided" in the spreadsheet
# of results.py. The rectangular baseline (res.RECTANGULAR) is not one of them
PESTO_EXPERIMENTS = ("-pesto", HYBRID, "-pesto-tpz", ATILING, "-pesto-last-dim-rect")
SCALING_EXPERIMENTS = ("-pesto", HYBRID, "-pesto-tpz")  # scaling draws ATILING apart
ORIGINAL = "-sequential"  # scaling: the original code on one thread
FULL_ALGEBRAIC = "full algebraic"  # scaling: version of the ATILING experiments
# Tiling of the benchmarks listed by these experiments. Each one has its own figures
TILINGS = {HYBRID: "rect", "-pesto-tpz": "tpz"}

OK, TIMEOUT, FAILED, MISSING = "ok", "timeout", "no correct result", "not measured"
SEQUENTIAL = "not parallelized"  # correct, but the tool found no parallel loop

FULL_WIDTH, COLUMN_WIDTH = 7.0, 3.33  # inches, two-column LaTeX
NEAR_BEST = 10  # tuning-bars: % above the best time
MAX_ABOVE = 50  # %; sweeps prune runs from 1.5x the wall time of the 20th best one
BOX_COLUMNS = {"polybench-rect": 6}  # balance-box: kernels per line (default 5)
BOX_SOURCES = ("likwid", "time")
HEATMAP_BENCHES = ("syr2k", "jacobi-2d", "nw")

# One colour per version in every figure, of increasing lightness (greyscale print)
COLORS = {PESTO: "#2450b5", "static": "#e0662a", "dynamic": "#1fae8c", "guided": "#e2a41c"}
OTHER_COLOR = "#8a8a8a"
RECT = "rect "  # versions of the rectangular baseline: "rect static", hatched in the colour of "static"
RECT_HATCH = "//////"
# maxcut: (colour, legend) of the implementations of max_cut_volume()
MAXCUT_FORMS = {"script": (COLORS[PESTO], "gen_maxcut.py"), "trahrhe": ("#7fa0ea", "Trahrhe header")}
# scaling: (colour, line, marker) of each version
LINES = {
    PESTO: (COLORS[PESTO], "-", "o"), FULL_ALGEBRAIC: ("#7fa0ea", "-", "D"),
    "static": (COLORS["static"], "--", "s"), "dynamic": (COLORS["dynamic"], "-.", "v"),
    "guided": (COLORS["guided"], ":", "P"),
}
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
SUITE_NAMES = {"polybench": "PolyBench", "npdp": "NPDP"}
TILING_NAMES = {"rect": "rectangular", "tpz": "trapezoidal"}
MARKERS = {TIMEOUT: "^", FAILED: "x", MISSING: "o", SEQUENTIAL: "s"}
HOLLOW = (MISSING, SEQUENTIAL)


# ---------------------------------------------------------------- data


@dataclass
class Cell:
    """The best result of one version of a benchmark."""

    status: str = MISSING
    time: Optional[float] = None
    stddev_pct: Optional[float] = None
    params: dict[str, int] = field(default_factory=dict)
    path: Optional[Path] = None
    timeout: Optional[float] = None
    sequential: bool = False  # not parallelized: left out of the averages
    experiment: str = ""


@dataclass
class Panel:
    """The benchmarks of one suite, tiling and size; versions are "pesto", Pluto's
    schedules, and those of the rectangular baseline after RECT once it has a result."""

    suite: str
    size: str
    versions: list[str]
    benches: list[str]
    cells: dict[tuple[str, str], Cell]  # (bench, version); every pair is present
    tiling: str = ""  # of TILINGS, empty for a suite that has only one

    @property
    def group(self) -> str:
        """The benchmarks drawn together, as in the file names: polybench-rect, npdp..."""
        return f"{self.suite}-{self.tiling}" if self.tiling else self.suite


def is_pesto(name: str, exp: dict, suffixes: tuple[str, ...] = PESTO_EXPERIMENTS) -> bool:
    """True for the experiments drawn as Pesto."""
    return exp["tool"] == "pesto" and name.endswith(suffixes)


def tilings_of(suite: str, experiments: dict) -> dict[str, str]:
    """bench -> tiling, from the experiments of the suite that list it."""
    return {
        b.rstrip("/").split("/")[-1]: tiling
        for suffix, tiling in TILINGS.items()
        for name, e in experiments.items()
        if e["suite"] == suite and is_pesto(name, e, (suffix,))
        for b in e.get("benchmarks", [])
    }


def cell_of(entry: Any) -> Cell:
    """Cell of a results.py entry."""
    r = entry.chosen
    if r is not None:
        return Cell(OK, r.time, r.stddev_pct, r.params, r.path, r.timeout, entry.sequential,
                    entry.key[2])
    status = {"all-timeout": TIMEOUT, "interrupted": MISSING, "unreadable": MISSING}.get(
        entry.latest.status, FAILED
    )
    return Cell(status, path=entry.latest.path, timeout=entry.latest.timeout,
                experiment=entry.key[2])


def load_panels(config: dict, args: argparse.Namespace,
                pesto: tuple[str, ...] = PESTO_EXPERIMENTS) -> list[Panel]:
    """One panel per suite, tiling and size, in this order; pesto: the experiments drawn as Pesto."""
    root = args.results_dir or article.ROOT / config.get("defaults", {}).get(
        "results_dir", "results/article"
    )
    ns = argparse.Namespace(
        suite=args.suite, experiment=[], bench=args.bench, size=args.size, schedule=[],
        date=[], since=args.since, until=None,
    )
    experiments = config.get("experiment", {})
    found: dict[tuple, Cell] = {}
    entries = res.build_entries(
        [r for r in res.scan(root, config) if res.selected(r, ns)], "best", False
    )
    res.mark_sequential(entries, args.loadbalance_dir)
    for e in entries:
        suite, size, experiment, bench, schedule = e.key
        if experiment not in experiments:
            continue
        if is_pesto(experiment, experiments[experiment], pesto):
            version = PESTO
        elif experiments[experiment]["tool"] == "pluto" and schedule:
            version = schedule
        elif experiment.endswith(res.RECTANGULAR) and schedule:
            version = RECT + schedule
        else:
            continue
        cell, key = cell_of(e), (suite, size, bench, version)
        old = found.get(key)
        if old is None or (cell.time or math.inf) < (old.time or math.inf):
            found[key] = cell

    order = res.Order(config)
    wanted = {b.rstrip("/").split("/")[-1] for b in args.bench}
    panels = []
    for suite, sconf in config.get("suite", {}).items():
        if args.suite and suite not in args.suite:
            continue
        benches = {
            b.rstrip("/").split("/")[-1]
            for name, e in experiments.items()
            if e["suite"] == suite and (e["tool"] == "pluto" or is_pesto(name, e, pesto))
            for b in e.get("benchmarks", [])
        }
        ordered = sorted((b for b in benches if not wanted or b in wanted),
                         key=lambda b: order("bench", b))
        tiling_of = tilings_of(suite, experiments)
        versions = [PESTO] + list(sconf.get("pluto_schedules", []))
        for tiling in (*TILINGS.values(), ""):
            group = [b for b in ordered if tiling_of.get(b, "") == tiling]
            measured = {v for s, _, b, v in found if s == suite and b in group and v.startswith(RECT)}
            # every schedule, in every size: the sizes of a group are drawn together
            baseline = [RECT + s for s in versions[1:]] if measured else []
            for size in sorted(sconf.get("sizes", {}), key=size_rank):
                if group and not (args.size and size not in args.size):
                    cells = {(b, v): found.get((suite, size, b, v), Cell())
                             for b in group for v in versions + baseline}
                    panels.append(Panel(suite, size, versions + baseline, group, cells, tiling))
    return panels


def size_rank(size: str) -> tuple[int, str]:
    """l before xl before xl2, whatever their order in the config."""
    names = ("s", "m", "l", "xl", "xl2")
    return (names.index(size) if size in names else len(names), size)


def geomean(values: Iterable[float]) -> Optional[float]:
    """Geometric mean, None without a value."""
    logs = [math.log(v) for v in values]
    return math.exp(sum(logs) / len(logs)) if logs else None


def speedups(panel: Panel, schedule: str) -> dict[str, float]:
    """T_schedule / T_pesto (above 1: Pesto is faster) of the benchmarks where both have a time;
    schedule: a version of Pluto or of the rectangular baseline."""
    out = {}
    for b in panel.benches:
        pesto, pluto = panel.cells[b, PESTO], panel.cells[b, schedule]
        if pesto.time and pluto.time:
            out[b] = pluto.time / pesto.time
    return out


def ablation(config: dict, args: argparse.Namespace) -> list[tuple[Panel, dict[str, tuple[Cell, Cell]]]]:
    """(panel, bench -> (hybrid, full algebraic)) of the sizes where both have a result."""
    out = []
    for hybrid, full in zip(load_panels(config, args, (HYBRID,)), load_panels(config, args, (ATILING,))):
        cells = {b: (hybrid.cells[b, PESTO], full.cells[b, PESTO]) for b in hybrid.benches
                 if MISSING not in (hybrid.cells[b, PESTO].status, full.cells[b, PESTO].status)}
        if cells:
            out.append((hybrid, cells))
    return out


@dataclass
class Scaling:
    """One benchmark of the scaling experiment, on every thread count."""

    suite: str
    bench: str
    sequential: float  # time of the original code on one thread
    cells: dict[str, dict[int, Cell]]  # version -> threads -> cell

    def speedup(self, version: str, threads: int) -> Optional[float]:
        """T_sequential / T_version, None without a time."""
        time = self.cells[version][threads].time
        return self.sequential / time if time else None


def threads_of(size: str) -> Optional[int]:
    """Thread count of a size of scaling.toml (t16 -> 16), None for a dataset size."""
    m = re.fullmatch(r"t(\d+)", size)
    return int(m[1]) if m else None


def scaling_source(config: dict, args: argparse.Namespace) -> tuple[dict, argparse.Namespace]:
    """The config whose sizes are thread counts: --config if it is one, else SCALING_CONFIG.
    --results-dir and --size are about --config, so they do not apply to SCALING_CONFIG."""
    sizes = [z for suite in config.get("suite", {}).values() for z in suite.get("sizes", {})]
    if sizes and all(threads_of(z) for z in sizes):
        return config, args
    return (article.load_config(SCALING_CONFIG),
            argparse.Namespace(**{**vars(args), "results_dir": None, "size": []}))


def scalings(config: dict, args: argparse.Namespace) -> list[Scaling]:
    """The benchmarks that have a sequential time and a result on some thread count."""
    everything = argparse.Namespace(**{**vars(args), "size": []})  # the reference is only in t1
    reference = {
        (p.suite, b): p.cells[b, PESTO].time for p in load_panels(config, everything, (ORIGINAL,))
        for b in p.benches if p.cells[b, PESTO].time
    }
    found: dict[tuple[str, str], dict[str, dict[int, Cell]]] = {}
    for suffixes, renamed in ((SCALING_EXPERIMENTS, PESTO), ((ATILING,), FULL_ALGEBRAIC)):
        for p in load_panels(config, args, suffixes):
            for (b, v), cell in p.cells.items():
                if v == PESTO or renamed == PESTO:  # Pluto is the same in both
                    versions = found.setdefault((p.suite, b), {})
                    versions.setdefault(renamed if v == PESTO else v, {})[threads_of(p.size)] = cell
    out = []
    for (suite, bench), versions in found.items():
        cells = {v: dict(sorted(versions[v].items())) for v in LINES
                 if any(c.status != MISSING for c in versions.get(v, {}).values())
                 and (v in (PESTO, FULL_ALGEBRAIC) or not args.schedule or v in args.schedule)}
        if not cells:
            continue
        if (suite, bench) not in reference:
            warn(f"scaling: {bench} left out, no time of the sequential code")
            continue
        out.append(Scaling(suite, bench, reference[suite, bench], cells))
        missing = [f"{v} t{n}" for v, line in cells.items() for n, c in line.items() if c.status == MISSING]
        if missing:
            warn(f"scaling: {bench} not measured: " + ", ".join(missing))
    return out


@dataclass
class Balance:
    """Load balance of one version of a benchmark: average / maximum work of the threads."""

    status: str = MISSING
    volume: Optional[float] = None
    time: Optional[float] = None
    util_volume: Optional[float] = None  # over every core instead of the team
    util_time: Optional[float] = None
    uncounted: bool = False  # some regions were not measured
    stale: bool = False  # measured on another configuration than the current best one


def summaries_of(panel: Panel, summaries: list[dict], config: dict) -> dict[tuple[str, str], dict]:
    """(bench, version) -> summary, of the experiment drawn if it was measured, else of another
    one of the same version (see other_configuration)."""
    by_key: dict[tuple[str, str], dict] = {}
    for s in summaries:
        e = s["entry"]
        exp = config.get("experiment", {}).get(e["experiment"])
        if exp and e["suite"] == panel.suite and e["size"] == panel.size:
            if exp["tool"] == "pluto" or is_pesto(e["experiment"], exp):
                key = e["bench"], e["schedule"] or PESTO
                if key not in by_key or e["experiment"] == panel.cells.get(key, Cell()).experiment:
                    by_key[key] = s
    return by_key


def other_configuration(cell: Cell, summary: dict) -> bool:
    """True if the summary was measured on another configuration than the best one."""
    e = summary["entry"]
    return (e["experiment"], e.get("params")) != (cell.experiment, cell.params)


def overheads(panel: Panel, summaries: list[dict], config: dict) -> dict[str, tuple[dict, bool]]:
    """bench -> (medians of overhead.py, measured on another configuration)."""
    usable = [s for s in summaries if "error" not in s and "best" in (s.get("forms") or {})]
    return {b: (s["forms"]["best"]["median"], other_configuration(panel.cells[b, PESTO], s))
            for (b, v), s in summaries_of(panel, usable, config).items()
            if v == PESTO and b in panel.benches}


@dataclass
class Maxcut:
    """Both forms of max_cut_volume() on one benchmark, from maxcut_eval.py."""

    times: dict[str, float]  # form -> median kernel time
    low: float  # ratio of the quartiles of the times that are the closest, and the farthest
    high: float
    share: dict[str, float]  # form -> time in max_cut_volume() / kernel time
    stale: bool  # measured on another configuration than the current best one

    @property
    def ratio(self) -> float:
        """T_trahrhe / T_script."""
        return self.times["trahrhe"] / self.times["script"]


def maxcuts(panel: Panel, summaries: list[dict], config: dict) -> dict[str, Maxcut]:
    """bench -> comparison of the two forms."""
    out = {}
    usable = [s for s in summaries if "error" not in s and s.get("times") and s.get("calls")]
    for (b, v), s in summaries_of(panel, usable, config).items():
        if v != PESTO or b not in panel.benches:
            continue
        quartiles = {f: box_stats(s["times"][f]["times"]) for f in MAXCUT_FORMS}
        script, trahrhe = quartiles["script"], quartiles["trahrhe"]
        out[b] = Maxcut({f: s["times"][f]["median"] for f in MAXCUT_FORMS},
                        trahrhe["q1"] / script["q3"], trahrhe["q3"] / script["q1"],
                        {f: s["calls"][f]["share"] for f in MAXCUT_FORMS},
                        other_configuration(panel.cells[b, PESTO], s))
    return out


def best_pluto(panel: Panel, bench: str, schedules: list[str]) -> Optional[str]:
    """The schedule with which Pluto is the fastest, None if none has a time."""
    timed = [s for s in schedules if panel.cells[bench, s].time]
    return min(timed, key=lambda s: panel.cells[bench, s].time) if timed else None


def balances(panel: Panel, versions: list[str], summaries: list[dict], config: dict) -> dict:
    """(bench, version) -> Balance."""
    by_key = summaries_of(panel, summaries, config)
    out = {}
    for b in panel.benches:
        for v in versions:
            cell, s = panel.cells[b, v], by_key.get((b, v))
            if cell.status != OK:
                out[b, v] = Balance(cell.status)  # no best configuration to evaluate
                continue
            if cell.sequential:
                out[b, v] = Balance(SEQUENTIAL)
                continue
            if s is None:
                out[b, v] = Balance()
                continue
            get = {c: lb.METRICS[c][1](s) for c in
                   ("balance_volume", "balance_time", "util64_volume", "util64_time", "uncounted")}
            measured = get["balance_volume"] is not None or get["balance_time"] is not None
            out[b, v] = Balance(
                OK if measured else MISSING, get["balance_volume"], get["balance_time"],
                get["util64_volume"], get["util64_time"], bool(get["uncounted"]),
                other_configuration(cell, s),
            )
    return out


def likwid_thread_times(path: Path) -> Optional[list[float]]:
    """Busy time of each core over the loop nests of a likwid-regions_CLOCK.csv. The markers
    stop before the barriers, but they inflate the time of short regions."""
    try:
        regions = lb.likwid_csv.parse(path.read_text(encoding="utf-8")).values()
    except OSError:
        return None
    total: dict[int, float] = {}
    for region in regions:
        for name in lb.likwid_csv.RUNTIME_LABELS:
            if name in region.raw:
                for cpu, t in zip(region.cpus, region.raw[name]):
                    total[cpu] = total.get(cpu, 0.0) + (t or 0.0)
                break
    return list(total.values()) if any(total.values()) else None


def thread_times(panel: Panel, versions: list[str], summaries: list[dict], config: dict,
                 source: str, root: Path) -> dict[tuple[str, str], list[float]]:
    """(bench, version) -> busy time of every core in seconds, 0 for an idle one."""
    out = {}
    for (bench, version), s in summaries_of(panel, summaries, config).items():
        cell = panel.cells.get((bench, version))
        if version not in versions or cell is None or cell.status != OK or cell.sequential:
            continue
        if source == "time":
            times = ((s.get("variants") or {}).get("time") or {}).get("thread_time")
        else:
            times = likwid_thread_times(lb.entry_dir(root, s["date"], s["entry"]) / "likwid-regions_CLOCK.csv")
        if times and any(times):
            out[bench, version] = times
    return out


def box_stats(times: list[float]) -> dict[str, float]:
    """Quartiles; the whiskers are the fastest and the slowest thread."""
    q1, med, q3 = statistics.quantiles(times, n=4, method="inclusive") if len(times) > 1 else times * 3
    return {"whislo": min(times), "q1": q1, "med": med, "q3": q3, "whishi": max(times)}


@dataclass
class Sweep:
    """Every configuration tried for one run; time is None if pruned, timed out or failed."""

    points: list[tuple[dict[str, int], Optional[float]]]

    @property
    def best(self) -> float:
        """Fastest time of the sweep."""
        return min(t for _, t in self.points if t is not None)

    def share(self, pct: float) -> float:
        """Percentage of all the configurations at most pct% slower than the best one."""
        limit = self.best * (1 + pct / 100)
        return 100 * sum(t is not None and t <= limit for _, t in self.points) / len(self.points)


@functools.lru_cache(maxsize=None)
def read_sweep(path: Path) -> list[dict]:
    """The sweep of a result file."""
    return json.loads(path.read_text(encoding="utf-8")).get("sweep") or []


def load_sweep(cell: Cell, min_tile: int = 0) -> Optional[Sweep]:
    """Sweep of the result shown, without the tiles smaller than min_tile."""
    if cell.status != OK or cell.path is None:
        return None
    points = [
        (p["params"], p.get("time") if p.get("error") is None else None)
        for p in read_sweep(cell.path)
        if all(v >= min_tile for v in p["params"].values())
    ]
    return Sweep(points) if any(t is not None for _, t in points) else None


def load_sweeps(panel: Panel, versions: list[str], pluto_min_tile: int) -> dict[str, dict[str, Sweep]]:
    """bench -> version -> sweep, for the benchmarks where every version has a parallel one."""
    out = {}
    for b in panel.benches:
        if any(panel.cells[b, v].status != OK or panel.cells[b, v].sequential for v in versions):
            continue
        sweeps = {v: load_sweep(panel.cells[b, v], 0 if v == PESTO else pluto_min_tile)
                  for v in versions}
        if all(sweeps.values()):
            out[b] = sweeps
            for v, s in sweeps.items():
                limit = panel.cells[b, v].timeout
                if limit and s.best * (1 + MAX_ABOVE / 100) > limit:
                    warn(f"{panel.group} {panel.size} {b} {v}: the {limit:g} s timeout hides "
                         f"configurations within {MAX_ABOVE}% of the best")
    return out


@functools.lru_cache(maxsize=None)  # several figures have the same remarks
def warn(text: str) -> None:
    """A remark on the data, on stderr."""
    print(f"note: {text}", file=sys.stderr)


# ---------------------------------------------------------------- drawing


class Figures:
    """Draws the figures and writes their files."""

    def __init__(self, config: dict, panels: list[Panel], args: argparse.Namespace):
        # pylint: disable=import-outside-toplevel
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({
            "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 7,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
            "axes.edgecolor": MUTED, "axes.linewidth": 0.5, "axes.spines.top": False,
            "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
            "grid.linewidth": 0.5, "text.color": INK, "axes.labelcolor": INK,
            "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.5,
            "ytick.major.width": 0.5, "ytick.minor.width": 0.3, "hatch.linewidth": 0.4,
        })
        self.plt = plt
        self.config, self.panels, self.args = config, panels, args

    # ---- helpers

    def groups(self) -> dict[str, list[Panel]]:
        """The panels of each group: a suite, or one tiling of it."""
        out: dict[str, list[Panel]] = {}
        for p in self.panels:
            out.setdefault(p.group, []).append(p)
        return out

    def files(self) -> list[tuple[str, str, list[Panel]]]:
        """(end of the file name, suite, panels): every size together, then one file per size."""
        out = []
        for group, panels in self.groups().items():
            if len(panels) > 1:
                out.append((group, panels[0].suite, panels))
            out += [(f"{group}-{p.size}", p.suite, [p]) for p in panels]
        return out

    def versions(self, panel: Panel, rectangular: bool = False) -> list[str]:
        """Pesto and the selected schedules, of Pluto and, if asked, of the rectangular baseline."""
        return [v for v in panel.versions
                if (rectangular or not v.startswith(RECT))
                and (v == PESTO or not self.args.schedule or v.removeprefix(RECT) in self.args.schedule)]

    @staticmethod
    def fill(version: str) -> dict[str, Any]:
        """Colour of the bars of a version, hatched for the rectangular baseline."""
        style: dict[str, Any] = {"facecolor": color_of(version)}
        if version.startswith(RECT):
            style |= {"hatch": RECT_HATCH, "edgecolor": "white", "linewidth": 0}
        return style

    def save(self, fig: Any, kind: str, name: str, header: list[str], rows: list[list]) -> None:
        """Write <kind>/<name>.pdf and its values, <kind>/data/<name>.csv."""
        out = self.args.output_dir / kind
        (out / "data").mkdir(parents=True, exist_ok=True)
        path = out / f"{name}.{self.args.format}"
        # no date in the file: the same data gives the same PDF
        meta = {"CreationDate": None} if self.args.format == "pdf" else None
        fig.savefig(path, dpi=300, metadata=meta)
        self.plt.close(fig)
        with (out / "data" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(["" if v is None else v for v in row] for row in rows)
        print(f"wrote {path}")

    @staticmethod
    def warn_stale(figure: str, panel: Panel, names: list[str]) -> None:
        """Values that are not those of the configuration of the time figure."""
        if names:
            warn(f"{figure} {panel.group} {panel.size}: not measured on the current best "
                 "configuration: " + ", ".join(names))

    def subplots(self, rows: int, height: float, cols: int = 1, width: float = FULL_WIDTH, **kw: Any):
        """Figure of the requested or default width; axes always as a 2D array."""
        return self.plt.subplots(
            rows, cols, figsize=(self.args.width or width, height), squeeze=False,
            layout="constrained", **kw,
        )

    @staticmethod
    def offsets(n: int) -> tuple[list[float], float]:
        """Centres of n bars around a benchmark, and their width."""
        width = 0.8 / n
        return [(i - (n - 1) / 2) * width for i in range(n)], width

    @staticmethod
    def bench_axis(ax: Any, labels: list[str], show: bool) -> None:
        """Benchmarks on the x axis, separated by thin lines."""
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_xticks(range(len(labels)), labels if show else [""] * len(labels),
                      rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=3)
        for i in range(1, len(labels)):
            ax.axvline(i - 0.5, color=GRID, lw=0.4, zorder=0)
        ax.grid(axis="y")

    @staticmethod
    def marker(ax: Any, x: float, status: str, version: str, y: float = 0.045) -> None:
        """Why there is no bar, at the height y (fraction of the axes)."""
        color = color_of(version)
        ax.plot([x], [y], MARKERS[status], transform=ax.get_xaxis_transform(), ms=2.6, color=color,
                mfc="none" if status in HOLLOW else color, mew=0.7, clip_on=False, zorder=4)

    @staticmethod
    def above(ax: Any, x: float, y: float, version: str) -> None:
        """Marker over the bar of a code that is not parallelized."""
        ax.plot([x], [y], MARKERS[SEQUENTIAL], ms=2.6, color=color_of(version),
                mfc="none", mew=0.7, zorder=4)

    def legend(self, fig: Any, versions: list[str], statuses: Iterable[str],
               extra: Iterable[tuple[Any, str]] = (), bars: str = "") -> None:
        """Versions, then the markers that the figure uses."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        handles: list[Any] = [
            Patch(**self.fill(v), label=bars.format(label(v)) if bars else label(v))
            for v in versions
        ]
        used = set(statuses)
        handles += [
            Line2D([], [], ls="", marker=m, ms=3.5, color=MUTED, mew=0.8,
                   mfc="none" if s in HOLLOW else MUTED, label=s)
            for s, m in MARKERS.items() if s in used
        ]
        for handle, text in extra:
            handle.set_label(text)
            handles.append(handle)
        # about 0.055 in per character and 0.35 in per handle and gap at 7 pt
        length = sum(0.055 * len(h.get_label()) + 0.35 for h in handles)
        ncol = math.ceil(len(handles) / math.ceil(length / (self.args.width or FULL_WIDTH)))
        fig.legend(handles=handles, loc="outside upper center", ncol=ncol, frameon=False,
                   handlelength=1.1, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.2)

    # ---- figures

    def time(self) -> None:
        """Absolute times."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D

        for name, suite, panels in self.files():
            versions = self.versions(panels[0], rectangular=True)
            fig, axes = self.subplots(len(panels), 0.75 + 1.55 * len(panels))
            offsets, width = self.offsets(len(versions))
            rows, statuses, noisy = [], [], False
            for ax, p in zip(axes[:, 0], panels):
                times = [c.time for c in p.cells.values() if c.time]
                if times:
                    ax.set_yscale("log")
                    ax.set_ylim(min(times) / 2.2, max(times) * 1.8)
                for i, b in enumerate(p.benches):
                    for v, dx in zip(versions, offsets):
                        c = p.cells[b, v]
                        rows.append([suite, p.size, b, v, c.status, c.time, c.stddev_pct,
                                     res.tile_size(c.params), int(c.sequential)])
                        if c.status != OK:
                            statuses.append(c.status)
                            self.marker(ax, i + dx, c.status, v)
                            continue
                        ax.bar(i + dx, c.time, width * 0.88, **self.fill(v))
                        if c.sequential:
                            statuses.append(SEQUENTIAL)
                            self.above(ax, i + dx, c.time * 1.35, v)
                        if (c.stddev_pct or 0) > self.args.noise:
                            noisy = True
                            ax.plot([i + dx], [c.time * 1.18], "d", ms=1.5, color=INK, mew=0)
                self.bench_axis(ax, p.benches, ax is axes[-1, 0])
                ax.set_title(p.size, loc="left", fontweight="bold")
                ax.set_ylabel("Time (s)")
            extra = [(Line2D([], [], ls="", marker="d", ms=3, color=INK, mew=0),
                      f"std. dev. > {self.args.noise:g}%")] if noisy else []
            self.legend(fig, versions, statuses, extra)
            self.save(fig, "time", name,
                      ["suite", "size", "bench", "version", "status", "time_s", "stddev_pct", "params",
                       "not_parallelized"],
                      rows)

    def speedup(self) -> None:
        """Speedup of Pesto over each schedule of Pluto and of the rectangular baseline."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.ticker import LogLocator

        for name, suite, panels in self.files():
            schedules = [v for v in self.versions(panels[0], rectangular=True) if v != PESTO]
            baseline = any(s.startswith(RECT) for s in schedules)
            fig, axes = self.subplots(len(panels), 0.75 + 1.55 * len(panels))
            offsets, width = self.offsets(len(schedules))
            rows, pluto_status, pesto_status = [], [], []
            for ax, p in zip(axes[:, 0], panels):
                values = {s: speedups(p, s) for s in schedules}
                parallel = {s: {b: x for b, x in values[s].items() if not p.cells[b, s].sequential}
                            for s in schedules}
                means = {s: geomean(parallel[s].values()) for s in schedules}
                every = [x for d in values.values() for x in d.values()] + [1.0]
                ax.set_yscale("log", base=2)
                ax.set_ylim(min(every) / 1.9, max(every) * 1.9)
                for i, b in enumerate(p.benches):
                    pesto = p.cells[b, PESTO]
                    if pesto.status != OK:
                        pesto_status.append(pesto.status)
                        self.marker(ax, i, pesto.status, PESTO)
                    for s, dx in zip(schedules, offsets):
                        x, status = values[s].get(b), p.cells[b, s].status
                        sequential = p.cells[b, s].sequential
                        rows.append([suite, p.size, b, s, x, pesto.status, status, int(sequential)])
                        if status != OK:
                            pluto_status.append(status)
                            self.marker(ax, i + dx, status, s, y=0.955)
                        if x is not None:
                            ax.bar(i + dx, x - 1, width * 0.88, bottom=1, **self.fill(s))
                            if sequential:
                                pluto_status.append(SEQUENTIAL)
                                self.above(ax, i + dx, max(x, 1) * 1.2, s)
                last = len(p.benches)
                for s, dx in zip(schedules, offsets):
                    if means[s] is None:
                        continue
                    ax.bar(last + dx, means[s] - 1, width * 0.88, bottom=1, **self.fill(s))
                    rows.append([suite, p.size, f"geomean (n={len(parallel[s])})", s, means[s], "", "", ""])
                    left_out = [b for b in p.benches if b not in parallel[s]]
                    if left_out:
                        warn(f"speedup {p.group} {p.size} {s}: not in the geometric mean: " + ", ".join(left_out))
                self.bench_axis(ax, p.benches + ["geomean"], ax is axes[-1, 0])
                ax.axvline(last - 0.5, color=MUTED, lw=0.6)
                ax.axhline(1, color=INK, lw=0.6)
                ax.yaxis.set_major_locator(LogLocator(base=2, numticks=20))  # every power of 2
                ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
                ax.yaxis.set_minor_locator(self.plt.NullLocator())
                ax.set_title(p.size, loc="left", fontweight="bold")
                lines = []
                for prefix, who in (("", "Pluto"), (RECT, "rectangular")):
                    texts = [f"{s.removeprefix(RECT)} {m:.2f} (n={len(parallel[s])})" for s, m in means.items()
                             if m is not None and s.startswith(RECT) == bool(prefix)]
                    if texts:
                        lines.append(f"geomean{f' vs {who}' if baseline else ''}: " + ", ".join(texts))
                ax.set_title("\n".join(lines), loc="right", x=0.995, color=MUTED, fontsize=7)
                ax.set_ylabel("Volume-guided speedup")
            self.legend(fig, schedules, [], bars="vs {}", extra=self.failure_handles(
                pluto_status, pesto_status, "Baseline" if baseline else "Pluto"))
            self.save(fig, "speedup", name,
                      ["suite", "size", "bench", "baseline", "speedup", "pesto_status", "baseline_status",
                       "baseline_not_parallelized"],
                      rows)

    @staticmethod
    def failure_handles(pluto: Iterable[str], pesto: Iterable[str], other: str) -> list[tuple[Any, str]]:
        """Legend of the markers of a speedup: those of the other version at the top, Pesto's at
        the bottom."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D

        return [
            (Line2D([], [], ls="", marker=MARKERS[s], ms=3.5, color=color, mew=0.8,
                    mfc="none" if s in HOLLOW else color), f"{who} {s}" + (" (not in geomean)" if s == SEQUENTIAL else ""))
            for who, color, used in ((other, MUTED, set(pluto)), ("Volume-guided", COLORS[PESTO], set(pesto)))
            for s in MARKERS if s in used
        ]

    def balance(self) -> None:
        """Balance of the points and of the busy time over the threads."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D

        summaries = lb.scan_summaries(self.args.loadbalance_dir, [])
        for name, suite, panels in self.files():
            versions = self.versions(panels[0])
            fig, axes = self.subplots(2 * len(panels), 0.75 + 2.1 * len(panels))
            offsets, width = self.offsets(len(versions))
            rows, statuses, ticks, stars = [], [], False, False
            for k, p in enumerate(panels):
                data = balances(p, versions, summaries, self.config)
                todo = [f"{b} {v}" for (b, v), x in data.items() if x.status == MISSING]
                if todo:
                    warn(f"balance {p.group} {p.size}: not measured yet: " + ", ".join(todo))
                old = [f"{b} {v}" for (b, v), x in data.items() if x.stale]
                self.warn_stale("balance", p, old)
                for (b, v), x in data.items():
                    rows.append([suite, p.size, b, v, x.status, x.volume, x.time, x.util_volume,
                                 x.util_time, int(x.uncounted), int(x.stale)])
                for j, (kind, title) in enumerate((("volume", "Volume"), ("time", "Time"))):
                    ax = axes[2 * k + j, 0]
                    for i, b in enumerate(p.benches):
                        for v, dx in zip(versions, offsets):
                            x = data[b, v]
                            y, util = getattr(x, kind), getattr(x, f"util_{kind}")
                            if y is None:
                                status = MISSING if x.status == OK else x.status
                                statuses.append(status)
                                self.marker(ax, i + dx, status, v, y=0.06)
                                continue
                            ax.bar(i + dx, y, width * 0.9, color=COLORS.get(v, OTHER_COLOR))
                            if util is not None and y - util > 0.02:
                                ticks = True
                                ax.plot([i + dx - width * 0.45, i + dx + width * 0.45], [util] * 2,
                                        color="white", lw=2.2, solid_capstyle="butt")
                                ax.plot([i + dx - width * 0.45, i + dx + width * 0.45], [util] * 2,
                                        color=INK, lw=1, solid_capstyle="butt")
                            if x.uncounted:
                                stars = True
                                ax.text(i + dx, y, "*", ha="center", va="bottom", fontsize=6.5)
                    self.bench_axis(ax, p.benches, 2 * k + j == 2 * len(panels) - 1)
                    ax.set_ylim(0, 1.08)
                    ax.set_yticks([0, 0.5, 1])
                    ax.set_ylabel("avg / max")
                    ax.set_title(f"{p.size}, {title.lower()} balance", loc="left", fontweight="bold")
            extra = []
            if ticks:
                extra.append((Line2D([], [], color=INK, lw=1), "over all cores, idle ones included"))
            if stars:
                extra.append((Line2D([], [], ls="", marker="$*$", ms=3.5, color=INK, mew=0),
                              "some regions not counted"))
            self.legend(fig, versions, statuses, extra)
            self.save(fig, "balance", name,
                      ["suite", "size", "bench", "version", "status", "balance_volume", "balance_time",
                       "util_volume", "util_time", "uncounted_regions", "other_configuration"], rows)

    def balance_box(self) -> None:
        """Busy time of every thread, one small panel per kernel."""
        summaries = lb.scan_summaries(self.args.loadbalance_dir, [])
        for source in self.args.box_source or BOX_SOURCES:
            for p in self.panels:
                versions = self.versions(p)
                data = thread_times(p, versions, summaries, self.config, source, self.args.loadbalance_dir)
                if not data:
                    warn(f"balance-box {source} {p.group} {p.size}: no data"
                         + (", run loadbalance.py run --variants time --skip-done" if source == "time" else ""))
                    continue
                used = summaries_of(p, summaries, self.config)
                self.warn_stale(f"balance-box {source}", p, [
                    f"{b} {v}" for b, v in data if other_configuration(p.cells[b, v], used[b, v])])
                self.boxes(source, p, versions, data)

    def boxes(self, source: str, p: Panel, versions: list[str], data: dict) -> None:
        """One balance-box file."""
        # pylint: disable=too-many-locals
        benches = [b for b in p.benches if any((b, v) in data for v in versions)]
        left_out = [b for b in p.benches if b not in benches]
        if left_out:
            warn(f"balance-box {source} {p.group} {p.size}: no data for " + ", ".join(left_out))
        cols = min(BOX_COLUMNS.get(p.group, 5), len(benches))
        lines = math.ceil(len(benches) / cols)
        fig, axes = self.subplots(lines, 0.45 + 1.15 * lines, cols=cols)
        flat, rows, statuses = list(axes.flat), [], []
        for ax in flat[len(benches):]:
            ax.set_axis_off()
        for ax, b in zip(flat, benches):
            top = max(max(data[b, v]) for v in versions if (b, v) in data)
            unit, scale = ("s", 1) if top >= 0.1 else ("ms", 1e3)
            for x, v in enumerate(versions):
                cell = p.cells[b, v]
                if (b, v) not in data:
                    status = SEQUENTIAL if cell.sequential else MISSING if cell.status == OK else cell.status
                    statuses.append(status)
                    self.marker(ax, x, status, v, y=0.07)
                    rows.append([p.suite, p.size, b, v, status] + [None] * 7)
                    continue
                stats = box_stats(data[b, v])
                rows.append([p.suite, p.size, b, v, OK, *stats.values(), statistics.fmean(data[b, v]),
                             len(data[b, v])])
                color = COLORS.get(v, OTHER_COLOR)
                line = {"color": color, "lw": 0.9}
                ax.bxp([{k: t * scale for k, t in stats.items()}], positions=[x], widths=0.55,
                       showfliers=False, patch_artist=True, whiskerprops=line, capprops=line,
                       boxprops={"facecolor": color, "edgecolor": color, "lw": 0.9, "alpha": 0.45},
                       medianprops={"color": INK, "lw": 1.1})
            ax.set_xlim(-0.6, len(versions) - 0.4)
            ax.set_ylim(0, top * scale * 1.06)
            ax.set_xticks([])
            ax.yaxis.set_major_locator(self.plt.MaxNLocator(4))
            ax.tick_params(axis="y", labelsize=6, pad=2)
            ax.grid(axis="y")
            ax.set_title(f"{b} ({unit})", fontsize=7)
        fig.supylabel("Busy time of the threads", fontsize=7)
        self.legend(fig, versions, statuses)
        self.save(fig, "balance-box", f"{source}-{p.group}-{p.size}",
                  ["suite", "size", "bench", "version", "status", "min_s", "q1_s", "median_s", "q3_s",
                   "max_s", "mean_s", "n_cores"], rows)

    def tuning_curve(self) -> None:
        """Share of the configurations close to the best one, median over the benchmarks."""
        groups = self.groups()
        self.curves("all", list(groups.values()))
        for name, columns in self.size_ranks(groups).items():
            self.curves(name, columns)
        for group, panels in groups.items():
            for p in panels if len(panels) > 1 else []:
                self.curves(f"{group}-{p.size}", [[p]])

    @staticmethod
    def size_ranks(groups: dict[str, list[Panel]]) -> dict[str, list[list[Panel]]]:
        """The smallest and the largest size of every group: the suites do not have the same sizes."""
        if len(groups) < 2 or any(len(panels) < 2 for panels in groups.values()):
            return {}
        return {name: [[panels[i]] for panels in groups.values()] for name, i in (("small", 0), ("large", -1))}

    def curves(self, name: str, groups: list[list[Panel]]) -> None:
        """One tuning-curve file: a column per group."""
        fig, axes = self.subplots(1, 2.15, cols=len(groups), width=COLUMN_WIDTH, sharey=True)
        above = list(range(0, MAX_ABOVE + 1))
        rows = []
        for ax, panels in zip(axes[0], groups):
            suite, tiling = panels[0].suite, panels[0].tiling
            versions = self.versions(panels[0])
            cases = [s for p in panels
                     for s in load_sweeps(p, versions, self.args.pluto_min_tile).values()]
            for v in versions:
                if not cases:
                    continue
                ys = [statistics.median(c[v].share(x) for c in cases) for x in above]
                rows += [[suite, tiling, v, len(cases), x, y] for x, y in zip(above, ys)]
                ax.plot(above, ys, color=COLORS.get(v, OTHER_COLOR), lw=1.4, clip_on=False,
                        ls="-" if v == PESTO else {"static": "--", "dynamic": "-.", "guided": ":"}.get(v, "-"))
            ax.set_xlim(0, MAX_ABOVE)
            ax.set_ylim(bottom=0)
            ax.grid()
            title = SUITE_NAMES.get(suite, suite) + (f", {panels[0].size}" if len(panels) == 1 else "")
            if tiling:
                title += f"\n{TILING_NAMES[tiling]}"
            sep = "\n" if len(groups) > 2 else " "  # narrow columns
            ax.set_title(f"{title}{sep}(n={len(cases)})", loc="left", fontweight="bold")
        fig.supxlabel("Slowdown vs best (%)", fontsize=7)
        axes[0, 0].set_ylabel("Configurations (%)")
        self.curve_legend(fig, self.versions(self.panels[0]))
        self.save(fig, "tuning-curve", name, ["suite", "tiling", "version", "n_cases", "within_pct", "median_share_pct"], rows)

    @staticmethod
    def curve_legend(fig: Any, versions: list[str]) -> None:
        """Legend with the line styles."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D

        styles = {"static": "--", "dynamic": "-.", "guided": ":"}
        fig.legend(handles=[
            Line2D([], [], color=COLORS.get(v, OTHER_COLOR), lw=1.4, ls=styles.get(v, "-"), label=label(v))
            for v in versions
        ], loc="outside upper center", ncol=2, frameon=False, handlelength=2.2, columnspacing=1.2,
            borderaxespad=0.2)

    def tuning_bars(self) -> None:
        """Share of the configurations within NEAR_BEST% of the best one."""
        for name, suite, panels in self.files():
            versions = self.versions(panels[0])
            fig, axes = self.subplots(len(panels), 0.75 + 1.4 * len(panels))
            offsets, width = self.offsets(len(versions))
            rows, statuses = [], []
            for ax, p in zip(axes[:, 0], panels):
                for i, b in enumerate(p.benches):
                    for v, dx in zip(versions, offsets):
                        c = p.cells[b, v]
                        sweep = load_sweep(c, 0 if v == PESTO else self.args.pluto_min_tile)
                        share = sweep.share(NEAR_BEST) if sweep else None
                        rows.append([suite, p.size, b, v, c.status, share,
                                     len(sweep.points) if sweep else None])
                        if share is None:
                            status = MISSING if c.status == OK else c.status
                            statuses.append(status)
                            self.marker(ax, i + dx, status, v)
                        else:
                            ax.bar(i + dx, share, width * 0.88, color=COLORS.get(v, OTHER_COLOR))
                self.bench_axis(ax, p.benches, ax is axes[-1, 0])
                ax.set_title(p.size, loc="left", fontweight="bold")
                ax.set_ylabel(f"Within {NEAR_BEST}% of best\n(% of configurations)")
            self.legend(fig, versions, statuses)
            self.save(fig, "tuning-bars", name,
                      ["suite", "size", "bench", "version", "status", f"within_{NEAR_BEST}pct_share",
                       "n_configurations"], rows)

    def tuning_heatmap(self) -> None:
        """Time over the first two tile parameters, Pesto beside Pluto static."""
        wanted = [b.rstrip("/").split("/")[-1] for b in self.args.bench] or HEATMAP_BENCHES
        schedule = (self.args.schedule or ["static"])[0]
        for bench in wanted:
            versions = [PESTO, schedule]
            shown = [p for p in self.panels if bench in p.benches
                     and any(p.cells[bench, v].status == OK for v in versions if v in p.versions)]
            if not shown:
                warn(f"tuning-heatmap: no sweep of {bench}")
                continue
            if len(shown) > 1:
                self.heatmap(bench, bench, versions, shown)
            for p in shown:
                self.heatmap(f"{bench}-{p.size}", bench, versions, [p])

    def heatmap(self, name: str, bench: str, versions: list[str], panels: list[Panel]) -> None:
        """One tuning-heatmap file: a row per size, a column per version."""
        # pylint: disable=import-outside-toplevel,too-many-locals
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Patch

        # one hue: the darker, the closer to the best
        cmap = LinearSegmentedColormap.from_list("near_best", ["#173a8a", "#5f8fe0", "#dce8fb"])
        cmap.set_bad(alpha=0)
        fig, axes = self.subplots(len(panels), 0.75 + 1.5 * len(panels), cols=2, width=COLUMN_WIDTH)
        rows, image = [], None
        for line, p in zip(axes, panels):
            for ax, v in zip(line, versions):
                ax.set_title(f"{label(v)}, {p.size}", loc="left", fontweight="bold")
                sweep = load_sweep(p.cells[bench, v])
                if sweep is None:
                    ax.set_axis_off()
                    ax.text(0.5, 0.5, p.cells[bench, v].status, ha="center", transform=ax.transAxes)
                    continue
                first, second = list(sweep.points[0][0])[:2]
                xs = sorted({q[first] for q, _ in sweep.points})
                ys = sorted({q[second] for q, _ in sweep.points})
                grid = [[math.nan] * len(xs) for _ in ys]
                for q, t in sweep.points:
                    i, j = ys.index(q[second]), xs.index(q[first])
                    if t is not None and not t / sweep.best >= grid[i][j]:
                        grid[i][j] = t / sweep.best
                rows += [[p.suite, p.size, bench, v, x, y, None if math.isnan(grid[i][j]) else grid[i][j]]
                         for i, y in enumerate(ys) for j, x in enumerate(xs)]
                ax.set_facecolor("#efefef")
                ax.patch.set(hatch="////", edgecolor="#bbbbbb")
                image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=1,
                                  vmax=1 + MAX_ABOVE / 100, interpolation="nearest")
                ax.set_xticks(range(len(xs)), xs, rotation=90)
                ax.set_yticks(range(len(ys)), ys)
                ax.tick_params(length=0, labelsize=6)
                ax.set_xlabel(first)
                ax.set_ylabel(second)
        if image is not None:
            bar = fig.colorbar(image, ax=axes, extend="max", aspect=30, pad=0.02)
            bar.set_label("Time / best time")
            bar.outline.set_linewidth(0.5)
        fig.legend(handles=[Patch(facecolor="#efefef", edgecolor="#bbbbbb", hatch="////",
                                  label="every configuration stopped as too slow")],
                   loc="outside upper center", frameon=False, borderaxespad=0.2)
        self.save(fig, "tuning-heatmap", name,
                  ["suite", "size", "bench", "version", "param_1", "param_2", "time_over_best"], rows)


    def ablation(self) -> None:
        """Hybrid against full algebraic tiling, one file per size."""
        found = ablation(self.config, self.args)
        if not found:
            warn("ablation: no result for both the hybrid and the full algebraic tiling")
        for p, cells in found:
            fig, ((ax,),) = self.subplots(1, 1.9)
            ratios = {b: f.time / h.time for b, (h, f) in cells.items() if h.time and f.time}
            for i, (b, (h, f)) in enumerate(cells.items()):
                if b in ratios:
                    ax.bar(i, ratios[b] - 1, 0.6, bottom=1, color=COLORS[PESTO])
                else:
                    self.marker(ax, i, (f if h.time else h).status, PESTO)
            ax.axhline(1, color=INK, lw=0.7)
            mean = geomean(ratios.values())
            ax.set_ylabel("Time, full algebraic / hybrid")
            ax.set_title(f"{SUITE_NAMES.get(p.suite, p.suite)} {p.size}"
                         + (f", geometric mean {mean:.2f}" if mean else ""), loc="left", fontweight="bold")
            self.bench_axis(ax, list(cells), True)
            self.save(fig, "ablation", f"{p.suite}-{p.size}",
                      ["suite", "size", "bench", "hybrid_time", "atiling_time", "ratio",
                       "hybrid_status", "atiling_status"],
                      [[p.suite, p.size, b, h.time, f.time, ratios.get(b), h.status, f.status]
                       for b, (h, f) in cells.items()])

    def overhead(self) -> None:
        """Share of the kernel time spent in the Trahrhe functions."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D

        summaries = lb.scan_summaries(self.args.overhead_dir, [])
        for name, suite, panels in self.files():
            found = [(p, overheads(p, summaries, self.config)) for p in panels]
            found = [(p, data) for p, data in found if data]
            if not found:
                warn(f"overhead {name}: no result")
                continue
            fig, axes = self.subplots(len(found), 0.75 + 1.4 * len(found))
            rows = []
            for ax, (p, data) in zip(axes[:, 0], found):
                self.warn_stale("overhead", p, [b for b in p.benches if b in data and data[b][1]])
                shares = [100 * m[k] for m, _ in data.values() for k in ("share_sum", "share_max") if m[k] > 0]
                ax.set_yscale("log")
                if shares:
                    ax.set_ylim(min(shares) / 2, max(shares) * 2)
                for i, b in enumerate(p.benches):
                    if b not in data:
                        cell = p.cells[b, PESTO]
                        status = MISSING if cell.status == OK else cell.status
                        self.marker(ax, i, status, PESTO)
                        rows.append([suite, p.size, b, status] + [None] * 7)
                        continue
                    m, stale = data[b]
                    mean, worst = 100 * m["share_sum"], 100 * m["share_max"]
                    ax.bar(i, mean, 0.6, color=COLORS[PESTO])
                    ax.plot([i - 0.3, i + 0.3], [worst] * 2, color=INK, lw=1, solid_capstyle="butt")
                    rows.append([suite, p.size, b, OK, mean, worst, int(m["calls"]), m["ns_per_call"],
                                 m["plain_time"], m["slowdown"], int(stale)])
                self.bench_axis(ax, p.benches, ax is axes[-1, 0])
                ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
                ax.set_ylabel("% of kernel time")
                ax.set_title(p.size, loc="left", fontweight="bold")
            self.legend(fig, [PESTO], [r[3] for r in rows if r[3] != OK],
                        [(Line2D([], [], color=INK, lw=1), "slowest thread")],
                        bars="Trahrhe functions, mean of the threads")
            self.save(fig, "overhead", name,
                      ["suite", "size", "bench", "status", "mean_pct", "max_thread_pct", "calls",
                       "ns_per_call", "kernel_time_s", "instrumented_slowdown", "other_configuration"], rows)

    def maxcut(self) -> None:
        """Trahrhe's max_cut_volume() against that of gen_maxcut.py, one file per size."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.patches import Patch

        summaries = lb.scan_summaries(self.args.maxcut_dir, [])
        found = [(p, maxcuts(p, summaries, self.config)) for p in self.panels]
        if not any(data for _, data in found):
            warn("maxcut: no result")
        for p, data in found:
            if not data:
                continue
            benches = [b for b in p.benches if b in data]
            left_out = [b for b in p.benches if b not in data]
            if left_out:
                warn(f"maxcut {p.group} {p.size}: no data for " + ", ".join(left_out))
            self.warn_stale("maxcut", p, [b for b in benches if data[b].stale])
            fig, axes = self.subplots(2, 3.2)
            top, bottom = axes[:, 0]
            offsets, width = self.offsets(len(MAXCUT_FORMS))
            for i, b in enumerate(benches):
                x = data[b]
                top.bar(i, x.ratio - 1, 0.6, bottom=1, color=MAXCUT_FORMS["trahrhe"][0])
                top.plot([i, i], [x.low, x.high], color=INK, lw=0.8)
                for (form, (color, _)), dx in zip(MAXCUT_FORMS.items(), offsets):
                    bottom.bar(i + dx, 100 * x.share[form], width * 0.88, color=color)
            top.axhline(1, color=INK, lw=0.7)
            top.set_ylabel("Time, Trahrhe / script")
            mean = geomean(x.ratio for x in data.values())
            top.set_title(f"{p.size}, kernel time, geometric mean {mean:.2f}", loc="left", fontweight="bold")
            bottom.set_yscale("log")
            bottom.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
            bottom.set_ylabel("% of kernel time")
            bottom.set_title(f"{p.size}, time in max_cut_volume()", loc="left", fontweight="bold")
            self.bench_axis(top, benches, False)
            self.bench_axis(bottom, benches, True)
            self.legend(fig, [], [], [(Patch(color=color), text) for color, text in MAXCUT_FORMS.values()])
            self.save(fig, "maxcut", f"{p.group}-{p.size}",
                      ["suite", "size", "bench", "script_time_s", "trahrhe_time_s", "ratio", "ratio_low",
                       "ratio_high", "script_maxcut_pct", "trahrhe_maxcut_pct", "other_configuration"],
                      [[p.suite, p.size, b, *x.times.values(), x.ratio, x.low, x.high,
                        *(100 * s for s in x.share.values()), int(x.stale)]
                       for b, x in ((b, data[b]) for b in benches)])

    def maxcut_pluto(self) -> None:
        """Speedup of both forms of max_cut_volume() over the best Pluto schedule, one file per size.
        Pluto's times come from the article runs: the tick is Pesto in the same runs."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.ticker import LogLocator

        summaries = lb.scan_summaries(self.args.maxcut_dir, [])
        found = [(p, maxcuts(p, summaries, self.config)) for p in self.panels]
        if not any(data for _, data in found):
            warn("maxcut-pluto: no result")
        for p, data in found:
            if not data:
                continue
            schedules = [v for v in self.versions(p) if v != PESTO]
            best = {b: best_pluto(p, b, schedules) for b in p.benches}
            benches = [b for b in p.benches if b in data and best[b]]
            left_out = [b for b in p.benches if b not in benches]
            if left_out:
                warn(f"maxcut-pluto {p.group} {p.size}: no data for " + ", ".join(left_out))
            if not benches:
                continue
            self.warn_stale("maxcut-pluto", p, [b for b in benches if data[b].stale])
            fig, axes = self.subplots(1, 2.3)
            ax = axes[0, 0]
            offsets, width = self.offsets(len(MAXCUT_FORMS))
            speedup: dict[str, dict[str, float]] = {"article": {}, **{f: {} for f in MAXCUT_FORMS}}
            rows, statuses = [], []
            for b in benches:
                pluto, pesto = p.cells[b, best[b]], p.cells[b, PESTO]
                speedup["article"][b] = pluto.time / pesto.time if pesto.time else math.nan
                for form in MAXCUT_FORMS:
                    speedup[form][b] = pluto.time / data[b].times[form]
                rows.append([p.suite, p.size, b, best[b], pluto.time, pesto.time, *data[b].times.values(),
                             *(speedup[k][b] for k in speedup), int(pluto.sequential), int(data[b].stale)])
            averaged = [b for b in benches if not p.cells[b, best[b]].sequential
                        and not math.isnan(speedup["article"][b])]
            means = {k: geomean(v[b] for b in averaged) for k, v in speedup.items()}
            labels = benches + (["geomean"] if averaged else [])
            for i, b in enumerate(labels):
                get = {k: v.get(b, means[k]) for k, v in speedup.items()}
                for (form, (color, _)), dx in zip(MAXCUT_FORMS.items(), offsets):
                    ax.bar(i + dx, get[form] - 1, width * 0.88, bottom=1, color=color)
                ax.plot([i - 0.42, i + 0.42], [get["article"]] * 2, color=INK, lw=1.1, zorder=4)
                if b in best and p.cells[b, best[b]].sequential:
                    statuses.append(SEQUENTIAL)
                    self.above(ax, i, max(1, *(x for x in get.values() if not math.isnan(x))) * 1.2, best[b])
            every = [x for v in speedup.values() for x in v.values() if not math.isnan(x)] + [1.0]
            ax.set_yscale("log", base=2)
            ax.set_ylim(min(every) / 1.3, max(every) * 1.3)
            ax.yaxis.set_major_locator(LogLocator(base=2, numticks=20))
            ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
            ax.yaxis.set_minor_locator(self.plt.NullLocator())
            self.bench_axis(ax, labels, True)
            ax.axhline(1, color=INK, lw=0.6)
            ax.set_ylabel("Speedup over best Pluto")
            ax.set_title(p.size, loc="left", fontweight="bold")
            if averaged:
                ax.axvline(len(benches) - 0.5, color=MUTED, lw=0.6)
                ax.set_title(f"geomean (n={len(averaged)}): gen_maxcut.py {means['script']:.2f}, "
                             f"Trahrhe {means['trahrhe']:.2f}, article runs {means['article']:.2f}",
                             loc="right", x=0.995, color=MUTED, fontsize=7)
            self.legend(fig, [], statuses,
                        [(Patch(color=color), text) for color, text in MAXCUT_FORMS.values()]
                        + [(Line2D([], [], color=INK, lw=1.1), "Pesto in the article runs")])
            self.save(fig, "maxcut-pluto", f"{p.group}-{p.size}",
                      ["suite", "size", "bench", "pluto_schedule", "pluto_time_s", "article_time_s",
                       "script_time_s", "trahrhe_time_s", "article_speedup", "script_speedup",
                       "trahrhe_speedup", "pluto_not_parallelized", "other_configuration"], rows)

    def scaling(self) -> None:
        """Speedup over the original sequential code against the number of threads."""
        # pylint: disable=import-outside-toplevel
        from matplotlib.lines import Line2D

        found = scalings(*scaling_source(self.config, self.args))
        if not found:
            warn("scaling: no result")
            return
        cols = min(3, len(found))
        lines = math.ceil(len(found) / cols)
        fig, axes = self.subplots(lines, 0.55 + 1.75 * lines, cols=cols)
        flat, rows, statuses = list(axes.flat), [], set()
        for ax in flat[len(found):]:
            ax.set_axis_off()
        for ax, s in zip(flat, found):
            threads = sorted({n for line in s.cells.values() for n in line})
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.plot(threads, threads, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
            for v, line in s.cells.items():
                color, style, marker = LINES[v]
                ys = [s.speedup(v, n) for n in line]
                ax.plot(list(line), [math.nan if y is None else y for y in ys], color=color, ls=style,
                        lw=1.2, marker=marker, ms=3, mew=0, zorder=4 if v == PESTO else 3)
                for (n, c), y in zip(line.items(), ys):
                    rows.append([s.suite, s.bench, v, n, c.status, c.time, c.stddev_pct, s.sequential, y,
                                 y / n if y else None, res.tile_size(c.params)])
                    if c.status in (TIMEOUT, FAILED):
                        statuses.add(c.status)
                        self.marker(ax, n, c.status, v)
            ax.set_xticks(threads, [str(n) for n in threads])
            ax.xaxis.set_minor_locator(self.plt.NullLocator())
            ax.yaxis.set_major_formatter(lambda y, _: f"{y:g}")
            ax.yaxis.set_minor_locator(self.plt.NullLocator())
            ax.grid()
            ax.set_title(f"{s.bench} ({SUITE_NAMES.get(s.suite, s.suite)})", loc="left", fontweight="bold")
        fig.supxlabel("Threads", fontsize=7)
        fig.supylabel("Speedup over the sequential code", fontsize=7)
        handles = [
            Line2D([], [], color=LINES[v][0], ls=LINES[v][1], marker=LINES[v][2], ms=3, mew=0, lw=1.2,
                   label="Pesto" if v == PESTO else label(v))
            for v in LINES if any(v in s.cells for s in found)
        ]
        handles.append(Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1, 2)), label="ideal"))
        handles += [Line2D([], [], ls="", marker=MARKERS[x], ms=3.5, color=MUTED, label=x)
                    for x in MARKERS if x in statuses]
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
                   handlelength=2.2, columnspacing=1.2, borderaxespad=0.2)
        self.save(fig, "scaling", "all",
                  ["suite", "bench", "version", "threads", "status", "time_s", "stddev_pct", "sequential_s",
                   "speedup", "efficiency", "params"], rows)


def label(version: str) -> str:
    """Legend text of a version."""
    if version == FULL_ALGEBRAIC:
        return "Pesto, full algebraic"
    if version.startswith(RECT):
        return f"Pesto, rectangular {version.removeprefix(RECT)}"
    return "Pesto, volume-guided" if version == PESTO else f"Pluto {version}"


def color_of(version: str) -> str:
    """Colour of a version: that of its schedule for the rectangular baseline."""
    return COLORS.get(version.removeprefix(RECT), OTHER_COLOR)


FIGURES = {
    "time": Figures.time,
    "speedup": Figures.speedup,
    "balance": Figures.balance,
    "balance-box": Figures.balance_box,
    "ablation": Figures.ablation,
    "tuning-curve": Figures.tuning_curve,
    "tuning-bars": Figures.tuning_bars,
    "tuning-heatmap": Figures.tuning_heatmap,
    "overhead": Figures.overhead,
    "maxcut": Figures.maxcut,
    "maxcut-pluto": Figures.maxcut_pluto,
    "scaling": Figures.scaling,
}


# ---------------------------------------------------------------- command line


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Command line."""
    ap = argparse.ArgumentParser(description="Draw the figures of the article.")
    ap.add_argument("figure", nargs="+", choices=[*FIGURES, "all"])
    ap.add_argument("-c", "--config", type=Path, default=article.DEFAULT_CONFIG)
    ap.add_argument("--results-dir", type=Path, help="results root (default: results_dir of the config)")
    ap.add_argument("--loadbalance-dir", type=Path, default=lb.DEFAULT_OUT)
    ap.add_argument("--overhead-dir", type=Path, default=OVERHEAD_DIR)
    ap.add_argument("--maxcut-dir", type=Path, default=MAXCUT_DIR)
    ap.add_argument("-s", "--suite", action="append", default=[])
    ap.add_argument("-b", "--bench", action="append", default=[], help="name or path")
    ap.add_argument("-z", "--size", action="append", default=[])
    ap.add_argument("--schedule", action="append", default=[],
                    help="Pluto schedules (default: all; static for tuning-heatmap)")
    ap.add_argument("--since", default=SINCE, help="only date directories >= SINCE (default %(default)s)")
    ap.add_argument("--noise", type=float, default=5.0, metavar="PCT",
                    help="time: mark results whose stddev is above PCT%% (default 5)")
    ap.add_argument("--box-source", action="append", choices=BOX_SOURCES, default=[],
                    help="balance-box: time of the threads from the LIKWID regions (inflated by the "
                    "markers) or from the 'time' variant of loadbalance.py (default: both)")
    ap.add_argument("--pluto-min-tile", type=int, default=0, metavar="N",
                    help="tuning-curve and tuning-bars: ignore Pluto's configurations with a tile "
                    "size below N")
    ap.add_argument("-o", "--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--format", choices=("pdf", "png"), default="pdf")
    ap.add_argument("--width", type=float, help=f"inches (default: {FULL_WIDTH:g}, or {COLUMN_WIDTH:g} "
                    "for tuning-curve and tuning-heatmap)")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        config = article.load_config(args.config)
    except (article.ConfigError, OSError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    panels = load_panels(config, args)
    if set(args.figure) != {"scaling"} and not any(c.status != MISSING for p in panels for c in p.cells.values()):
        print("No result found", file=sys.stderr)
        return 1
    figures = Figures(config, panels, args)
    for name in FIGURES if "all" in args.figure else dict.fromkeys(args.figure):
        FIGURES[name](figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
