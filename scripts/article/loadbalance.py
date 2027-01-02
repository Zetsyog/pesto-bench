#!/usr/bin/env python3
"""Load-balance evaluation of the best configuration of every article run.

    scripts/article/loadbalance.py best [--list]              # best params -> manifest
    scripts/article/loadbalance.py run [-b gemm -z xl2]       # instrument, build, measure
    scripts/article/loadbalance.py report [--format ods -o lb.generated.ods]
    scripts/article/loadbalance.py report --view pivot        # versions side by side
    scripts/article/loadbalance.py report --view speedup      # where each speedup comes from

`best` takes, for every run (suite, size, experiment, bench, Pluto schedule), the parameters
of its best re-measured configuration (lowest trimmed mean of the perf phase among the
correct ones, over every date) and writes them to a manifest. `run` rebuilds each of them
exactly as finetune does (same config, scripts/article/run.py), with an instrumentation
added just before compilation, and measures:

    volume          points per thread per parallel region (loadbalance.h)
    time            busy time per thread per parallel region (loadbalance.h, time only)
    likwid-kernel   hardware counters per core, one marker region around the kernel
    likwid-regions  hardware counters per core, one marker region per parallel nest

`report` prints the indicators. See doc/LoadBalance.md.
"""

import argparse
import datetime
import importlib.util
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import tomllib

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

# pylint: disable=wrong-import-position
from finetune.experiment import build_ftrun  # noqa: E402
from finetune.options import FTOptions  # noqa: E402
from finetune.params import FTParamInstance  # noqa: E402
from finetune.results import options_dict  # noqa: E402
from finetune.run import parse_kernel_time  # noqa: E402
from loadbalance import likwid_csv  # noqa: E402
from loadbalance.instrument import StepAwkLoadBalance, StepLikwid, bench_filter  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "article_results", Path(__file__).resolve().parent / "results.py"
)
results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(results)
article = results.article  # scripts/article/run.py
ods = results.ods

AWK_SCRIPT = ROOT / "pesto" / "utilities" / "load-balance-evaluation" / "instrument_omp.awk"
DEFAULT_OUT = ROOT / "results" / "loadbalance"
VARIANTS = ("volume", "time", "likwid-kernel", "likwid-regions")
DEFAULT_GROUPS = {"polybench": ["CLOCK", "FLOPS_DP", "MEM"], "npdp": ["CLOCK", "MEM"]}
LB_JSON = "[loadbalance-json] "
# finetune options of the run.py command that only write files: not wanted here
DROPPED_OPTIONS = {"--log-file", "-o", "--output", "--save-incorrect", "--save-incorrect-sources"}
# options compared with those of the sweep, to detect a config changed since
COMPARED_OPTIONS = (
    "compiler_version", "compiler_cflags", "compiler_extra_flags", "pluto",
    "force_omp_schedule", "env", "gen_maxcut", "maxcut_instantiate", "maxcut_params",
)

logger = logging.getLogger("loadbalance")


class LBError(Exception):
    """An entry cannot be evaluated."""


# ---------------------------------------------------------------- best


def stem_of(bench: str, schedule: Optional[str]) -> str:
    """<bench>[_<schedule>], as the article result files."""
    return bench + (f"_{article.schedule_slug(schedule)}" if schedule else "")


def _filters_ns(args: argparse.Namespace) -> argparse.Namespace:
    """The filter arguments in the form results.selected() expects."""
    return argparse.Namespace(
        suite=args.suite, experiment=args.experiment, bench=args.bench, size=args.size,
        schedule=args.schedule, date=getattr(args, "date_filter", []) or [],
        since=getattr(args, "since", None), until=getattr(args, "until", None),
    )


def check_perf(data: dict, params: dict) -> Optional[str]:
    """Why the perf record of params is not a full re-measurement, None if it is."""
    opts = data.get("options") or {}
    nmedian = opts.get("perf_nmedianrun") or 1
    rec = next((p for p in data.get("perf") or [] if p.get("params") == params), None)
    if rec is None:
        return "no perf record for the best parameters"
    if rec.get("error"):
        return f"perf error: {rec['error']}"
    times = [t for t in rec.get("times") or [] if t is not None]
    if len(times) < nmedian:
        return f"perf record has {len(times)} times, fewer than perf_nmedianrun={nmedian}"
    return None


def best_entries(config: dict, args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    """(entries, skipped) of the manifest: the best re-measured configuration of each run."""
    root = ROOT / config.get("defaults", {}).get("results_dir", "results/article")
    if args.results_dir:
        root = args.results_dir
    ns = _filters_ns(args)
    experiments = config.get("experiment", {})
    found = [r for r in results.scan(root, config) if r.experiment in experiments and results.selected(r, ns)]
    order = results.Order(config)
    built = results.build_entries(found, "best", complete_only=not args.include_interrupted)
    entries, skipped = [], []
    for e in sorted(built, key=lambda e: order.entry(e.key)):
        suite, size, experiment, bench, schedule = e.key
        key = {"suite": suite, "size": size, "experiment": experiment, "bench": bench,
               "schedule": schedule, "tool": e.tool}
        r = e.chosen
        if r is None:
            skipped.append(key | {"reason": e.latest.label})
            continue
        try:
            data = json.loads(r.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            skipped.append(key | {"reason": f"unreadable: {err}"})
            continue
        reason = check_perf(data, r.params)
        if reason:
            skipped.append(key | {"reason": reason, "source": str(r.path)})
            continue
        opts = data.get("options") or {}
        entries.append(key | {
            "params": r.params,
            "trimmed_mean": r.time,
            "stddev_pct": r.stddev_pct,
            "perf_nrun": opts.get("perf_nrun"),
            "perf_nmedianrun": opts.get("perf_nmedianrun"),
            "date": r.date,
            "source": str(r.path.relative_to(ROOT) if r.path.is_relative_to(ROOT) else r.path),
        })
    return entries, skipped


def cmd_best(args: argparse.Namespace, config: dict) -> int:
    """Write (or list) the manifest of the best configurations."""
    entries, skipped = best_entries(config, args)
    if args.list:
        for e in entries:
            params = ",".join(f"{k}={v}" for k, v in e["params"].items())
            sched = f" [{e['schedule']}]" if e["schedule"] else ""
            print(f"{e['suite']} {e['size']} {e['experiment']} {e['bench']}{sched}: "
                  f"{params}  {e['trimmed_mean']:.6f} s  ({e['date']})")
        for s in skipped:
            sched = f" [{s['schedule']}]" if s["schedule"] else ""
            print(f"skipped: {s['suite']} {s['size']} {s['experiment']} {s['bench']}{sched}: {s['reason']}")
        print(f"{len(entries)} entries, {len(skipped)} skipped")
        return 0
    path = args.manifest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "version": 1,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "selection": "best_correct: lowest trimmed mean of the perf phase, over every date",
        "entries": entries,
        "skipped": skipped,
    }, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {len(entries)} entries, {len(skipped)} skipped")
    return 0


# ---------------------------------------------------------------- build


def strip_options(argv: list[str]) -> list[str]:
    """argv without the options that write files (log, results, saved failures)."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        name = a.split("=", 1)[0]
        if name in DROPPED_OPTIONS:
            i += 1 if "=" in a else 2
            continue
        out.append(a)
        i += 1
    return out


def _normalize(value: Any) -> Any:
    """value with directory prefixes removed from strings: paths differ between machines."""
    if isinstance(value, str):
        return re.sub(r"(?<![\w.])/(?:[^\s/=]+/)+", "", value)
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items() if k != "binary"}
    return value


def changed_options(current: dict, sweep: dict) -> list[str]:
    """Options that differ between the current config and the sweep of the entry."""
    return [k for k in COMPARED_OPTIONS if k in sweep and _normalize(current.get(k)) != _normalize(sweep.get(k))]


class Target:
    """One manifest entry, resolved to finetune options."""

    def __init__(self, entry: dict, config: dict):
        self.entry = entry
        filters = article.Filters(
            [entry["suite"]], [entry["experiment"]], [entry["bench"]], [entry["size"]],
            [entry["schedule"]] if entry["schedule"] else [],
        )
        try:
            runs = article.expand(config, filters, dict(os.environ), "loadbalance")
        except article.ConfigError as e:
            raise LBError(str(e)) from e
        runs = [r for r in runs if r.bench == entry["bench"] and r.schedule == entry["schedule"]]
        if len(runs) != 1:
            raise LBError(f"{len(runs)} runs of the config match the entry")
        self.run = runs[0]
        missing = [str(p) for p in self.run.sources + self.run.input_files if not p.exists()]
        if missing:
            raise LBError(f"missing files: {', '.join(missing)}")
        self.options = FTOptions()
        try:
            self.options.parse(strip_options(self.run.argv[2:]))
        except SystemExit as e:
            raise LBError("finetune rejected the options of the run (see the log above)") from e
        names = [p.name for p in self.options.parameters]
        if set(names) != set(entry["params"]):
            raise LBError(f"parameters of the config ({names}) differ from the entry ({list(entry['params'])})")
        self.params = tuple(FTParamInstance(n, int(entry["params"][n])) for n in names)
        self.is_bench = bench_filter(self.run.sources[0])

    def changed_options(self) -> list[str]:
        """Options that changed since the sweep of the entry."""
        try:
            sweep = json.loads((ROOT / self.entry["source"]).read_text(encoding="utf-8")).get("options") or {}
        except (OSError, ValueError):
            return []
        return changed_options(options_dict(self.options), sweep)

    def env(self, overrides: Optional[dict[str, Optional[str]]] = None) -> dict[str, str]:
        """Environment of a run: the run's env file on top of ours, then overrides (None unsets)."""
        env = {**os.environ, **self.options.env}
        for k, v in (overrides or {}).items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        return env


def build(target: Target, transform, flags: list[str], outdir: Path, name: str):
    """Build the entry with transform before compilation; keeps the instrumented source."""
    ftrun = build_ftrun(target.options, target.params, flags, pre_compile=[transform])
    record: dict[str, Any] = {"build_commands": [[step, argv] for step, argv in ftrun.build_commands]}
    if transform.output is not None and transform.output.exists():
        shutil.copy2(transform.output, outdir / f"{name}.c")
        record["source"] = f"{name}.c"
    if ftrun.build_error:
        ftrun.cleanup()
        raise LBError(transform.error or ftrun.build_error)
    return ftrun, record


def execute(cmd: list[str], cwd: Optional[Path], env: dict[str, str], timeout: float) -> dict:
    """Run cmd; returns exit code, stdout, stderr, wall time and kernel time."""
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                              timeout=timeout or None, check=False)
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "error": f"timeout ({timeout} s)", "stdout": "", "stderr": ""}
    kernel, reason = parse_kernel_time(proc.stdout)
    out = {"exit_code": proc.returncode, "wall_time": time.monotonic() - start, "kernel_time": kernel,
           "stdout": proc.stdout, "stderr": proc.stderr}
    if proc.returncode != 0:
        out["error"] = f"exit code {proc.returncode}"
    elif reason:
        out["error"] = reason
    return out


def lb_report(stderr: str) -> Optional[dict]:
    """The [loadbalance-json] line of a run."""
    for line in stderr.splitlines():
        if line.startswith(LB_JSON):
            return json.loads(line[len(LB_JSON):])
    return None


def median_of(records: list[dict]) -> dict:
    """Median of every numeric field over records."""
    keys = dict.fromkeys(k for r in records for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    return {k: statistics.median([r[k] for r in records if k in r]) for k in keys}


# ---------------------------------------------------------------- variants


def variant_lb(target: Target, args: argparse.Namespace, outdir: Path, time_only: bool) -> dict:
    """volume / time: instrument_omp.awk + loadbalance.h, nrun runs, median."""
    name = "time" if time_only else "volume"
    nrun = args.nrun_time if time_only else args.nrun_volume
    flags = ["-DPESTO_LOADBALANCE"] + (["-DPESTO_LB_TIME_ONLY"] if time_only else [])
    transform = StepAwkLoadBalance(target.is_bench, AWK_SCRIPT, awk=args.awk)
    ftrun, record = build(target, transform, flags, outdir, name)
    runs: list[dict] = []
    try:
        with open(outdir / f"{name}.stderr", "w", encoding="utf-8") as log:
            for k in range(nrun):
                r = execute(ftrun.command, ftrun.workdir, target.env(), args.timeout)
                log.write(f"=== run {k}\n{r['stderr']}")
                report = lb_report(r["stderr"])
                if r.get("error") or report is None:
                    raise LBError(f"run {k}: {r.get('error') or 'no [loadbalance-json] line'}")
                runs.append(report | {"kernel_time": r["kernel_time"]})
    finally:
        ftrun.cleanup()
    if time_only:  # one list per record: that of the run with the median kernel time
        lists = [(r["kernel_time"] or 0.0, r.pop("thread_time")) for r in runs]
        record["thread_time"] = sorted(lists, key=lambda x: x[0])[(len(lists) - 1) // 2][1]
    record["runs"] = runs
    record["median"] = median_of(runs)
    best = target.entry.get("trimmed_mean")
    kt = record["median"].get("kernel_time")
    if best and kt:
        record["overhead"] = kt / best
    return record


def likwid_paths(args: argparse.Namespace) -> tuple[str, Path]:
    """(likwid-perfctr, install prefix)."""
    perfctr = shutil.which(args.likwid_perfctr)
    if not perfctr:
        raise LBError(f"{args.likwid_perfctr} not found")
    prefix = Path(os.environ.get("LIKWID_PREFIX") or Path(perfctr).resolve().parent.parent)
    return perfctr, prefix


def likwid_cpus(target: Target, args: argparse.Namespace) -> str:
    """CPUs given to likwid-perfctr -C: one per OpenMP thread, physical cores first."""
    if args.likwid_cpus:
        return args.likwid_cpus
    n = int(target.env().get("OMP_NUM_THREADS") or os.cpu_count() or 1)
    return f"N:0-{n - 1}"


def variant_likwid(target: Target, args: argparse.Namespace, outdir: Path, regions: bool) -> dict:
    """likwid-kernel / likwid-regions: one run per group under likwid-perfctr -m."""
    name = "likwid-regions" if regions else "likwid-kernel"
    perfctr, prefix = likwid_paths(args)
    lib = prefix / "lib"
    flags = ["-DLIKWID_PERFMON", f"-I{prefix / 'include'}", f"-L{lib}", f"-Wl,-rpath,{lib}", "-llikwid"]
    transform = StepLikwid(target.is_bench, kernel=not regions, regions=regions)
    ftrun, record = build(target, transform, flags, outdir, name)
    record["regions"] = transform.regions
    record["cpus"] = likwid_cpus(target, args)
    record["groups"] = {}
    groups = args.groups or DEFAULT_GROUPS.get(target.entry["suite"], ["CLOCK"])
    try:
        for group in groups:
            # likwid-perfctr -C pins the threads: OpenMP must not rebind them
            overrides: dict[str, Optional[str]] = {"OMP_PLACES": None, "OMP_PROC_BIND": None}
            passive = group == "CLOCK" and not regions
            if passive:  # idle threads sleep at the barriers instead of burning cycles
                overrides |= {"OMP_WAIT_POLICY": "passive", "GOMP_SPINCOUNT": "0"}
            csv_path = outdir / f"{name}_{group}.csv"
            cmd = [perfctr, "-C", record["cpus"], "-g", group, "-m", "-o", str(csv_path), *ftrun.command]
            r = execute(cmd, ftrun.workdir, target.env(overrides), args.timeout)
            (outdir / f"{name}_{group}.stderr").write_text(r["stderr"], encoding="utf-8")
            g: dict[str, Any] = {"passive_wait": passive, "kernel_time": r.get("kernel_time"), "csv": csv_path.name}
            if r.get("error") or not csv_path.exists():
                g["error"] = r.get("error") or "no CSV output"
            else:
                parsed = likwid_csv.parse(csv_path.read_text(encoding="utf-8", errors="replace"))
                g["regions"] = {}
                for rname, reg in parsed.items():
                    s = likwid_csv.summarize(reg)
                    for ev in s["events"].values():
                        ev.pop("per_cpu", None)  # kept in the CSV
                    g["regions"][rname] = s
            record["groups"][group] = g
    finally:
        ftrun.cleanup()
    errors = [f"{k}: {g['error']}" for k, g in record["groups"].items() if "error" in g]
    if errors and len(errors) == len(groups):
        record["error"] = "; ".join(errors)
    return record


VARIANT_FUNCS: dict[str, Callable[[Target, argparse.Namespace, Path], dict]] = {
    "volume": lambda t, a, o: variant_lb(t, a, o, time_only=False),
    "time": lambda t, a, o: variant_lb(t, a, o, time_only=True),
    "likwid-kernel": lambda t, a, o: variant_likwid(t, a, o, regions=False),
    "likwid-regions": lambda t, a, o: variant_likwid(t, a, o, regions=True),
}


def entry_dir(out: Path, date: str, entry: dict) -> Path:
    """results/loadbalance/<date>/<suite>/<size>/<experiment>/<bench>[_<schedule>]."""
    return out / date / entry["suite"] / entry["size"] / entry["experiment"] / stem_of(entry["bench"], entry["schedule"])


def _selected_entry(e: dict, args: argparse.Namespace) -> bool:
    benches = {b.rstrip("/").split("/")[-1] for b in args.bench}
    return not (
        (args.suite and e["suite"] not in args.suite)
        or (args.experiment and e["experiment"] not in args.experiment)
        or (benches and e["bench"] not in benches)
        or (args.size and e["size"] not in args.size)
        or (args.schedule and e["schedule"] not in args.schedule)
    )


def is_done(variant: str, record: Optional[dict]) -> bool:
    """--skip-done: True if the record is complete. The first `time` records have no thread_time."""
    return bool(record) and "error" not in record and (variant != "time" or "thread_time" in record)


def evaluate(entry: dict, config: dict, args: argparse.Namespace) -> dict:
    """Run the selected variants of one entry; returns its summary (also written to disk)."""
    outdir = entry_dir(args.out, args.date, entry)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "summary.json"
    summary: dict[str, Any] = {"entry": entry, "variants": {}}
    if args.skip_done and path.exists():
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
        summary["entry"] = entry

    def save() -> None:
        path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    try:
        target = Target(entry, config)
    except LBError as e:
        summary["error"] = str(e)
        save()
        return summary
    summary.pop("error", None)
    summary["changed_options"] = target.changed_options()
    if summary["changed_options"]:
        logger.warning("  options changed since the sweep: %s", ", ".join(summary["changed_options"]))
    for variant in args.variants:
        if args.skip_done and is_done(variant, summary["variants"].get(variant)):
            continue
        logger.info("  %s", variant)
        started = time.monotonic()
        try:
            record = VARIANT_FUNCS[variant](target, args, outdir)
        except LBError as e:
            record = {"error": str(e)}
        record["duration"] = round(time.monotonic() - started, 1)
        if "error" in record:
            logger.warning("  %s: %s", variant, record["error"])
        summary["variants"][variant] = record
        save()
    return summary


def cmd_run(args: argparse.Namespace, config: dict) -> int:
    """Evaluate every selected manifest entry."""
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: cannot read the manifest {args.manifest}: {e} (run 'best' first)", file=sys.stderr)
        return 2
    entries = [e for e in manifest.get("entries", []) if _selected_entry(e, args)]
    if not entries:
        print("No entry selected.", file=sys.stderr)
        return 2
    if not AWK_SCRIPT.exists() and {"volume", "time"} & set(args.variants):
        print(f"error: {AWK_SCRIPT} not found (scripts/fetch_deps.sh)", file=sys.stderr)
        return 2
    failed = 0
    for k, e in enumerate(entries, 1):
        sched = f" [{e['schedule']}]" if e["schedule"] else ""
        params = ",".join(f"{n}={v}" for n, v in e["params"].items())
        logger.info("[%d/%d] %s %s %s%s (%s)", k, len(entries), e["experiment"], e["size"], e["bench"], sched, params)
        try:
            s = evaluate(e, config, args)
        except KeyboardInterrupt:
            logger.warning("interrupted")
            return 130
        if "error" in s or any("error" in v for v in s["variants"].values()):
            failed += 1
            if "error" in s:
                logger.warning("  %s", s["error"])
    logger.info("%d entries, %d with errors; results in %s", len(entries), failed, args.out / args.date)
    return 1 if failed else 0


# ---------------------------------------------------------------- report


def _get(d: Any, *path: str) -> Any:
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _likwid(group: str, field_: str, region: str = "kernel") -> Callable[[dict], Any]:
    return lambda s: _get(s, "variants", "likwid-kernel", "groups", group, "regions", region, field_)


def _worst_region(s: dict) -> Optional[float]:
    regs = _get(s, "variants", "likwid-regions", "groups", "CLOCK", "regions") or {}
    vals = [r.get("runtime_balance") for r in regs.values() if r.get("runtime_balance") is not None]
    return min(vals) if vals else None


def _team(s: dict) -> Optional[str]:
    m = _get(s, "variants", "volume", "median") or _get(s, "variants", "time", "median") or {}
    if "team_min" not in m:
        return None
    return f"{int(m['team_min'])}..{int(m['team_max'])}"


METRICS: dict[str, tuple[str, Callable[[dict], Any]]] = {
    "best_time": ("best time", lambda s: _get(s, "entry", "trimmed_mean")),
    "balance_volume": ("volume avg/max", lambda s: _get(s, "variants", "volume", "median", "balance_volume")),
    "util64_volume": ("volume util64", lambda s: _get(s, "variants", "volume", "median", "util64_volume")),
    "balance_time": ("time avg/max", lambda s: _get(s, "variants", "time", "median", "balance_time")),
    "util64_time": ("time util64", lambda s: _get(s, "variants", "time", "median", "util64_time")),
    "team": ("team", _team),
    "regions": ("regions", lambda s: _get(s, "variants", "volume", "median", "regions")),
    "uncounted": ("uncounted", lambda s: _get(s, "variants", "volume", "median", "uncounted")),
    "total_points": ("total points", lambda s: _get(s, "variants", "volume", "median", "total_points")),
    "overhead": ("time overhead", lambda s: _get(s, "variants", "time", "overhead")),
    "busy": ("likwid busy", _likwid("CLOCK", "busy_balance")),
    "flops": ("likwid flops", _likwid("FLOPS_DP", "flops_balance")),
    "mem_bw": ("likwid MB/s", _likwid("MEM", "mem_bw_sum")),
    "worst_region": ("worst nest", _worst_region),
}
INTEGER_COLUMNS = {"team", "regions", "uncounted", "total_points"}  # no decimals
DEFAULT_COLUMNS = ["balance_volume", "balance_time", "util64_time", "team", "busy", "flops", "worst_region", "overhead"]


# column -> (best value: "MAX", "MIN" or None when no value is better, measured by, meaning)
METRIC_HELP: dict[str, tuple[Optional[str], str, str]] = {
    "best_time": ("MIN", "article sweep", "Kernel time in seconds of the best configuration, without "
                  "instrumentation (trimmed mean of its repeated runs)."),
    "balance_volume": ("MAX", "volume", "Balance of the work: iterations executed per thread, average over the "
                       "team / maximum, summed over the parallel regions. 1 is perfect; 0.5 means that the "
                       "busiest thread does twice the average."),
    "util64_volume": ("MAX", "volume", "Same as volume avg/max, but over every available thread instead of the "
                      "team of the region: lower when a region runs on fewer threads and leaves cores idle."),
    "balance_time": ("MAX", "time", "Balance of the busy time per thread, average over the team / maximum, summed "
                     "over the parallel regions. Unlike the volume, it includes the effects of locality, NUMA "
                     "and frequency."),
    "util64_time": ("MAX", "time", "Same as time avg/max, but over every available thread instead of the team of "
                    "the region."),
    "team": (None, "volume", "Smallest..largest number of threads used by the parallel regions."),
    "regions": (None, "volume", "Number of parallel regions executed."),
    "uncounted": (None, "volume", "Parallel regions with time but no counted iteration. Must be 0: otherwise the "
                  "volume indicators of this version are wrong."),
    "total_points": (None, "volume", "Iterations counted over all threads. Can differ between Pesto and Pluto when "
                     "one fuses statements that the other distributes."),
    "overhead": (None, "time", "Kernel time of the instrumented build / best time: how much the measurement disturbs "
                 "the run. Near 1, the time indicators are reliable; it does not rank the versions."),
    "busy": ("MAX", "likwid-kernel, CLOCK", "Unhalted cycles per core, average / maximum, over the whole kernel "
             "(sequential parts included) and every core. Waiting threads sleep, so they do not count as busy."),
    "flops": ("MAX", "likwid-kernel, FLOPS_DP", "Double-precision operations per core, average / maximum: balance of "
              "the useful floating-point work."),
    "mem_bw": (None, "likwid-kernel, MEM", "Memory bandwidth in MB/s, all sockets. Helps to explain a time imbalance "
               "that the volume does not show; higher is not better by itself."),
    "worst_region": ("MAX", "likwid-regions, CLOCK", "Least balanced parallel loop nest: smallest average / maximum of "
                     "the per-core run time over the nests. A very short nest can dominate it."),
}


def metrics_sheet(columns: list[str], pivot: bool):
    """The sheet that explains the indicators of the file, its colors and its notes."""
    def head(*texts: str) -> list:
        return [ods.Cell(t, style="header") for t in texts]

    def line(*texts: str) -> list:
        return [ods.Cell(t, style="wrap") for t in texts]

    best = {"MAX": "highest", "MIN": "lowest", None: "not ranked"}
    rows = [head("Metric", "Best value", "Measured by", "Meaning")]
    for col in dict.fromkeys(["best_time"] * (not pivot) + columns):
        direction, source, meaning = METRIC_HELP[col]
        rows.append(line(METRICS[col][0], best[direction], source, meaning))
    if pivot:
        rows += [[], head("Color", "", "", "Meaning"), [
            ods.Cell("best", style="best"), *line("", "", "Best version of the benchmark for this metric. Several "
                     "versions are green when they are equal at the displayed precision. No color when the metric is "
                     "not ranked or only one version was measured."),
        ]]
    rows += [
        [], head("Comparison", "", "", "How to read it"),
        line("Pesto / Pluto static", "", "", "The balance that each tiling builds by itself: the comparison to use to "
             "judge the tilings."),
        line("Pluto static / dynamic, guided", "", "", "What the OpenMP runtime recovers from the initial imbalance."),
        line("Pesto / Pluto dynamic, guided", "", "", "Mixes both effects: no conclusion on the tilings alone."),
        line("Balance / best time", "", "", "A better balance is not always a faster run: vectorization, locality and "
             "tile sizes also count, and each version uses its own best tile sizes."),
        [], head("Note", "", "", "Meaning"),
        line("uncounted regions", "", "", "The instrumentation missed a loop: ignore the volume indicators."),
        line("total points differ between variants", "", "", "The versions do not count the same number of iterations: "
             "compare their volume indicators with care."),
        line("options changed", "", "", "Built with other options than those of the run that gave the best time."),
    ]
    return ods.Sheet("Metrics", rows, widths=[5.5, 2.8, 5.0, 18.0])


def scan_summaries(out: Path, dates: list[str]) -> list[dict]:
    """Latest summary of every entry under out/<date>/."""
    found: dict[tuple, tuple[str, dict]] = {}
    for path in sorted(out.glob("*/*/*/*/*/summary.json")):
        date = path.relative_to(out).parts[0]
        if dates and date not in dates:
            continue
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        e = s.get("entry") or {}
        key = (e.get("suite"), e.get("size"), e.get("experiment"), e.get("bench"), e.get("schedule"))
        if key not in found or date >= found[key][0]:
            found[key] = (date, s | {"date": date})
    return [s for _, s in found.values()]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}" if value < 1e4 else f"{value:.4g}"
    return str(value)


def report_rows(summaries: list[dict], columns: list[str], order) -> list[tuple[tuple, list[Any], str]]:
    """(sort key, values, notes) per summary."""
    points: dict[tuple, set] = {}
    for s in summaries:
        e = s["entry"]
        tp = METRICS["total_points"][1](s)
        if tp:
            points.setdefault((e["suite"], e["size"], e["bench"]), set()).add(int(tp))
    rows = []
    for s in summaries:
        e = s["entry"]
        key = (e["suite"], e["size"], e["experiment"], e["bench"], e["schedule"])
        notes = []
        if s.get("error"):
            notes.append(s["error"])
        notes += [f"{v}: {r['error']}" for v, r in (s.get("variants") or {}).items() if "error" in r]
        if (METRICS["uncounted"][1](s) or 0) > 0:
            notes.append("uncounted regions")
        if len(points.get((e["suite"], e["size"], e["bench"]), ())) > 1:
            notes.append("total points differ between variants")
        if s.get("changed_options"):
            notes.append("options changed: " + ",".join(s["changed_options"]))
        values = [e["experiment"], e["schedule"] or "", ",".join(str(v) for v in e["params"].values()),
                  e.get("trimmed_mean")] + [METRICS[c][1](s) for c in columns]
        rows.append((order.entry(key), [e["suite"], e["size"], e["bench"]] + values, "; ".join(notes)))
    rows.sort(key=lambda r: r[0])
    return rows


def version_label(suite: str, experiment: str, schedule: Optional[str]) -> str:
    """Short name of a version of a benchmark: "pesto-hybrid", "pluto static"."""
    return experiment.removeprefix(f"{suite}-") + (f" {schedule}" if schedule else "")


@dataclass
class Comparison:
    """The versions of every benchmark of one suite and size, side by side."""

    suite: str
    size: str
    versions: list[str]
    # (bench, {version: {column: value}}, notes); a version that was not measured is absent
    benches: list[tuple[str, dict[str, dict[str, Any]], str]]


def compare_versions(summaries: list[dict], columns: list[str], order) -> list[Comparison]:
    """One Comparison per suite and size, everything in config order."""
    groups: dict[tuple, list[tuple[tuple, list[Any], str]]] = {}
    for row in report_rows(summaries, columns, order):
        groups.setdefault(tuple(row[1][:2]), []).append(row)
    out = []
    for (suite, size), rows in groups.items():
        versions: list[str] = []
        benches: dict[str, dict[str, dict[str, Any]]] = {}
        notes: dict[str, dict[str, list[str]]] = {}  # bench -> note -> versions
        # by experiment then schedule, whatever the benchmarks each version covers
        for _, values, note in sorted(rows, key=lambda r: (r[0][2], r[0][4])):
            bench, experiment, schedule = values[2:5]
            version = version_label(suite, experiment, schedule)
            if version not in versions:
                versions.append(version)
            benches.setdefault(bench, {})[version] = dict(zip(columns, values[-len(columns):]))
            for n in note.split("; ") if note else []:
                notes.setdefault(bench, {}).setdefault(n, []).append(version)
        out.append(Comparison(suite, size, versions, [
            (b, benches[b], "; ".join(
                n if len(vs) == len(benches[b]) else f"{n} ({', '.join(vs)})"
                for n, vs in notes.get(b, {}).items()))
            for b in sorted(benches, key=lambda b: order("bench", b))
        ]))
    return out


def _fmt_metric(column: str, value: Any) -> str:
    return results.fmt_time(value) if column == "best_time" else _fmt(value)


def pivot_tables(comparisons: list[Comparison], columns: list[str]) -> list:
    """Per suite and size: one table per indicator (benchmarks x versions), then the notes."""
    tables = []
    for c in comparisons:
        for col in columns:
            tables.append(results.Table(f"{c.suite} {c.size}, {METRICS[col][0]}", ["bench"] + c.versions, [
                [bench] + [_fmt_metric(col, cells[v][col]) if v in cells else "-" for v in c.versions]
                for bench, cells, _ in c.benches
            ]))
        noted = [[bench, notes] for bench, _, notes in c.benches if notes]
        if noted:
            tables.append(results.Table(f"{c.suite} {c.size}, notes", ["bench", "notes"], noted))
    return tables


def pivot_csv_table(comparisons: list[Comparison], columns: list[str]):
    """A single table, one row per benchmark and indicator: CSV has no table titles."""
    versions = list(dict.fromkeys(v for c in comparisons for v in c.versions))
    return results.Table("", ["suite", "size", "bench", "indicator"] + versions + ["notes"], [
        [c.suite, c.size, bench, METRICS[col][0]]
        + [_fmt_metric(col, cells[v][col]) if v in cells else "" for v in versions] + [notes]
        for c in comparisons for bench, cells, notes in c.benches for col in columns
    ])


def pivot_sheets(comparisons: list[Comparison], columns: list[str]) -> list:
    """One sheet per suite and size: a row per benchmark, the versions grouped by indicator."""
    sheets = []
    for c in comparisons:
        top, sub = [ods.Cell(style="header")], [ods.Cell("bench", style="header")]
        for col in columns:
            top.append(ods.Cell(METRICS[col][0], span=len(c.versions), style="header"))
            sub += [ods.Cell(v, style="header") for v in c.versions]
        top.append(ods.Cell(style="header"))
        sub.append(ods.Cell("notes", style="header"))
        rows = [top, sub]
        n = len(c.versions)
        highlights = {
            f"m{i}": ods.Highlight(col=1 + i * n, ncols=n, row=len(rows), best=METRIC_HELP[col][0],
                                   decimals=6 if col == "best_time" else 3)
            for i, col in enumerate(columns) if col not in INTEGER_COLUMNS
        }
        for bench, cells, notes in c.benches:
            rows.append([ods.Cell(bench)]
                        + [ods.Cell(cells.get(v, {}).get(col), style=f"m{i}" if f"m{i}" in highlights else None)
                           for i, col in enumerate(columns) for v in c.versions]
                        + [ods.Cell(notes or None)])
        sheets.append(ods.Sheet(ods.sheet_name(f"{c.suite} {c.size}"), rows, highlights))
    return sheets


# ---------------------------------------------------------------- speedup


OVERHEAD_RANGE = (0.8, 1.25)  # instrumented / article time of a run that reproduces the article
LIKWID_SLOWDOWN = 2.0  # LIKWID / instrumented time above which the counters are not those of the kernel


@dataclass
class Speedup:
    """Speedup of a Pesto version over a Pluto one: instrumented = busy x balance x outside."""

    suite: str
    size: str
    bench: str
    pesto: str
    pluto: str
    article: Optional[float]
    instrumented: Optional[float] = None
    busy: Optional[float] = None
    balance: Optional[float] = None
    outside: Optional[float] = None
    notes: str = ""


SPEEDUP_COLUMNS = {
    "article": "Pluto / Pesto best time of the article sweeps, without instrumentation.",
    "instrumented": "Pluto / Pesto kernel time of the time variant. Equal to busy x balance x outside.",
    "busy": "Pluto / Pesto time spent working, summed over the threads. Above 1, the code of Pesto is cheaper to "
            "run (locality, vectorization, memory placement), whatever its balance.",
    "balance": "Pluto / Pesto time of the busiest thread of each region, for the same total work. Above 1, Pesto is "
               "better balanced (it also counts the cores that a region leaves idle).",
    "outside": "Pluto / Pesto share of the time spent outside the work of the parallel regions (sequential code, "
               "starting the threads, barriers).",
}


def _likwid_slowdown(s: dict, kernel_time: float) -> float:
    groups = _get(s, "variants", "likwid-kernel", "groups") or {}
    return max((g.get("kernel_time") or 0.0 for g in groups.values()), default=0.0) / kernel_time


def speedup_of(pesto: dict, pluto: dict) -> Speedup:
    """The speedup of one Pesto summary over one Pluto summary, and its factors."""
    e = pesto["entry"]
    versions = [(version_label(e["suite"], s["entry"]["experiment"], s["entry"]["schedule"]), s)
                for s in (pesto, pluto)]
    best = [s["entry"].get("trimmed_mean") for _, s in versions]
    out = Speedup(e["suite"], e["size"], e["bench"], versions[0][0], versions[1][0],
                  best[1] / best[0] if all(best) else None)
    times = [_get(s, "variants", "time", "median") or {} for _, s in versions]
    fields = ("kernel_time", "time_total", "time_max_sum")
    missing = [v for (v, _), t in zip(versions, times) if not all(t.get(f) for f in fields)]
    if missing:
        out.notes = f"no time variant: {', '.join(missing)}"
        return out
    out.instrumented, out.busy, longest = (times[1][f] / times[0][f] for f in fields)
    out.balance = longest / out.busy
    out.outside = out.instrumented / longest
    changed, slow = [], []
    for (version, s), t in zip(versions, times):
        overhead = _get(s, "variants", "time", "overhead")
        if overhead and not OVERHEAD_RANGE[0] <= overhead <= OVERHEAD_RANGE[1]:
            changed.append(f"{version} x{overhead:.2f}")
        slowdown = _likwid_slowdown(s, t["kernel_time"])
        if slowdown > LIKWID_SLOWDOWN:
            slow.append(f"{version} x{slowdown:.1f}")
    notes = [("not comparable with the article", changed), ("LIKWID unreliable", slow)]
    out.notes = "; ".join(f"{text}: {', '.join(vs)}" for text, vs in notes if vs)
    return out


def speedup_rows(summaries: list[dict], order) -> list[Speedup]:
    """Every Pesto version against every Pluto schedule of the same benchmark, in config order."""
    def key(s: dict) -> tuple:
        e = s["entry"]
        return order.entry((e["suite"], e["size"], e["experiment"], e["bench"], e["schedule"]))

    groups: dict[tuple, dict[str, list[dict]]] = {}
    for s in sorted(summaries, key=lambda s: (*key(s)[:2], key(s)[3], key(s)[2], key(s)[4])):
        e = s["entry"]
        groups.setdefault((e["suite"], e["size"], e["bench"]), {}).setdefault(e["tool"], []).append(s)
    return [speedup_of(pesto, pluto) for g in groups.values()
            for pesto in g.get("pesto", []) for pluto in g.get("pluto", [])]


def report_speedup(rows: list[Speedup], args: argparse.Namespace) -> int:
    """Print or write the speedup view."""
    header = ["suite", "size", "bench", "pesto", "pluto", *SPEEDUP_COLUMNS, "notes"]
    if args.format == "ods":
        explained = [[ods.Cell(t, style="header") for t in ("Column", "Meaning")]]
        explained += [[ods.Cell(t, style="wrap") for t in item] for item in SPEEDUP_COLUMNS.items()]
        ods.write_ods(args.output, [
            ods.Sheet("Speedup", [[ods.Cell(h, style="header") for h in header]]
                      + [[ods.Cell(getattr(r, h) or None) for h in header] for r in rows]),
            ods.Sheet("Metrics", explained, widths=[4.0, 20.0]),
        ])
        print(f"{args.output}: {len(rows)} rows")
        return 0

    def text(value: Any) -> str:
        return "" if value is None else value if isinstance(value, str) else f"{value:.2f}"

    print(results.render([results.Table("", header, [[text(getattr(r, h)) for h in header] for r in rows])],
                         args.format))
    return 0


def cmd_report(args: argparse.Namespace, config: dict) -> int:
    """Print or write the indicators."""
    pivot = args.view == "pivot"
    columns = args.columns or (["best_time"] if pivot else []) + DEFAULT_COLUMNS
    unknown = [c for c in columns if c not in METRICS]
    if unknown:
        print(f"error: unknown column(s) {unknown}; known: {', '.join(METRICS)}", file=sys.stderr)
        return 2
    summaries = [s for s in scan_summaries(args.out, args.date_filter) if _selected_entry(s["entry"], args)]
    if not summaries:
        print("No result found.", file=sys.stderr)
        return 2
    if args.format == "ods":
        if args.output is None:
            print("error: --format ods needs -o FILE", file=sys.stderr)
            return 2
        if args.output.exists() and not args.force:
            print(f"error: {args.output} exists (--force to overwrite)", file=sys.stderr)
            return 2
    order = results.Order(config)
    if args.view == "speedup":
        return report_speedup(speedup_rows(summaries, order), args)
    rows = report_rows(summaries, columns, order)
    comparisons = compare_versions(summaries, columns, order) if pivot else []
    header = ["suite", "size", "bench", "experiment", "schedule", "params", "best time"] + \
        [METRICS[c][0] for c in columns] + ["notes"]
    if args.format == "ods":
        if pivot:
            ods.write_ods(args.output, pivot_sheets(comparisons, columns) + [metrics_sheet(columns, pivot)])
            print(f"{args.output}: {sum(len(c.benches) for c in comparisons)} rows")
            return 0
        sheets: dict[str, Any] = {}
        for _, values, notes in rows:
            name = ods.sheet_name(f"{values[0]} {values[1]}")
            sheet = sheets.setdefault(name, ods.Sheet(name, [[ods.Cell(h, style="header") for h in header]]))
            sheet.rows.append([ods.Cell(v) for v in values] + [ods.Cell(notes or None)])
        ods.write_ods(args.output, [*sheets.values(), metrics_sheet(columns, pivot)])
        print(f"{args.output}: {len(rows)} rows")
        return 0
    if pivot:
        tables = [pivot_csv_table(comparisons, columns)] if args.format == "csv" else pivot_tables(comparisons, columns)
        print(results.render(tables, args.format))
        return 0
    table = results.Table("", header, [[_fmt(v) for v in values] + [notes] for _, values, notes in rows])
    print(results.render([table], args.format))
    return 0


# ---------------------------------------------------------------- main


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-c", "--config", type=Path, default=article.DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="results root (default results/loadbalance)")
    ap.add_argument("--manifest", type=Path, default=None, help="default: <out>/best.json")
    sub = ap.add_subparsers(dest="command", required=True)

    def filters(p: argparse.ArgumentParser) -> None:
        p.add_argument("-s", "--suite", action="append", default=[])
        p.add_argument("-e", "--experiment", action="append", default=[])
        p.add_argument("-b", "--bench", action="append", default=[], help="name or path")
        p.add_argument("-z", "--size", action="append", default=[])
        p.add_argument("--schedule", action="append", default=[], help='e.g. "guided, 4"')

    p = sub.add_parser("best", help="write the manifest of the best re-measured configurations")
    filters(p)
    p.add_argument("--results-dir", type=Path, default=None, help="article results (default from the config)")
    p.add_argument("--date", dest="date_filter", action="append", default=[], help="only this date directory")
    p.add_argument("--since")
    p.add_argument("--until")
    p.add_argument("--include-interrupted", action="store_true",
                   help="also consider interrupted runs (their perf records are still checked)")
    p.add_argument("-l", "--list", action="store_true", help="print the selection, write nothing")

    p = sub.add_parser("run", help="instrument, build and measure the manifest entries")
    filters(p)
    p.add_argument("--variants", type=lambda s: s.split(","), default=list(VARIANTS),
                   help=f"comma-separated, default {','.join(VARIANTS)}")
    p.add_argument("--groups", type=lambda s: s.split(","), default=None,
                   help="LIKWID groups (default: CLOCK,FLOPS_DP,MEM; CLOCK,MEM for npdp)")
    p.add_argument("--nrun-volume", type=int, default=3)
    p.add_argument("--nrun-time", type=int, default=5)
    p.add_argument("--timeout", type=float, default=600, help="seconds per run, 0 for none")
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--skip-done", action="store_true", help="keep the variants already measured for --date")
    p.add_argument("--likwid-perfctr", default="likwid-perfctr")
    p.add_argument("--likwid-cpus", default=None, help="likwid-perfctr -C list (default N:0-<OMP_NUM_THREADS-1>)")
    p.add_argument("--awk", default="awk")

    p = sub.add_parser("report", help="print the indicators")
    filters(p)
    p.add_argument("--date", dest="date_filter", action="append", default=[], help="only this date directory")
    p.add_argument("--columns", type=lambda s: s.split(","), default=None,
                   help=f"default {','.join(DEFAULT_COLUMNS)} (after best_time with --view pivot); "
                   f"known: {','.join(METRICS)}")
    p.add_argument("--view", choices=("long", "pivot", "speedup"), default="long",
                   help="long (default): one row per run; pivot: the versions of a benchmark (experiment, "
                   "schedule) side by side, one table per indicator; speedup: Pesto over each Pluto schedule, split "
                   "into cheaper work, better balance and time outside the regions (ignores --columns)")
    p.add_argument("-f", "--format", choices=("table", "markdown", "csv", "ods"), default="table")
    p.add_argument("-o", "--output", type=Path, default=None)
    p.add_argument("--force", action="store_true")

    args = ap.parse_args(argv)
    args.out = args.out.absolute()  # LIKWID runs in the build directory and writes its CSV here
    if args.manifest is None:
        args.manifest = args.out / "best.json"
    if args.command == "run":
        bad = [v for v in args.variants if v not in VARIANTS]
        if bad:
            ap.error(f"unknown variant(s) {bad}; known: {', '.join(VARIANTS)}")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("finetune").setLevel(logging.WARNING)
    try:
        config = article.load_config(args.config)
    except (article.ConfigError, OSError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return {"best": cmd_best, "run": cmd_run, "report": cmd_report}[args.command](args, config)


if __name__ == "__main__":
    sys.exit(main())
