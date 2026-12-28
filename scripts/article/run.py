#!/usr/bin/env python3
"""Run the article experiments described in experiments/article.toml.

By default every experiment runs on every benchmark at every dataset size.
Filters select a subset, e.g. to rerun one experiment for one benchmark:

    scripts/article/run.py                                   # everything
    scripts/article/run.py -e polybench-pluto -b gemm -z xl2
    scripts/article/run.py -s npdp -b mcm --dry-run
    scripts/article/run.py --list
    scripts/article/run.py -e npdp-pesto -b nw -- --top-n 5  # extra finetune options

See doc/Experiments.md. scripts/article/results.py shows the best results over every date.
"""

import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "experiments" / "article.toml"
FINETUNE = ROOT / "tools" / "finetune"
GEN_MAXCUT = ROOT / "pesto" / "utilities" / "gen_maxcut.py"
GEN_INPUT_FILES = "scripts/polybench/gen_input_files.sh"

# keys allowed in every settings layer, by merge rule
APPEND_KEYS = {"flags", "pluto_flags_extra", "extra_args"}
MERGE_KEYS = {"params", "maxcut_params"}
REPLACE_KEYS = {
    "timeout",
    "sweep_timeout_ratio",
    "sweep_timeout_min",
    "sweep_order",
    "source",
    "schedules",
    "perf_nrun",
    "perf_nmedianrun",
    "gen_maxcut",
    "pluto_flags",
    "pluto_vec_pragma",
    "env",
    "cflags",
}
LAYER_KEYS = APPEND_KEYS | MERGE_KEYS | REPLACE_KEYS
DEFAULTS_KEYS = LAYER_KEYS | {"results_dir", "failures_dir"}
SUITE_KEYS = LAYER_KEYS | {
    "root",
    "bench_dir",
    "extra_sources",
    "include_dirs",
    "dump_flags",
    "pluto_schedules",
    "non_3d",
    "small",
    "sizes",
    "bench",
}
SIZE_KEYS = LAYER_KEYS | {"N", "N_small"}
EXPERIMENT_KEYS = LAYER_KEYS | {"suite", "tool", "benchmarks", "params_3d", "bench"}
TOOLS = ("pesto", "pluto")

PLACEHOLDER = re.compile(r"\{(bench|path|size|N|datasets|root)\}")
ENV_VAR = re.compile(r"\$\{?(\w+)\}?")
INPUT_FILE_FLAG = "-DREAD_FROM_INPUT_FILE="


class ConfigError(Exception):
    """Invalid configuration, filter or environment."""


@dataclass
class Filters:
    """Selection of runs; empty lists select everything."""

    suites: list[str] = field(default_factory=list)
    experiments: list[str] = field(default_factory=list)
    benches: list[str] = field(default_factory=list)
    sizes: list[str] = field(default_factory=list)
    schedules: list[str] = field(default_factory=list)


@dataclass
class Run:
    """One finetune invocation."""

    experiment: str
    suite: str
    tool: str
    size: str
    bench: str
    path: str
    schedule: Optional[str]
    argv: list[str]
    log: Path
    json: Path
    sources: list[Path]  # must exist: benchmark source and baseline
    input_files: list[Path]  # READ_FROM_INPUT_FILE files, must exist
    settings: dict[str, Any]

    @property
    def name(self) -> str:
        """Human-readable name of the run."""
        sched = f" [{self.schedule}]" if self.schedule else ""
        return f"{self.experiment} {self.size} {self.bench}{sched}"


# ---------------------------------------------------------------- config


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate the TOML configuration."""
    with open(path, "rb") as f:
        config = tomllib.load(f)
    validate(config)
    return config


def _check_keys(table: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(unknown)}")


def validate(config: dict[str, Any]) -> None:
    """Raise ConfigError on unknown keys or missing references."""
    _check_keys(config, {"defaults", "suite", "experiment"}, "top level")
    _check_keys(config.get("defaults", {}), DEFAULTS_KEYS, "[defaults]")
    suites = config.get("suite", {})
    for sname, suite in suites.items():
        _check_keys(suite, SUITE_KEYS, f"[suite.{sname}]")
        if not suite.get("sizes"):
            raise ConfigError(f"[suite.{sname}]: no sizes")
        for zname, size in suite["sizes"].items():
            _check_keys(size, SIZE_KEYS, f"[suite.{sname}.sizes.{zname}]")
        for bname, bench in suite.get("bench", {}).items():
            _check_keys(bench, LAYER_KEYS, f"[suite.{sname}.bench.{bname}]")
    for ename, exp in config.get("experiment", {}).items():
        where = f"[experiment.{ename}]"
        _check_keys(exp, EXPERIMENT_KEYS, where)
        if exp.get("suite") not in suites:
            raise ConfigError(f"{where}: unknown suite {exp.get('suite')!r}")
        if exp.get("tool") not in TOOLS:
            raise ConfigError(f"{where}: tool must be one of {', '.join(TOOLS)}")
        if not exp.get("benchmarks"):
            raise ConfigError(f"{where}: no benchmarks")
        names = {_basename(p) for p in exp["benchmarks"]}
        for bname, bench in exp.get("bench", {}).items():
            _check_keys(bench, LAYER_KEYS, f"{where[:-1]}.bench.{bname}]")
            if bname not in names:
                raise ConfigError(f"{where}: bench.{bname} is not in its benchmarks")


# ---------------------------------------------------------------- settings


def _basename(path: str) -> str:
    return path.rstrip("/").split("/")[-1]


def per_size(value: Any, sizes: list[str], size: str) -> Any:
    """value, or its entry for size if value is a {size: value} table."""
    if isinstance(value, dict) and value and set(value) <= set(sizes):
        return value.get(size)
    return value


def _split(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return shlex.split(str(value))


def merge_layers(layers: list[dict], sizes: list[str], size: str) -> dict[str, Any]:
    """Merge settings layers (lowest priority first) for one size."""
    out: dict[str, Any] = {k: [] for k in APPEND_KEYS} | {k: {} for k in MERGE_KEYS}
    for layer in layers:
        for key, raw in layer.items():
            if key not in LAYER_KEYS:
                continue
            value = per_size(raw, sizes, size)
            if value is None:
                continue
            if key in APPEND_KEYS:
                out[key].extend(_split(value))
            elif key in MERGE_KEYS:
                for name, item in value.items():
                    item = per_size(item, sizes, size)
                    if item is None:
                        continue
                    if item == "":
                        out[key].pop(name, None)
                    else:
                        out[key][name] = str(item)
            else:
                out[key] = value
    return out


def substitute(text: str, values: dict[str, str]) -> str:
    """Replace the {bench} {path} {size} {N} {datasets} {root} placeholders.
    Other braces (e.g. the parameter list "{64,96,128}") are left alone."""
    return PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def expand_env(text: str, env: dict[str, str]) -> str:
    """Replace $NAME / ${NAME}; ConfigError if NAME is not set."""

    def var(m: re.Match) -> str:
        name = m.group(1)
        if not env.get(name):
            raise ConfigError(f"${name} is not set: run 'source sourceme' first")
        return env[name]

    return ENV_VAR.sub(var, text)


def schedule_slug(schedule: str) -> str:
    """File-name form of an OpenMP schedule: 'guided, 4' -> 'guided_4'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", schedule).strip("_")


# ---------------------------------------------------------------- expansion


def _known(config: dict) -> dict[str, list[str]]:
    exps = config.get("experiment", {})
    suites = config.get("suite", {})
    benches: set[str] = set()
    for exp in exps.values():
        for p in exp["benchmarks"]:
            benches.update({p, _basename(p)})
    schedules: set[str] = set()
    for suite in suites.values():
        schedules.update(suite.get("pluto_schedules", []))
    return {
        "suite": sorted(suites),
        "experiment": sorted(exps),
        "bench": sorted(benches),
        "size": sorted({z for s in suites.values() for z in s["sizes"]}),
        "schedule": sorted(schedules),
    }


def check_filters(config: dict, filters: Filters) -> None:
    """ConfigError if a filter names something that is not in the config."""
    known = _known(config)
    for kind, values in (
        ("suite", filters.suites),
        ("experiment", filters.experiments),
        ("bench", filters.benches),
        ("size", filters.sizes),
    ):
        unknown = [v for v in values if v not in known[kind]]
        if unknown:
            valid = known[kind]
            if kind == "bench":  # paths are accepted too, but list the names
                valid = sorted({_basename(b) for b in valid})
            raise ConfigError(
                f"unknown {kind} {', '.join(unknown)}; valid: {', '.join(valid)}"
            )


def expand(  # pylint: disable=too-many-locals
    config: dict[str, Any],
    filters: Filters,
    env: dict[str, str],
    date: str,
    passthrough: Optional[list[str]] = None,
) -> list[Run]:
    """All the runs selected by filters, in config order."""
    check_filters(config, filters)
    defaults = config.get("defaults", {})
    datasets = env.get("PB_DATASET_DIR") or str(ROOT / "dataset")
    results_root = ROOT / defaults.get("results_dir", "results/article") / date
    failures_root = ROOT / defaults.get("failures_dir", "failure/article") / date
    runs: list[Run] = []

    for ename, exp in config.get("experiment", {}).items():
        sname = exp["suite"]
        suite = config["suite"][sname]
        if filters.suites and sname not in filters.suites:
            continue
        if filters.experiments and ename not in filters.experiments:
            continue
        sizes = list(suite["sizes"])
        for size in sizes:
            if filters.sizes and size not in filters.sizes:
                continue
            for path in exp["benchmarks"]:
                bench = _basename(path)
                if filters.benches and not {bench, path} & set(filters.benches):
                    continue
                runs.extend(
                    _runs_of(
                        config, ename, path, size, filters, env, datasets,
                        results_root, failures_root, passthrough or [],
                    )
                )
    return runs


def _runs_of(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    config: dict[str, Any],
    ename: str,
    path: str,
    size: str,
    filters: Filters,
    env: dict[str, str],
    datasets: str,
    results_root: Path,
    failures_root: Path,
    passthrough: list[str],
) -> list[Run]:
    exp = config["experiment"][ename]
    sname = exp["suite"]
    suite = config["suite"][sname]
    sizes = list(suite["sizes"])
    bench = _basename(path)
    tool = exp["tool"]
    size_table = suite["sizes"][size]

    layers = [
        config.get("defaults", {}),
        suite,
        size_table,
        suite.get("bench", {}).get(bench, {}),
        exp,
    ]
    if exp.get("params_3d") and bench not in suite.get("non_3d", []):
        layers.append({"params": exp["params_3d"]})
    layers.append(exp.get("bench", {}).get(bench, {}))
    s = merge_layers(layers, sizes, size)

    n_value = size_table.get("N_small" if bench in suite.get("small", []) else "N")
    root = expand_env(str(suite.get("root", "")), env)
    values = {
        "bench": bench,
        "path": path,
        "size": size,
        "N": "" if n_value is None else str(n_value),
        "datasets": datasets,
        "root": root,
    }

    def sub(text: Any) -> str:
        return substitute(str(text), values)

    bench_dir = Path(sub(suite.get("bench_dir", "{root}/{path}")))
    extra_sources = [sub(x) for x in suite.get("extra_sources", [])]
    source = bench_dir / sub(s.get("source", "{bench}.c"))
    baseline = bench_dir / f"{bench}.c"
    flags = [sub(f) for f in s["flags"]]
    input_files = [Path(f[len(INPUT_FILE_FLAG) :]) for f in flags if f.startswith(INPUT_FILE_FLAG)]
    # settings as shown by --list -v: placeholders substituted
    s = s | {
        "flags": flags,
        "params": {k: sub(v) for k, v in s["params"].items()},
        "pluto_flags_extra": [sub(f) for f in s["pluto_flags_extra"]],
        "extra_args": [sub(a) for a in s["extra_args"]],
    }

    if "schedules" in s:
        schedules: list[Optional[str]] = list(s["schedules"])
    elif tool == "pluto":
        schedules = list(suite.get("pluto_schedules", [])) or [None]
    else:
        schedules = [None]

    runs = []
    for schedule in schedules:
        if filters.schedules and schedule not in filters.schedules:
            continue
        stem = bench + (f"_{schedule_slug(schedule)}" if schedule else "")
        out_dir = results_root / sname / size / ename
        log, json_path = out_dir / f"{stem}.log", out_dir / f"{stem}.json"
        failures = failures_root / sname / size / ename

        argv = [sys.executable, str(FINETUNE), *extra_sources, str(source)]
        for inc in suite.get("include_dirs", []):
            argv += ["-I", sub(inc)]
        argv += [
            "--log-file", str(log),
            "-o", str(json_path),
            "--compiler-bin", env.get("CC") or "gcc",
        ]
        if s.get("cflags"):
            argv.append(f"--compiler-cflags={sub(s['cflags'])}")
        if flags:
            argv.append(f"--compiler-extra-flags={' '.join(flags)}")
        argv += ["--output-dump-baseline", *extra_sources, str(baseline)]
        if suite.get("dump_flags"):
            argv.append(f"--output-dump-flags={suite['dump_flags']}")
        argv += ["--save-incorrect", str(failures)]
        if s.get("env"):
            argv += ["--env", str(ROOT / sub(s["env"]))]
        for key, option in (
            ("timeout", "--timeout"),
            ("sweep_timeout_ratio", "--sweep-timeout-ratio"),
            ("sweep_timeout_min", "--sweep-timeout-min"),
            ("sweep_order", "--sweep-order"),
            ("perf_nrun", "--perf-nrun"),
            ("perf_nmedianrun", "--perf-nmedianrun"),
        ):
            if s.get(key) is not None:
                argv += [option, str(s[key])]
        if tool == "pluto":
            pluto_bin = env.get("PLUTO_BIN")
            if not pluto_bin:
                raise ConfigError("$PLUTO_BIN is not set: run 'source sourceme' first")
            pluto_flags = _split(sub(s.get("pluto_flags", ""))) + [sub(f) for f in s["pluto_flags_extra"]]
            argv += ["--pluto", pluto_bin]
            if pluto_flags:
                argv.append(f"--pluto-flags={' '.join(pluto_flags)}")
            if s.get("pluto_vec_pragma"):
                argv.append(f"--pluto-custom-vec-pragma={s['pluto_vec_pragma']}")
        if schedule:
            argv += ["--force-omp-schedule", schedule]
        if s.get("gen_maxcut"):
            argv += ["--gen-maxcut", str(GEN_MAXCUT), "--maxcut-instantiate"]
            for name, value in s["maxcut_params"].items():
                argv += ["--maxcut-param", f"{name}={sub(value)}"]
        for name, expr in s["params"].items():
            argv += ["--param", name, sub(expr)]
        argv += [sub(a) for a in s["extra_args"]]
        argv += passthrough

        runs.append(
            Run(
                experiment=ename,
                suite=sname,
                tool=tool,
                size=size,
                bench=bench,
                path=path,
                schedule=schedule,
                argv=argv,
                log=log,
                json=json_path,
                sources=[source, baseline] + [Path(x) for x in extra_sources],
                input_files=input_files,
                settings=s,
            )
        )
    return runs


# ---------------------------------------------------------------- running


@dataclass
class Outcome:
    """Result of one run, for the summary."""

    run: Run
    status: str  # ok, failed, skipped, done, no-correct, interrupted
    detail: str = ""


def _best_correct(json_path: Path) -> tuple[Optional[dict], bool]:
    """(best_correct entry, interrupted) of a finetune JSON result."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, False
    return data.get("best_correct"), bool(data.get("interrupted"))


def _describe_best(best: Optional[dict]) -> str:
    if not best:
        return ""
    params = " ".join(f"{k}={v}" for k, v in best["params"].items())
    return f"{params}  {best['trimmed_mean']:.6f} s"


def run_all(runs: list[Run], dry_run: bool = False, skip_done: bool = False) -> list[Outcome]:
    """Run (or print) every run in order; never stops on a failed run."""
    outcomes: list[Outcome] = []
    total = len(runs)
    for i, run in enumerate(runs, 1):
        print(f"[{i}/{total}] {run.name}", flush=True)
        missing_src = [p for p in run.sources if not p.is_file()]
        missing_in = [p for p in run.input_files if not p.is_file()]
        if dry_run:
            print("  " + shlex.join(run.argv))
            for p in missing_src:
                print(f"  (missing source {p})")
            for p in missing_in:
                print(f"  (missing input file {p})")
            continue
        if missing_src:
            msg = f"missing source {missing_src[0]}"
            print(f"  skipped: {msg}")
            outcomes.append(Outcome(run, "skipped", msg))
            continue
        if missing_in:
            msg = f"missing input file {missing_in[0]} (see {GEN_INPUT_FILES})"
            print(f"  failed: {msg}")
            outcomes.append(Outcome(run, "failed", msg))
            continue
        if skip_done and run.json.is_file():
            best, interrupted = _best_correct(run.json)
            if not interrupted:
                print(f"  already done: {run.json}")
                outcomes.append(Outcome(run, "done", _describe_best(best)))
                continue

        run.log.parent.mkdir(parents=True, exist_ok=True)
        print("  " + shlex.join(run.argv), flush=True)
        try:
            rc = subprocess.run(run.argv, cwd=ROOT, check=False).returncode
        except KeyboardInterrupt:
            outcomes.append(Outcome(run, "interrupted"))
            print("Interrupted: stopping the batch.")
            break
        if rc == 130:
            outcomes.append(Outcome(run, "interrupted"))
            print("Interrupted: stopping the batch.")
            break
        if rc != 0:
            outcomes.append(Outcome(run, "failed", f"finetune exit code {rc}"))
            continue
        best, _ = _best_correct(run.json)
        if best is None:
            outcomes.append(Outcome(run, "no-correct", "no configuration matched the baseline"))
        else:
            outcomes.append(Outcome(run, "ok", _describe_best(best)))
    return outcomes


def print_summary(outcomes: list[Outcome]) -> None:
    """One line per run: status, name, best correct configuration or error."""
    if not outcomes:
        return
    width = max(len(o.run.name) for o in outcomes)
    print("\nSummary:")
    for o in outcomes:
        print(f"  {o.status:<11} {o.run.name:<{width}}  {o.detail}")
    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    print("  " + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())))


def print_list(config: dict, runs: list[Run], verbose: bool) -> None:
    """The selected experiments; with verbose, every run and its settings."""
    by_exp: dict[str, list[Run]] = {}
    for run in runs:
        by_exp.setdefault(run.experiment, []).append(run)
    for ename, exp_runs in by_exp.items():
        exp = config["experiment"][ename]
        sizes = sorted({r.size for r in exp_runs})
        benches = list(dict.fromkeys(r.bench for r in exp_runs))
        schedules = [s for s in dict.fromkeys(r.schedule for r in exp_runs) if s]
        print(f"{ename}  ({exp['suite']}, {exp['tool']})  {len(exp_runs)} runs")
        print(f"  sizes:      {' '.join(sizes)}")
        print(f"  benchmarks: {' '.join(benches)}")
        if schedules:
            print(f"  schedules:  {' | '.join(schedules)}")
        if verbose:
            for run in exp_runs:
                s = run.settings
                params = " ".join(f"{k}={v}" for k, v in s["params"].items())
                print(f"    {run.size:<4} {run.bench:<12} {run.schedule or '':<10} "
                      f"timeout={s.get('timeout')} {params}")
                print(f"         flags: {' '.join(s['flags'])}")
                if s["pluto_flags_extra"] or s["extra_args"]:
                    print(f"         extra: {' '.join(s['pluto_flags_extra'] + s['extra_args'])}")
    print(f"{len(runs)} runs")


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Command line; arguments after '--' are passed to every finetune run."""
    passthrough: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(
        description="Run the article experiments (default: all of them).",
        epilog="Arguments after '--' are passed to every finetune run.",
    )
    ap.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("-s", "--suite", action="append", default=[], help="polybench, npdp")
    ap.add_argument("-e", "--experiment", action="append", default=[])
    ap.add_argument("-b", "--bench", action="append", default=[],
                    help="benchmark name or path (gemm, linear-algebra/blas/gemm)")
    ap.add_argument("-z", "--size", action="append", default=[])
    ap.add_argument("--schedule", action="append", default=[], help='e.g. "guided, 4"')
    ap.add_argument("--date", default=datetime.date.today().isoformat(),
                    help="date part of the output directories (default: today)")
    ap.add_argument("-l", "--list", action="store_true", help="list the selected runs")
    ap.add_argument("-v", "--verbose", action="store_true", help="with --list: settings of each run")
    ap.add_argument("-n", "--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip runs whose JSON result already exists for --date")
    return ap.parse_args(argv), passthrough


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point."""
    args, passthrough = parse_args(sys.argv[1:] if argv is None else argv)
    filters = Filters(args.suite, args.experiment, args.bench, args.size, args.schedule)
    try:
        config = load_config(args.config)
        runs = expand(config, filters, dict(os.environ), args.date, passthrough)
    except (ConfigError, OSError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not runs:
        print("No run selected.", file=sys.stderr)
        return 2
    if args.list:
        print_list(config, runs, args.verbose)
        return 0
    outcomes = run_all(runs, dry_run=args.dry_run, skip_done=args.skip_done)
    if args.dry_run:
        print(f"{len(runs)} runs")
        return 0
    print_summary(outcomes)
    bad = {"failed", "no-correct", "interrupted"}
    return 1 if any(o.status in bad for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
