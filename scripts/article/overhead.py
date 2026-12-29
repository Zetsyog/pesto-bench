#!/usr/bin/env python3
"""Cost of the Trahrhe functions in the best Pesto configuration of every article run.

    scripts/article/overhead.py run -b syr2k -z xl            # measure
    scripts/article/overhead.py run --skip-done
    scripts/article/overhead.py run --exact -z xl             # dichotomy and exact forms
    scripts/article/overhead.py report --format csv

`run` rebuilds the best re-measured configuration of each run (as loadbalance.py does) twice:
as finetune builds it (plain), and with every call to a Trahrhe or Ehrhart function or to
max_cut_volume timed (tools/overhead/overhead.h). Both are executed in turn, --nrun times.

--exact compares the two forms of the Trahrhe functions on full algebraic tiling, with the
same tile sizes, and checks that their outputs match.

See doc/Overhead.md.
"""

import argparse
import datetime
import importlib.util
import json
import logging
import statistics
import subprocess
import sys
import time
import tomllib

from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

# pylint: disable=wrong-import-position
from finetune.compare import compare_dumps  # noqa: E402
from finetune.experiment import build_ftrun  # noqa: E402
from overhead.instrument import StepOverhead  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "article_loadbalance", Path(__file__).resolve().parent / "loadbalance.py"
)
lb = importlib.util.module_from_spec(_spec)
sys.modules["article_loadbalance"] = lb  # needed by its dataclasses
_spec.loader.exec_module(lb)
results = lb.results
article = lb.article
LBError = lb.LBError

DEFAULT_OUT = ROOT / "results" / "overhead"
OVH_JSON = "[overhead-json] "
# the experiments of the article figures; --exact works on full algebraic tiling
EXPERIMENTS = ("polybench-pesto-hybrid", "polybench-pesto-tpz", "npdp-pesto")
EXACT_EXPERIMENT = "polybench-pesto-atiling"
EXACT_BENCHES = ("syr2k", "syrk", "atax", "bicg")
EXACT_SUFFIX = (".pesto.c", ".pesto-exact.c")
EXACT_CONFIG = "configuration_files/polybench/default-atiling-exact.json"

logger = logging.getLogger("overhead")


# ---------------------------------------------------------------- measure


def parse_report(stderr: str) -> Optional[dict]:
    """The [overhead-json] line of a run."""
    for line in stderr.splitlines():
        if line.startswith(OVH_JSON):
            return json.loads(line[len(OVH_JSON):])
    return None


def summarize(report: dict) -> dict:
    """Calls and seconds spent in them, without the cost of the timer."""
    timer, hz = report["timer_cycles"], report["tsc_hz"]
    # a call shorter than the noise of the timer can give a negative sum
    times = [max(0.0, cycles - calls * timer) / hz for cycles, calls in report["threads"]]
    calls = sum(c for _, c in report["threads"])
    return {
        "calls": calls,
        "threads": len(times),
        "sum_time": sum(times),
        "max_time": max(times, default=0.0),
        "ns_per_call": 1e9 * sum(times) / calls if calls else 0.0,
        "timer_ns": 1e9 * timer / hz,
    }


def indicators(plain_time: float, ovh_time: float, m: dict) -> dict:
    """Cost relative to the kernel time of the plain build."""
    return {
        "plain_time": plain_time,
        "instrumented_time": ovh_time,
        "share_sum": m["sum_time"] / (m["threads"] * plain_time),
        "share_max": m["max_time"] / plain_time,
        "slowdown": ovh_time / plain_time,
    }


def build_plain(target, extra_flags: list[str]):
    """The binary of finetune, plus extra_flags."""
    ftrun = build_ftrun(target.options, target.params, extra_flags)
    if ftrun.build_error:
        ftrun.cleanup()
        raise LBError(ftrun.build_error)
    return ftrun


def measure(target, args: argparse.Namespace, outdir: Path, name: str) -> dict:
    """Run the plain and the instrumented builds in turn; medians of the indicators."""
    transform = StepOverhead(target.is_bench)
    ovh, record = lb.build(target, transform, [], outdir, name)
    record |= {"wrapped_calls": transform.wrapped, "unwrapped_calls": transform.left}
    try:
        plain = build_plain(target, [])
    except LBError:
        ovh.cleanup()
        raise
    runs, plain_times = [], []
    try:
        for k in range(args.nrun):
            p = lb.execute(plain.command, plain.workdir, target.env(), args.timeout)
            if p.get("error"):
                raise LBError(f"plain run {k}: {p['error']}")
            o = lb.execute(ovh.command, ovh.workdir, target.env(), args.timeout)
            report = parse_report(o["stderr"])
            if o.get("error") or report is None:
                raise LBError(f"instrumented run {k}: {o.get('error') or 'no [overhead-json] line'}")
            plain_times.append(p["kernel_time"])
            runs.append(summarize(report) | {"kernel_time": o["kernel_time"], "raw": report})
    finally:
        plain.cleanup()
        ovh.cleanup()
    median = lb.median_of(runs)
    median |= indicators(statistics.median(plain_times), median["kernel_time"], median)
    return record | {"plain_times": plain_times, "runs": runs, "median": median}


def dump_output(target, args: argparse.Namespace, path: Path) -> None:
    """Write the arrays computed by the plain build to path (they are printed on stderr)."""
    flags = target.options.output_dump_extra_flags
    if not flags:
        raise LBError("the run has no output dump flags: cannot compare the outputs")
    ftrun = build_plain(target, flags)
    try:
        with open(path, "w", encoding="utf-8") as err:
            proc = subprocess.run(ftrun.command, cwd=ftrun.workdir, env=target.env(), stderr=err,
                                  stdout=subprocess.DEVNULL, timeout=args.timeout or None, check=False)
        if proc.returncode != 0:
            raise LBError(f"dump run: exit code {proc.returncode}")
    except subprocess.TimeoutExpired as e:
        raise LBError(f"dump run: timeout ({args.timeout} s)") from e
    finally:
        ftrun.cleanup()


def exact_target(entry: dict, config: dict):
    """The target of entry, with the source generated with the exact Trahrhe form."""
    target = lb.Target(entry, config)
    old, new = EXACT_SUFFIX
    source = next((s for s in target.options.sources if s.name.endswith(old)), None)
    if source is None:
        raise LBError(f"no {old} source: --exact needs full algebraic tiling")
    exact = source.with_name(source.name.removesuffix(old) + new)
    if not exact.exists():
        raise LBError(f"{exact} not found: generate it with scripts/polybench/gen_pesto.sh "
                      f"{EXACT_CONFIG} pesto-exact {source.name.removesuffix(old)}.c")
    target.options.sources = [exact if s == source else s for s in target.options.sources]
    return target


def compare_forms(targets: dict[str, Any], args: argparse.Namespace, outdir: Path) -> dict:
    """Compare the outputs of the dichotomy and exact forms."""
    dumps = {form: outdir / f"{form}.dump" for form in targets}
    try:
        for form, target in targets.items():
            dump_output(target, args, dumps[form])
        opts = targets["dichotomy"].options
        res = compare_dumps(dumps["dichotomy"], dumps["exact"], opts.output_compare_rtol, opts.output_compare_atol)
        return {"equal": res.equal and res.n_values > 0, "summary": res.summary()}
    finally:
        for path in dumps.values():
            path.unlink(missing_ok=True)


def forms_of(args: argparse.Namespace) -> tuple[str, ...]:
    """Records of a summary: the form(s) of the Trahrhe functions that were measured."""
    return ("dichotomy", "exact") if args.exact else ("best",)


def is_done(summary: dict, args: argparse.Namespace) -> bool:
    """--skip-done: every form was measured, and the outputs were compared."""
    return ("error" not in summary and all(f in summary.get("forms", {}) for f in forms_of(args))
            and (not args.exact or "output" in summary))


def evaluate(entry: dict, config: dict, args: argparse.Namespace) -> dict:
    """Measure one entry; returns its summary (also written to disk)."""
    outdir = lb.entry_dir(args.out, args.date, entry)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "summary.json"
    if args.skip_done and path.exists():
        try:
            done = json.loads(path.read_text(encoding="utf-8"))
            if is_done(done, args) and done["entry"]["params"] == entry["params"]:
                logger.info("  already done")
                return done
        except (ValueError, KeyError):
            pass
    summary: dict[str, Any] = {"entry": entry, "nrun": args.nrun, "forms": {}}
    started = time.monotonic()
    try:
        target = lb.Target(entry, config)
        summary["changed_options"] = target.changed_options()
        if summary["changed_options"]:
            logger.warning("  options changed since the sweep: %s", ", ".join(summary["changed_options"]))
        targets = {"dichotomy": target, "exact": exact_target(entry, config)} if args.exact else {"best": target}
        for form, t in targets.items():
            summary["forms"][form] = measure(t, args, outdir, form)
        if args.exact:
            summary["output"] = compare_forms(targets, args, outdir)
            if not summary["output"]["equal"]:
                raise LBError(f"outputs differ: {summary['output']['summary']}")
    except LBError as e:
        summary["error"] = str(e)
        logger.warning("  %s", e)
    summary["duration"] = round(time.monotonic() - started, 1)
    path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def select_defaults(args: argparse.Namespace) -> None:
    """Without -e / -b: the experiments of the article, or the examples of --exact."""
    if args.exact:
        args.experiment = args.experiment or [EXACT_EXPERIMENT]
        args.bench = args.bench or list(EXACT_BENCHES)
    else:
        args.experiment = args.experiment or list(EXPERIMENTS)


def cmd_run(args: argparse.Namespace, config: dict) -> int:
    """Measure the best configuration of every selected run."""
    select_defaults(args)
    entries, skipped = lb.best_entries(config, args)
    entries = [e for e in entries if e["tool"] == "pesto"]
    for s in skipped:
        logger.warning("skipped: %s %s %s: %s", s["experiment"], s["size"], s["bench"], s["reason"])
    if not entries:
        print("No entry selected: no re-measured Pesto result matches the filters.", file=sys.stderr)
        return 2
    failed = 0
    for k, e in enumerate(entries, 1):
        params = ",".join(f"{n}={v}" for n, v in e["params"].items())
        logger.info("[%d/%d] %s %s %s (%s)", k, len(entries), e["experiment"], e["size"], e["bench"], params)
        try:
            failed += "error" in evaluate(e, config, args)
        except KeyboardInterrupt:
            logger.warning("interrupted")
            return 130
    logger.info("%d entries, %d with errors; results in %s", len(entries), failed, args.out / args.date)
    return 1 if failed else 0


# ---------------------------------------------------------------- report

HEADER = ["suite", "size", "bench", "experiment", "form", "calls", "ns/call", "sum %", "max %",
          "plain time", "slowdown", "notes"]


def report_rows(summaries: list[dict], order) -> list[list[str]]:
    """One row per measured form, in the order of the config."""
    rows = []
    for s in sorted(summaries, key=lambda s: order.entry(tuple(
            s["entry"][k] for k in ("suite", "size", "experiment", "bench", "schedule")))):
        e = s["entry"]
        notes = [s["error"]] if s.get("error") else []
        if s.get("changed_options"):
            notes.append("options changed: " + ",".join(s["changed_options"]))
        for form, rec in (s.get("forms") or {"": None}).items():
            values, extra = [""] * 6, list(notes)
            if rec:
                m = rec["median"]
                values = [str(int(m["calls"])), f"{m['ns_per_call']:.1f}", f"{100 * m['share_sum']:.4f}",
                          f"{100 * m['share_max']:.4f}", f"{m['plain_time']:.6f}", f"{m['slowdown']:.3f}"]
                if rec.get("unwrapped_calls"):
                    extra.append(f"{rec['unwrapped_calls']} calls not measured")
            rows.append([e["suite"], e["size"], e["bench"], e["experiment"], form, *values, "; ".join(extra)])
    return rows


def cmd_report(args: argparse.Namespace, config: dict) -> int:
    """Print the latest summary of every entry."""
    # pylint: disable-next=protected-access
    summaries = [s for s in lb.scan_summaries(args.out, args.date_filter) if lb._selected_entry(s["entry"], args)]
    if not summaries:
        print("No result found.", file=sys.stderr)
        return 2
    print(results.render([results.Table("", HEADER, report_rows(summaries, results.Order(config)))], args.format))
    return 0


# ---------------------------------------------------------------- main


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    ap.add_argument("-c", "--config", type=Path, default=article.DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="results root (default results/overhead)")
    sub = ap.add_subparsers(dest="command", required=True)

    def filters(p: argparse.ArgumentParser) -> None:
        p.add_argument("-s", "--suite", action="append", default=[])
        p.add_argument("-e", "--experiment", action="append", default=[])
        p.add_argument("-b", "--bench", action="append", default=[], help="name or path")
        p.add_argument("-z", "--size", action="append", default=[])

    p = sub.add_parser("run", help="build and measure the best Pesto configurations")
    filters(p)
    p.add_argument("--exact", action="store_true",
                   help=f"compare the dichotomy and exact forms on {EXACT_EXPERIMENT} "
                   f"(default benchmarks: {', '.join(EXACT_BENCHES)})")
    p.add_argument("--nrun", type=int, default=5)
    p.add_argument("--timeout", type=float, default=600, help="seconds per run, 0 for none")
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--skip-done", action="store_true", help="keep the entries already measured for --date")
    p.add_argument("--results-dir", type=Path, default=None, help="article results (default from the config)")
    p.add_argument("--since", default=results.ARTICLE_SINCE, help="ignore older results (default %(default)s)")

    p = sub.add_parser("report", help="print the indicators")
    filters(p)
    p.add_argument("--date", dest="date_filter", action="append", default=[], help="only this date directory")
    p.add_argument("-f", "--format", choices=("table", "markdown", "csv"), default="table")

    args = ap.parse_args(argv)
    args.schedule = []  # Pesto runs have none
    if args.command == "run":
        args.include_interrupted = False
        if args.nrun < 1:
            ap.error("--nrun must be at least 1")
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
    return {"run": cmd_run, "report": cmd_report}[args.command](args, config)


if __name__ == "__main__":
    sys.exit(main())
