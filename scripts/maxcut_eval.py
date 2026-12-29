#!/usr/bin/env python3
"""max_cut_volume() of Trahrhe against gen_maxcut.py, on the best trapezoidal configurations.

    scripts/maxcut_eval.py gen                   # <bench>.tpz-trahrhe.c, next to <bench>.tpz.c
    scripts/maxcut_eval.py run -b cholesky -z xl # measure both forms
    scripts/maxcut_eval.py report --format csv

gen_maxcut.py writes a header for one DIV0 and one problem size (script form, the one of the
sweeps); Trahrhe writes one header for all of them (trahrhe form). Both forms are built with the
best parameters found by the sweep, which is not run again. See doc/Maxcut.md.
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
import tempfile
import time
import tomllib

from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# pylint: disable=wrong-import-position
from finetune.compare import compare_dumps  # noqa: E402
from finetune.maxcut import MaxcutDomainError, domain_params, probe_macro_values  # noqa: E402
from overhead.instrument import MAXCUT_CALL, StepOverhead, _closing  # noqa: E402

_spec = importlib.util.spec_from_file_location("article_overhead", ROOT / "scripts" / "article" / "overhead.py")
ovh = importlib.util.module_from_spec(_spec)
sys.modules["article_overhead"] = ovh
_spec.loader.exec_module(ovh)
lb = ovh.lb
results = ovh.results
article = ovh.article
LBError = lb.LBError

DEFAULT_OUT = ROOT / "results" / "maxcut"
CONFIG_DIR = ROOT / "configuration_files" / "polybench"
EXPERIMENT = "polybench-pesto-tpz"
FORMS = ("script", "trahrhe")
SWEEP_SUFFIX = ".tpz.c"
SUFFIX = ".tpz-trahrhe"
# Pesto config of each benchmark (doc/GenPolybench.md)
CONFIGS = {
    "stencils/fdtd-2d": "default-tpz.json",
    "stencils/heat-3d": "default-tpz.json",
    "stencils/jacobi-1d": "default-tpz.json",
    "stencils/jacobi-2d": "default-tpz.json",
    "stencils/seidel-2d": "seidel-2d-tpz.json",
    "linear-algebra/blas/symm": "symm.json",
    "linear-algebra/solvers/cholesky": "cholesky.json",
    "linear-algebra/solvers/lu": "lu.json",
    "linear-algebra/solvers/trisolv": "trisolv.json",
    "medley/nussinov": "nussinov.json",
}

logger = logging.getLogger("maxcut")


# ---------------------------------------------------------------- gen


def with_maxcut(config: dict, form: str) -> dict:
    """The Pesto config with the maxcut option of its trapezoidal tiling set to form."""
    passes = [p | {"maxcut": form} if p["uuid"] == "isl-tpz-tiling" else p for p in config["passes"]]
    if passes == config["passes"]:
        raise LBError("no isl-tpz-tiling pass in the config")
    return config | {"passes": passes}


def squeeze(text: str) -> str:
    """text without whitespace: line breaks depend on clang-format."""
    return re.sub(r"\s+", "", text)


def comparable_domain(domain: str) -> list[str]:
    """Constraints of a domain, without the context (those on the parameters only)."""
    m = re.fullmatch(r"\s*(\[[^\]]*\]\s*->\s*\{\s*\[([^\]]*)\])\s*:(.*)\}\s*", domain, re.S)
    if not m:
        raise LBError(f"unexpected domain syntax: {domain}")
    # isl writes products as 2t1
    iterators = re.compile(r"(?<![A-Za-z_])(?:" + "|".join(v.strip() for v in m.group(2).split(",")) + r")(?!\w)")
    return [squeeze(m.group(1)), *sorted(squeeze(c) for c in re.split(r"\sand\s", m.group(3)) if iterators.search(c))]


def documented_command(source: str) -> tuple[str, str]:
    """(domain, C expression of t) of the gen_maxcut.py command in a source of the script form."""
    domain = re.search(r'--domain\s+"([^"]*)"', source)
    t = re.search(r"--t\s+(\$\(\(.*?\)\)|\$\w+)", source)
    if not domain or not t:
        raise LBError("no gen_maxcut.py command in the source")
    return " ".join(domain.group(1).split()), t.group(1).replace("$((", "((").replace("$", "")


def maxcut_calls(source: str) -> list[str]:
    """Arguments of the max_cut_volume() calls of the code, without whitespace."""
    code = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    return [squeeze(code[m.end() : _closing(code, m.end() - 1)]) for m in MAXCUT_CALL.finditer(code)]


def derive(source: str, header: str) -> str:
    """The trahrhe form of a source of the script form: only the header and its calls change."""
    domain, t = documented_command(source)
    params = domain_params(domain)
    source = re.sub(r"/\*(?:(?!\*/).)*gen_maxcut\.py.*?\*/\n?", "", source, count=1, flags=re.S)
    source, n = re.subn(r'#include "maxcut\.h"', f'#include "{header}"', source)
    if n != 1:
        raise LBError(f"maxcut.h is included {n} times, expected 1")
    out, pos = [], 0
    for m in MAXCUT_CALL.finditer(source):
        end = _closing(source, m.end() - 1)
        args = ", ".join([*params, source[m.end() : end].strip(), t])
        out += [source[pos : m.end()], args]
        pos = end
    if not out:
        raise LBError("no call to max_cut_volume()")
    return "".join(out) + source[pos:]


def run_pesto(pesto: str, config: dict, source: Path, out: Path) -> float:
    """Generate out with Pesto; returns the time it took."""
    path = out.with_suffix(".json")
    path.write_text(json.dumps(config), encoding="utf-8")
    start = time.perf_counter()
    proc = subprocess.run([pesto, "-i", "--config", str(path), str(source), "-o", str(out)],
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out.exists():
        raise LBError(f"pesto failed:\n{proc.stdout[-2000:]}{proc.stderr[-2000:]}")
    return time.perf_counter() - start


def generate(pesto: str, bench: str, polybench: Path) -> dict:
    """Write the trahrhe form of one benchmark, from the source of the sweep."""
    name = bench.rsplit("/", 1)[-1]
    directory = polybench / bench
    swept = directory / (name + SWEEP_SUFFIX)
    if not swept.exists():
        raise LBError(f"{swept} not found (doc/GenPolybench.md)")
    text = swept.read_text(encoding="utf-8")
    config = json.loads((CONFIG_DIR / CONFIGS[bench]).read_text(encoding="utf-8"))
    header = f"{name}{SUFFIX}.maxcut.h"
    derived = derive(text, header)
    with tempfile.TemporaryDirectory(prefix="maxcut_") as tmp:
        fresh, times = {}, {}
        for form in FORMS:
            out = Path(tmp) / f"{name}.tpz-{form}.c"
            times[form] = run_pesto(pesto, with_maxcut(config, form), directory / f"{name}.c", out)
            fresh[form] = out.read_text(encoding="utf-8")
        # the header is made for the domain of today's Pesto: it must be the one of the sweep
        old, new = documented_command(text), documented_command(fresh["script"])
        if comparable_domain(old[0]) != comparable_domain(new[0]) or squeeze(old[1]) != squeeze(new[1]):
            raise LBError(f"Pesto now generates another domain: {new}, the sweep has {old}")
        # Pesto writes the slice width with its own parentheses: compare without them
        calls = [sorted({c.translate({40: None, 41: None}) for c in maxcut_calls(s)}) for s in (derived, fresh["trahrhe"])]
        if calls[0] != calls[1]:
            raise LBError(f"Pesto calls max_cut_volume with {calls[1]}, not {calls[0]}")
        shutil.copyfile(Path(tmp) / header, directory / header)
    (directory / f"{name}{SUFFIX}.c").write_text(derived, encoding="utf-8")
    return times


def cmd_gen(args: argparse.Namespace, _config: dict) -> int:
    """Write the sources of the trahrhe form."""
    pesto, polybench = os.environ.get("PESTO_BIN"), os.environ.get("POLYBENCH_DIR")
    if not pesto or not polybench:
        print("error: $PESTO_BIN or $POLYBENCH_DIR is not set: run 'source sourceme' first", file=sys.stderr)
        return 2
    wanted = {b.rstrip("/").rsplit("/", 1)[-1] for b in args.bench}
    failed = 0
    for bench in CONFIGS:
        if wanted and bench.rsplit("/", 1)[-1] not in wanted:
            continue
        try:
            times = generate(pesto, bench, Path(polybench))
            logger.info("%s: ok (pesto: %s)", bench, ", ".join(f"{f} {t:.2f} s" for f, t in times.items()))
        except LBError as e:
            failed += 1
            logger.error("%s: %s", bench, e)
    return 1 if failed else 0


# ---------------------------------------------------------------- values

DRIVER = """\
#include <stdio.h>
#define max_cut_volume script_maxcut
#include "{script}"
#undef max_cut_volume
#include "{trahrhe}"
int main(void) {{
    for (long b = 0;; b++) {{
        long exact = max_cut_volume({args});
        if (exact == 0) return 0;
        printf("%ld %ld\\n", (long)script_maxcut(b), exact);
    }}
}}
"""


def band_values(script: Path, trahrhe: Path, values: list[int], t: int, workdir: Path) -> list[tuple[int, int]]:
    """(script, trahrhe) value of max_cut_volume() for every band."""
    src, exe = workdir / "maxcut_values.c", workdir / "maxcut_values"
    args = ", ".join([*map(str, values), "b", str(t)])
    src.write_text(DRIVER.format(script=script, trahrhe=trahrhe, args=args), encoding="utf-8")
    subprocess.run([os.environ.get("CC") or "gcc", "-O2", str(src), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    return [(int(a), int(b)) for a, b in (line.split() for line in out.splitlines())]


def summarize_values(pairs: list[tuple[int, int]]) -> dict:
    """How the bound of the script compares with the exact maximum."""
    if not pairs:
        raise LBError("max_cut_volume() is 0 on the first band")
    ratios = [s / e for s, e in pairs]
    return {
        "bands": len(pairs),
        "equal": sum(s == e for s, e in pairs),
        "below": sum(s < e for s, e in pairs),
        "min_ratio": min(ratios),
        "median_ratio": statistics.median(ratios),
        "max_ratio": max(ratios),
        "pairs": pairs,
    }


def time_script(cmd: list[str], out: Path, repeat: int) -> dict:
    """Time of the gen_maxcut.py command, and whether it ran without sympy."""
    cmd = list(cmd)
    cmd[cmd.index("--out") + 1] = str(out)
    times, proc = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        times.append(time.perf_counter() - start)
    return {"seconds": statistics.median(times), "without_sympy": "sympy indisponible" in proc.stdout + proc.stderr}


def measure_values(target, ftrun, source: Path, trahrhe_header: Path) -> dict:
    """Generation time of the script header and values of both headers for the best parameters."""
    cmd = next((argv for step, argv in ftrun.build_commands if step == "gen_maxcut"), None)
    if cmd is None:
        raise LBError("the build did not run gen_maxcut.py")
    text = source.read_text(encoding="utf-8")
    names = domain_params(documented_command(text)[0])
    o = target.options
    compile_cmd = [str(o.compiler_binary), *o.compiler_cflags, "-iquote", str(source.parent), *o.compiler_extra_flags]
    with tempfile.TemporaryDirectory(prefix="maxcut_") as tmp:
        header = Path(tmp) / "maxcut.h"
        try:
            gen = time_script(cmd, header, 3)
            found = {**probe_macro_values(names, text, compile_cmd, Path(tmp)), **o.maxcut_params}
            t = int(cmd[cmd.index("--t") + 1])
            pairs = band_values(header, trahrhe_header, [found[n] for n in names], t, Path(tmp))
        except (MaxcutDomainError, KeyError, subprocess.CalledProcessError) as e:
            raise LBError(f"values of max_cut_volume: {e}") from e
    return summarize_values(pairs) | {"generation": gen, "t": t}


# ---------------------------------------------------------------- run


def swept_configurations(entry: dict) -> int:
    """Number of configurations of the sweep of entry: each generated its own maxcut.h."""
    data = json.loads((ROOT / entry["source"]).read_text(encoding="utf-8"))
    return len(data.get("sweep") or [])


def make_targets(entry: dict, config: dict) -> tuple[dict[str, Any], dict[str, Path]]:
    """Target and benchmark source of both forms."""
    targets, sources = {}, {}
    for form in FORMS:
        target = lb.Target(entry, config)
        old = next((s for s in target.options.sources if s.name.endswith(SWEEP_SUFFIX)), None)
        if old is None:
            raise LBError(f"no {SWEEP_SUFFIX} source")
        new = old
        if form == "trahrhe":
            new = old.with_name(old.name.removesuffix(SWEEP_SUFFIX) + SUFFIX + ".c")
            if not new.exists():
                raise LBError(f"{new} not found: run 'scripts/maxcut_eval.py gen'")
            header = new.with_suffix(".maxcut.h")
            if new.read_text(encoding="utf-8") != derive(old.read_text(encoding="utf-8"), header.name):
                raise LBError(f"{new} is not made from the current {old.name}: run 'gen' again")
            target.options.sources = [new if s == old else s for s in target.options.sources]
        targets[form], sources[form] = target, new
    return targets, sources


def run_once(ftrun, target, timeout: float, label: str) -> dict:
    """One run; raises LBError if it fails."""
    r = lb.execute(ftrun.command, ftrun.workdir, target.env(), timeout)
    if r.get("error"):
        raise LBError(f"{label}: {r['error']}")
    return r


def measure_times(targets: dict, builds: dict, args: argparse.Namespace) -> dict:
    """Kernel times of the plain builds. The order alternates, so that a drift hits both forms."""
    times: dict[str, list[float]] = {f: [] for f in FORMS}
    for k in range(args.nrun):
        for form in FORMS if k % 2 == 0 else reversed(FORMS):
            times[form].append(run_once(builds[form], targets[form], args.timeout, f"{form} run {k}")["kernel_time"])
    return times


def time_stats(times: list[float]) -> dict:
    """Median and interquartile range (in % of the median)."""
    median = statistics.median(times)
    q = statistics.quantiles(times, n=4) if len(times) > 1 else [median] * 3
    return {"median": median, "iqr_pct": 100 * (q[2] - q[0]) / median, "times": times}


def measure_calls(target, plain: float, args: argparse.Namespace, outdir: Path, form: str) -> dict:
    """Time spent in max_cut_volume() by the instrumented build."""
    transform = StepOverhead(target.is_bench, MAXCUT_CALL)
    ftrun, _ = lb.build(target, transform, [], outdir, form)
    runs = []
    try:
        for k in range(args.nrun_calls):
            r = run_once(ftrun, target, args.timeout, f"instrumented {form} run {k}")
            report = ovh.parse_report(r["stderr"])
            if report is None:
                raise LBError(f"instrumented {form} run {k}: no [overhead-json] line")
            runs.append(ovh.summarize(report))
    finally:
        ftrun.cleanup()
    m = lb.median_of(runs)
    return {"calls": m["calls"], "seconds": m["max_time"], "share": m["max_time"] / plain}


def compare_outputs(targets: dict, args: argparse.Namespace) -> dict:
    """Compare the arrays computed by both forms."""
    o = targets["script"].options
    with tempfile.TemporaryDirectory(prefix="maxcut_", dir=args.dump_dir) as tmp:
        dumps = {f: Path(tmp) / f"{f}.dump" for f in FORMS}
        for form in FORMS:
            ovh.dump_output(targets[form], args, dumps[form])
        res = compare_dumps(dumps["script"], dumps["trahrhe"], o.output_compare_rtol, o.output_compare_atol)
    return {"equal": res.equal and res.n_values > 0, "summary": res.summary()}


def measure(entry: dict, config: dict, args: argparse.Namespace, outdir: Path, summary: dict) -> None:
    """Fill summary with every measurement of entry."""
    targets, sources = make_targets(entry, config)
    summary["changed_options"] = targets["script"].changed_options()
    if summary["changed_options"]:
        logger.warning("  options changed since the sweep: %s", ", ".join(summary["changed_options"]))
    summary["configurations"] = swept_configurations(entry)
    builds: dict[str, Any] = {}
    try:
        for form in FORMS:
            builds[form] = ovh.build_plain(targets[form], [])
        summary["values"] = measure_values(targets["script"], builds["script"], sources["script"],
                                           sources["trahrhe"].with_suffix(".maxcut.h"))
        if summary["values"]["generation"]["without_sympy"]:
            logger.warning("  gen_maxcut.py ran without sympy: its header may be wrong")
        times = measure_times(targets, builds, args)
    finally:
        for b in builds.values():
            b.cleanup()
    summary["times"] = {f: time_stats(t) for f, t in times.items()}
    summary["calls"] = {f: measure_calls(targets[f], summary["times"][f]["median"], args, outdir, f) for f in FORMS}
    summary["output"] = compare_outputs(targets, args)
    if not summary["output"]["equal"]:
        raise LBError(f"outputs differ: {summary['output']['summary']}")


def is_done(path: Path, entry: dict) -> bool:
    """--skip-done: complete, without error, for the same parameters."""
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        return "error" not in s and "output" in s and s["entry"]["params"] == entry["params"]
    except (OSError, ValueError, KeyError):
        return False


def cmd_run(args: argparse.Namespace, config: dict) -> int:
    """Measure both forms on every selected run of the article."""
    entries, skipped = lb.best_entries(config, args)
    for s in skipped:
        logger.warning("skipped: %s %s: %s", s["size"], s["bench"], s["reason"])
    if not entries:
        print("No entry selected: no re-measured result matches the filters.", file=sys.stderr)
        return 2
    failed = 0
    for k, e in enumerate(entries, 1):
        params = ",".join(f"{n}={v}" for n, v in e["params"].items())
        logger.info("[%d/%d] %s %s (%s)", k, len(entries), e["size"], e["bench"], params)
        outdir = lb.entry_dir(args.out, args.date, e)
        path = outdir / "summary.json"
        if args.skip_done and is_done(path, e):
            logger.info("  already done")
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        summary: dict[str, Any] = {"entry": e, "nrun": args.nrun}
        try:
            measure(e, config, args, outdir, summary)
        except LBError as err:
            summary["error"] = str(err)
            failed += 1
            logger.warning("  %s", err)
        except KeyboardInterrupt:
            logger.warning("interrupted")
            return 130
        path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    logger.info("%d entries, %d with errors; results in %s", len(entries), failed, args.out / args.date)
    return 1 if failed else 0


# ---------------------------------------------------------------- report

HEADER = ["size", "bench", "params", "script time", "trahrhe time", "ratio", "IQR %", "script maxcut ms (%)",
          "trahrhe maxcut ms (%)", "script/exact", "bands below", "header gen (s)", "sweep gen (s)", "notes"]


def report_row(s: dict) -> list[str]:
    """One row of the report."""
    e = s["entry"]
    row = [e["size"], e["bench"], ",".join(str(v) for v in e["params"].values())]
    notes = [s["error"]] if s.get("error") else []
    if s.get("changed_options"):
        notes.append("options changed: " + ",".join(s["changed_options"]))
    times, calls, values = s.get("times"), s.get("calls"), s.get("values")
    if times:
        a, b = (times[f] for f in FORMS)
        row += [f"{a['median']:.6f}", f"{b['median']:.6f}", f"{b['median'] / a['median']:.3f}",
                f"{a['iqr_pct']:.1f} / {b['iqr_pct']:.1f}"]
    else:
        row += [""] * 4
    row += [f"{1e3 * calls[f]['seconds']:.3f} ({100 * calls[f]['share']:.2f})" for f in FORMS] if calls else [""] * 2
    if values:
        gen = values["generation"]
        row += [f"{values['min_ratio']:.3f}..{values['max_ratio']:.3f}", f"{values['below']}/{values['bands']}",
                f"{gen['seconds']:.2f}", f"{gen['seconds'] * s['configurations']:.0f}"]
        if gen["without_sympy"]:
            notes.append("gen_maxcut.py without sympy")
    else:
        row += [""] * 4
    return [*row, "; ".join(notes)]


def cmd_report(args: argparse.Namespace, config: dict) -> int:
    """Print the latest summary of every entry."""
    # pylint: disable-next=protected-access
    found = [s for s in lb.scan_summaries(args.out, args.date_filter) if lb._selected_entry(s["entry"], args)]
    if not found:
        print("No result found.", file=sys.stderr)
        return 2
    order = results.Order(config)
    found.sort(key=lambda s: order.entry(tuple(s["entry"][k] for k in ("suite", "size", "experiment", "bench", "schedule"))))
    print(results.render([results.Table("", HEADER, [report_row(s) for s in found])], args.format))
    return 0


# ---------------------------------------------------------------- main


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    ap.add_argument("-c", "--config", type=Path, default=article.DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="results root (default results/maxcut)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("gen", help="write the sources of the trahrhe form")
    p.add_argument("-b", "--bench", action="append", default=[], help="name or path")

    p = sub.add_parser("run", help="measure both forms with the best parameters of the sweep")
    p.add_argument("-b", "--bench", action="append", default=[], help="name or path")
    p.add_argument("-z", "--size", action="append", default=[])
    p.add_argument("--nrun", type=int, default=15, help="runs of each form (default %(default)s)")
    p.add_argument("--nrun-calls", type=int, default=5, help="instrumented runs of each form (default %(default)s)")
    p.add_argument("--timeout", type=float, default=600, help="seconds per run, 0 for none")
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--skip-done", action="store_true", help="keep the entries already measured for --date")
    p.add_argument("--dump-dir", type=Path, default=None, help="where to write the output dumps (default $TMPDIR)")
    p.add_argument("--results-dir", type=Path, default=None, help="article results (default from the config)")
    p.add_argument("--since", default=results.ARTICLE_SINCE, help="ignore older results (default %(default)s)")

    p = sub.add_parser("report", help="print the comparison")
    p.add_argument("-b", "--bench", action="append", default=[], help="name or path")
    p.add_argument("-z", "--size", action="append", default=[])
    p.add_argument("--date", dest="date_filter", action="append", default=[], help="only this date directory")
    p.add_argument("-f", "--format", choices=("table", "markdown", "csv"), default="table")

    args = ap.parse_args(argv)
    args.suite, args.experiment, args.schedule = [], [EXPERIMENT], []
    args.include_interrupted = False
    if args.command == "run" and min(args.nrun, args.nrun_calls) < 1:
        ap.error("--nrun and --nrun-calls must be at least 1")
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
    return {"gen": cmd_gen, "run": cmd_run, "report": cmd_report}[args.command](args, config)


if __name__ == "__main__":
    sys.exit(main())
