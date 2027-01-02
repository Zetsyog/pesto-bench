"""scripts/article/loadbalance.py and tools/loadbalance/: best configurations, instrumentation,
loadbalance.h indicators, LIKWID CSV parsing and report."""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import xml.etree.ElementTree as ET

from pathlib import Path

from support import ROOT

from loadbalance import likwid_csv
from loadbalance.instrument import (
    InstrumentError,
    instrument_likwid,
    instrument_regions,
    join_for_headers,
    split_clauses,
)

SCRIPT = ROOT / "scripts" / "article" / "loadbalance.py"
_spec = importlib.util.spec_from_file_location("article_loadbalance", SCRIPT)
lb = importlib.util.module_from_spec(_spec)
sys.modules["article_loadbalance"] = lb
_spec.loader.exec_module(lb)

AWK_SCRIPT = ROOT / "pesto" / "utilities" / "load-balance-evaluation" / "instrument_omp.awk"
LB_HEADER = ROOT / "tools" / "loadbalance" / "loadbalance.h"

CONFIG = """
[defaults]
results_dir = "{results}"

[suite.pb]
root = "/pb"
pluto_schedules = ["static", "dynamic"]
sizes.xl = {{}}

[experiment.pb-pesto]
suite = "pb"
tool = "pesto"
benchmarks = ["la/gemm", "lu"]

[experiment.pb-pluto]
suite = "pb"
tool = "pluto"
benchmarks = ["la/gemm", "lu"]
"""


def perf_record(params, tm, n=4, error=None):
    return {"params": params, "times": [tm] * n, "trimmed_mean": tm, "stddev_pct": 1.0, "error": error}


class BestTest(unittest.TestCase):
    """The manifest keeps the best re-measured configuration, never the sweep's fastest."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.results = Path(self._dir.name) / "results"
        config_path = Path(self._dir.name) / "c.toml"
        config_path.write_text(CONFIG.format(results=self.results))
        self.config = lb.article.load_config(config_path)

    def tearDown(self):
        self._dir.cleanup()

    def write(self, date, exp, bench, sweep, perf, best, schedule=None, nmedian=2, interrupted=False):
        stem = lb.stem_of(bench, schedule)
        path = self.results / date / "pb" / "xl" / exp / f"{stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "version": 1,
            "interrupted": interrupted,
            "options": {"pluto": {"enabled": exp.endswith("pluto")}, "force_omp_schedule": schedule,
                        "perf_nrun": 4, "perf_nmedianrun": nmedian},
            "sweep": [{"params": p, "time": t, "error": None} for p, t in sweep],
            "perf": perf,
            "comparison": {"runs": [{"params": r["params"], "equal": True} for r in perf]},
            "best": {"params": best, "trimmed_mean": 1.0} if best else None,
            "best_correct": (
                {"params": best, "trimmed_mean": next(r["trimmed_mean"] for r in perf if r["params"] == best)}
                if best else None
            ),
        }))
        return path

    def entries(self, **kw):
        args = argparse.Namespace(suite=[], experiment=[], bench=[], size=[], schedule=[],
                                  results_dir=None, include_interrupted=False, **kw)
        return lb.best_entries(self.config, args)

    def test_perf_best_not_sweep_best(self):
        fast_sweep, best_perf = {"T": 1}, {"T": 2}
        self.write("2026-01-01", "pb-pesto", "gemm",
                   sweep=[(fast_sweep, 0.5), (best_perf, 0.6)],
                   perf=[perf_record(fast_sweep, 0.9), perf_record(best_perf, 0.7)],
                   best=best_perf)
        (entry,), skipped = self.entries()
        self.assertEqual(skipped, [])
        self.assertEqual(entry["params"], best_perf)
        self.assertEqual(entry["trimmed_mean"], 0.7)

    def test_lowest_trimmed_mean_over_dates(self):
        self.write("2026-01-01", "pb-pluto", "gemm", [({"T": 1}, 1.0)], [perf_record({"T": 1}, 1.0)],
                   {"T": 1}, schedule="static")
        self.write("2026-01-02", "pb-pluto", "gemm", [({"T": 3}, 0.1)], [perf_record({"T": 3}, 2.0)],
                   {"T": 3}, schedule="static")
        self.write("2026-01-02", "pb-pluto", "gemm", [({"T": 4}, 0.1)], [perf_record({"T": 4}, 0.8)],
                   {"T": 4}, schedule="dynamic")
        entries, _ = self.entries()
        got = {e["schedule"]: (e["params"], e["date"]) for e in entries}
        self.assertEqual(got, {"static": ({"T": 1}, "2026-01-01"), "dynamic": ({"T": 4}, "2026-01-02")})

    def test_incomplete_perf_record_is_skipped(self):
        self.write("2026-01-01", "pb-pesto", "gemm", [({"T": 1}, 1.0)],
                   [perf_record({"T": 1}, 1.0, n=1)], {"T": 1}, nmedian=2)
        entries, (skip,) = self.entries()
        self.assertEqual(entries, [])
        self.assertIn("fewer than perf_nmedianrun", skip["reason"])

    def test_no_correct_result_is_skipped(self):
        self.write("2026-01-01", "pb-pesto", "lu", [({"T": 1}, 1.0)], [], None)
        entries, (skip,) = self.entries()
        self.assertEqual(entries, [])
        self.assertEqual(skip["bench"], "lu")

    def test_interrupted_runs_are_ignored_by_default(self):
        self.write("2026-01-01", "pb-pesto", "gemm", [({"T": 1}, 1.0)], [perf_record({"T": 1}, 1.0)],
                   {"T": 1}, interrupted=True)
        self.assertEqual(self.entries()[0], [])
        args = argparse.Namespace(suite=[], experiment=[], bench=[], size=[], schedule=[],
                                  results_dir=None, include_interrupted=True)
        self.assertEqual(len(lb.best_entries(self.config, args)[0]), 1)


class OptionsTest(unittest.TestCase):
    def test_strip_options(self):
        argv = ["a.c", "--log-file", "x.log", "-o", "x.json", "--save-incorrect", "f",
                "--timeout", "5", "--compiler-extra-flags=-lm"]
        self.assertEqual(lb.strip_options(argv), ["a.c", "--timeout", "5", "--compiler-extra-flags=-lm"])

    def test_changed_options_ignore_paths(self):
        sweep = {"compiler_extra_flags": ["-I", "/home/a/pb/utilities", "-DREAD_FROM_INPUT_FILE=/x/y/c.bin"],
                 "pluto": {"enabled": True, "binary": "/a/polycc", "flags": ["--tile"]}}
        same = {"compiler_extra_flags": ["-I", "/home/b/other/utilities", "-DREAD_FROM_INPUT_FILE=/z/c.bin"],
                "pluto": {"enabled": True, "binary": "/b/polycc", "flags": ["--tile"]}}
        self.assertEqual(lb.changed_options(same, sweep), [])
        other = same | {"pluto": {"enabled": True, "binary": "/b/polycc", "flags": ["--tile", "--parallel"]}}
        self.assertEqual(lb.changed_options(other, sweep), ["pluto"])


PESTO_LIKE = """\
int main(void) {
  polybench_start_instruments;
  kernel();
  polybench_stop_instruments;
  return 0;
}
void kernel(void) {
#pragma omp parallel for firstprivate(lbp, ubp,    \\
\t\t\t\t\t\t  TARGET_VOL_L1)                 \\
\tnum_threads(min(NTHREADS, ubzt2 + 1)) private(  \\
\t\tt1, t2)
\tfor (zt2 = lbp; zt2 <= ubp; zt2++) {
\t\tfor (t1 = ((lbt1) > (1) ? (lbt1) : (1));
\t\t     t1 <= ((ubt1) < (N) ? (ubt1) : (N)); t1++)
\t\t{
\t\t\tA[t1] += 1; /* } */
\t\t}
\t}
\tx = 1;
}
"""


class InstrumentTest(unittest.TestCase):
    def test_split_clauses(self):
        self.assertEqual(
            split_clauses(" private(a, f(b))  num_threads(min(N, x + 1)) nowait schedule(dynamic, 4)"),
            ["private(a, f(b))", "num_threads(min(N, x + 1))", "nowait", "schedule(dynamic, 4)"],
        )
        with self.assertRaises(InstrumentError):
            split_clauses("private(a")

    def test_join_for_headers(self):
        joined = join_for_headers(PESTO_LIKE)
        self.assertIn("for (t1 = ((lbt1) > (1) ? (lbt1) : (1)); t1 <= ((ubt1) < (N) ? (ubt1) : (N)); t1++) {",
                      joined)
        self.assertEqual(join_for_headers("for (i = 0; i < n; i++) {\n}"), "for (i = 0; i < n; i++) {\n}")

    def test_regions_split_parallel_and_for_clauses(self):
        text, names = instrument_regions(join_for_headers(PESTO_LIKE))
        self.assertEqual(names, ["r0"])
        lines = [ln.strip() for ln in text.split("\n")]
        par = lines.index("#pragma omp parallel num_threads(min(NTHREADS, ubzt2 + 1))")
        self.assertEqual(lines[par + 1 : par + 3], ["{", 'LIKWID_MARKER_START("r0");'])
        self.assertEqual(lines[par + 3],
                         "#pragma omp for firstprivate(lbp, ubp, TARGET_VOL_L1) private( t1, t2) nowait")
        stop = lines.index('LIKWID_MARKER_STOP("r0");')
        self.assertEqual(lines[stop - 1], "}")  # end of the zt2 loop
        self.assertEqual(lines[stop + 1], "}")  # end of the parallel region
        self.assertEqual(lines[stop + 2], "x = 1;")

    def test_kernel_markers(self):
        text, names = instrument_likwid(PESTO_LIKE, kernel=True, regions=False)
        self.assertEqual(names, ["kernel"])
        body = text[text.index("int main"):]
        order = [body.index(s) for s in (
            "LIKWID_MARKER_INIT", "polybench_start_instruments", 'LIKWID_MARKER_START("kernel")',
            "kernel();", 'LIKWID_MARKER_STOP("kernel")', "polybench_stop_instruments",
            "LIKWID_MARKER_CLOSE")]
        self.assertEqual(order, sorted(order))
        self.assertTrue(text.startswith("#ifdef LIKWID_PERFMON"))

    def test_kernel_markers_need_timer_pair(self):
        with self.assertRaises(InstrumentError):
            instrument_likwid("int main(void) { return 0; }", kernel=True, regions=False)


PROGRAM = """\
#include <stdio.h>
#include <omp.h>
double a[200];
int main(void) {
  int i, j;
  polybench_start_instruments;
  #pragma omp parallel for private(j) num_threads(2)
  for (i = 0; i < 100; i++) {
    for (j = 0;
         j < 100; j++)
    {
      a[i] += j;
    }
  }
  #pragma omp parallel for private(j)
  for (i = 0; i < 100; i++) {
    for (j = 0; j < i; j++) {
      a[i] += j;
    }
  }
  polybench_stop_instruments;
  printf("%f\\n", 0.5);
  return 0;
}
"""


@unittest.skipUnless(shutil.which("gcc") and shutil.which("awk") and AWK_SCRIPT.exists(),
                     "needs gcc, awk and Pesto's instrument_omp.awk")
class HeaderTest(unittest.TestCase):
    """instrument_omp.awk + tools/loadbalance/loadbalance.h on a small OpenMP program."""

    def run_program(self, *defines, program=PROGRAM):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "k.c"
            src.write_text("#define polybench_start_instruments\n#define polybench_stop_instruments\n"
                           + join_for_headers(program))
            out = subprocess.run(["awk", "-f", str(AWK_SCRIPT), str(src)], capture_output=True,
                                 text=True, check=True).stdout
            (d / "k.lb.c").write_text(out)
            shutil.copy2(LB_HEADER, d)
            subprocess.run(["gcc", "-O2", "-fopenmp", *defines, "k.lb.c", "-o", "k"], cwd=d, check=True)
            proc = subprocess.run(["./k"], cwd=d, capture_output=True, text=True, check=True,
                                  env={**os.environ, "OMP_NUM_THREADS": "4"})
            self.assertEqual(proc.stdout.strip(), "0.500000")
            return lb.lb_report(proc.stderr)

    def test_volume(self):
        r = self.run_program("-DPESTO_LOADBALANCE")
        self.assertFalse(r["time_only"])
        self.assertNotIn("thread_time", r)
        self.assertEqual(r["total_points"], 100 * 100 + 99 * 100 // 2)  # multi-line header counted
        self.assertEqual(r["uncounted"], 0)
        self.assertEqual((r["regions"], r["team_min"], r["team_max"], r["P"]), (2, 2, 4, 4))
        self.assertEqual(r["front0_balance"], 1.0)  # 2 threads, equal halves...
        self.assertLess(r["util64_volume"], r["balance_volume"])  # ...but 2 of 4 cores idle

    def test_time_only(self):
        r = self.run_program("-DPESTO_LOADBALANCE", "-DPESTO_LB_TIME_ONLY")
        self.assertTrue(r["time_only"])
        self.assertNotIn("total_points", r)
        self.assertGreater(r["balance_time"], 0)
        times = r["thread_time"]
        self.assertEqual(len(times), r["P"])
        self.assertAlmostEqual(sum(times), r["time_total"], places=7)

    def test_thread_time_of_idle_cores(self):
        r = self.run_program("-DPESTO_LOADBALANCE", "-DPESTO_LB_TIME_ONLY",
                             program=PROGRAM.replace("private(j)\n", "private(j) num_threads(2)\n"))
        self.assertEqual((r["team_max"], r["P"]), (2, 4))
        self.assertEqual(r["thread_time"][2:], [0.0, 0.0])
        self.assertGreater(min(r["thread_time"][:2]), 0)

    def test_off_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = subprocess.run(["awk", "-f", str(AWK_SCRIPT), "-"], input=PROGRAM,
                                 capture_output=True, text=True, check=True).stdout
            (d / "k.c").write_text("#define polybench_start_instruments\n#define polybench_stop_instruments\n" + out)
            shutil.copy2(LB_HEADER, d)
            subprocess.run(["gcc", "-O2", "-fopenmp", "k.c", "-o", "k"], cwd=d, check=True)
            proc = subprocess.run(["./k"], cwd=d, capture_output=True, text=True, check=True)
            self.assertNotIn("[loadbalance", proc.stderr)


# a likwid-perfctr -m -o out.csv file (likwid 5), two CPUs, one region
LIKWID_CSV = """\
STRUCT,Info,5
CPU name:,Test CPU
CPU type:,Test
CPU clock:,2.00 GHz
TABLE,Region kernel,Group 1 Raw,CLOCK,6
Region Info,HWThread 0,HWThread 1
RDTSC Runtime [s],2.000000,1.000000
call count,1,1
Event,Counter,HWThread 0,HWThread 1
INSTR_RETIRED_ANY,FIXC0,400,100
CPU_CLK_UNHALTED_CORE,FIXC1,4000,1000
TABLE,Region kernel,Group 1 Raw Stat,CLOCK,3
Event,Counter,Sum,Min,Max,Avg
INSTR_RETIRED_ANY STAT,FIXC0,500,100,400,250
CPU_CLK_UNHALTED_CORE STAT,FIXC1,5000,1000,4000,2500
TABLE,Region kernel,Group 1 Metric,CLOCK,3
Metric,HWThread 0,HWThread 1
Runtime (RDTSC) [s],2.000000,1.000000
DP [MFLOP/s],100,-
TABLE,Region kernel,Group 1 Metric Stat,CLOCK,2
Metric,Sum,Min,Max,Avg
Runtime (RDTSC) [s] STAT,3,1,2,1.5
"""


class SkipDoneTest(unittest.TestCase):
    """run --skip-done on the summaries made before thread_time."""

    def test_is_done(self):
        self.assertTrue(lb.is_done("volume", {"median": {}}))
        self.assertTrue(lb.is_done("time", {"thread_time": [1.0]}))
        self.assertFalse(lb.is_done("time", {"median": {}}))
        self.assertFalse(lb.is_done("volume", {"error": "x"}))
        self.assertFalse(lb.is_done("volume", None))

    def test_only_the_old_time_record_is_measured_again(self):
        entry = {"suite": "pb", "size": "xl", "experiment": "pb-pesto", "bench": "gemm", "schedule": None}
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(out=Path(d), date="2026-01-01", skip_done=True,
                                      variants=["volume", "time"])
            path = lb.entry_dir(args.out, args.date, entry) / "summary.json"
            path.parent.mkdir(parents=True)
            old = {"volume": {"median": {"balance_volume": 0.9}}, "time": {"median": {}},
                   "likwid-kernel": {"groups": {}}}
            path.write_text(json.dumps({"entry": entry, "variants": old}))
            measure = unittest.mock.Mock(side_effect=lambda *_: {"thread_time": [1.0, 2.0]})
            target = unittest.mock.Mock()
            target.changed_options.return_value = []
            with unittest.mock.patch.object(lb, "Target", return_value=target), \
                    unittest.mock.patch.dict(lb.VARIANT_FUNCS, {"volume": measure, "time": measure}):
                lb.evaluate(entry, {}, args)
                lb.evaluate(entry, {}, args)
            self.assertEqual(measure.call_count, 1)
            variants = json.loads(path.read_text())["variants"]
            self.assertEqual(variants["volume"], old["volume"])
            self.assertEqual(variants["likwid-kernel"], old["likwid-kernel"])
            self.assertEqual(variants["time"]["thread_time"], [1.0, 2.0])


class OutTest(unittest.TestCase):
    """LIKWID writes its CSV from the build directory: --out must not depend on the current one."""

    def test_relative_out_is_made_absolute(self):
        args = lb.parse_args(["--out", "results/x", "run"])
        self.assertEqual(args.out, Path.cwd() / "results" / "x")
        self.assertEqual(args.manifest, Path.cwd() / "results" / "x" / "best.json")


class LikwidCsvTest(unittest.TestCase):
    def test_parse_and_summarize(self):
        (reg,) = likwid_csv.parse(LIKWID_CSV).values()
        self.assertEqual((reg.name, reg.group, reg.cpus), ("kernel", "CLOCK", [0, 1]))
        self.assertEqual(reg.raw["CPU_CLK_UNHALTED_CORE"], [4000.0, 1000.0])
        self.assertNotIn("CPU_CLK_UNHALTED_CORE STAT", reg.raw)
        self.assertEqual(reg.metric["DP [MFLOP/s]"], [100.0, None])
        s = likwid_csv.summarize(reg)
        self.assertEqual(s["busy_event"], "CPU_CLK_UNHALTED_CORE")
        self.assertAlmostEqual(s["busy_balance"], 2500 / 4000)
        self.assertAlmostEqual(s["runtime_balance"], 0.75)
        self.assertEqual(s["runtime_max"], 2.0)
        self.assertAlmostEqual(s["flops_total"], 2e8)
        self.assertAlmostEqual(s["flops_balance"], 0.5)
        self.assertEqual(s["events"]["INSTR_RETIRED_ANY"]["sum"], 500)

    def test_balance(self):
        self.assertEqual(likwid_csv.balance([1.0, 1.0]), 1.0)
        self.assertEqual(likwid_csv.balance([2.0, 0.0, None, 2.0]), 0.5)
        self.assertIsNone(likwid_csv.balance([0.0, None]))


class ReportTest(unittest.TestCase):
    def summary(self, exp, schedule, points, uncounted=0):
        return {
            "entry": {"suite": "pb", "size": "xl", "experiment": exp, "bench": "gemm",
                      "schedule": schedule, "params": {"T": 1}, "trimmed_mean": 1.0},
            "variants": {"volume": {"median": {"total_points": points, "balance_volume": 0.9,
                                               "uncounted": uncounted, "team_min": 2, "team_max": 64}}},
        }

    def test_notes(self):
        with tempfile.TemporaryDirectory() as d:
            config_path = Path(d) / "c.toml"
            config_path.write_text(CONFIG.format(results=d))
            order = lb.results.Order(lb.article.load_config(config_path))
        rows = lb.report_rows(
            [self.summary("pb-pluto", "static", 10), self.summary("pb-pesto", None, 12, uncounted=3)],
            ["balance_volume", "team"], order,
        )
        self.assertEqual([r[1][3] for r in rows], ["pb-pesto", "pb-pluto"])  # config order
        self.assertIn("uncounted regions", rows[0][2])
        self.assertIn("total points differ", rows[1][2])
        self.assertEqual(rows[1][1][-2:], [0.9, "2..64"])

    def comparisons(self, columns):
        with tempfile.TemporaryDirectory() as d:
            config_path = Path(d) / "c.toml"
            config_path.write_text(CONFIG.format(results=d))
            order = lb.results.Order(lb.article.load_config(config_path))
        lu = self.summary("pb-pesto", None, 7)
        lu["entry"]["bench"] = "lu"
        return lb.compare_versions(
            [lu, self.summary("pb-pluto", "dynamic", 10), self.summary("pb-pluto", "static", 10),
             self.summary("pb-pesto", None, 10, uncounted=3)], columns, order)

    def test_pivot_puts_versions_side_by_side(self):
        columns = ["best_time", "balance_volume"]
        (comp,) = comparisons = self.comparisons(columns)
        self.assertEqual(comp.versions, ["pesto", "pluto static", "pluto dynamic"])
        times, volume, notes = lb.pivot_tables(comparisons, columns)
        self.assertEqual(times.rows[0], ["gemm", "1.000000", "1.000000", "1.000000"])
        self.assertEqual(volume.title, "pb xl, volume avg/max")
        self.assertEqual(volume.header, ["bench"] + comp.versions)
        self.assertEqual(volume.rows, [["gemm", "0.900", "0.900", "0.900"], ["lu", "0.900", "-", "-"]])
        self.assertEqual(notes.rows, [["gemm", "uncounted regions (pesto)"]])

    def test_pivot_csv_and_ods(self):
        columns = ["best_time", "balance_volume"]
        comparisons = self.comparisons(columns)
        table = lb.pivot_csv_table(comparisons, columns)
        self.assertEqual(table.rows[3], ["pb", "xl", "lu", "volume avg/max", "0.900", "", "", ""])
        (sheet,) = lb.pivot_sheets(comparisons, columns)
        self.assertEqual([c.span for c in sheet.rows[0]], [1, 3, 3, 1])
        self.assertEqual([c.value for c in sheet.rows[3]], ["lu", 1.0, None, None, 0.9, None, None, None])

    def test_ods_highlights_the_best_version(self):
        columns = ["best_time", "balance_volume", "team", "overhead"]
        (sheet,) = lb.pivot_sheets(self.comparisons(columns), columns)
        self.assertEqual({k: (h.col, h.ncols, h.row, h.best) for k, h in sheet.highlights.items()},
                         {"m0": (1, 3, 2, "MIN"), "m1": (4, 3, 2, "MAX"), "m3": (10, 3, 2, None)})
        self.assertEqual([c.style for c in sheet.rows[2]],
                         [None] + ["m0"] * 3 + ["m1"] * 3 + [None] * 3 + ["m3"] * 3 + [None])
        xml = lb.ods.content_xml([sheet])
        ET.fromstring(xml)
        self.assertIn("ROUND([.E3];3)=ROUND(MAX([.$E3:.$G3]);3)", xml)
        self.assertIn("ROUND([.B3];6)=ROUND(MIN([.$B3:.$D3]);6)", xml)
        self.assertEqual(xml.count("<style:map style:condition=\"is-true-formula"), 2)  # overhead: no color

    def test_metrics_sheet_explains_every_column(self):
        self.assertEqual(set(lb.METRIC_HELP), set(lb.METRICS))
        columns = list(lb.METRICS)
        for pivot in (True, False):
            sheet = lb.metrics_sheet(columns, pivot)
            names = [r[0].value for r in sheet.rows if r]
            self.assertEqual(names[1:1 + len(columns)], [lb.METRICS[c][0] for c in columns])
            self.assertEqual("Color" in names, pivot)
            ET.fromstring(lb.ods.content_xml([sheet]))


class SpeedupTest(unittest.TestCase):
    """report --view speedup: speedup = busy x balance x outside."""

    def summary(self, tool, schedule, busy, tmax, kernel, best, likwid=None):
        s = {
            "entry": {"suite": "pb", "size": "xl", "experiment": f"pb-{tool}", "bench": "nw", "schedule": schedule,
                      "tool": tool, "params": {"T": 1}, "trimmed_mean": best},
            "variants": {"time": {"overhead": kernel / best, "median": {
                "time_total": busy, "time_max_sum": tmax, "kernel_time": kernel, "P": 4}}},
        }
        if likwid:
            s["variants"]["likwid-kernel"] = {"groups": {"CLOCK": {"kernel_time": likwid}}}
        return s

    def rows(self, *summaries):
        order = lb.results.Order({"suite": {"pb": {}}, "experiment": {}})
        return lb.speedup_rows(list(summaries), order)

    def test_factors_multiply_to_the_instrumented_speedup(self):
        # Pluto: 4 threads busy 24 s in all, longest 8 s; Pesto: 8 s in all, longest 4 s
        (row,) = self.rows(self.summary("pluto", "static", 24.0, 8.0, 10.0, 10.0),
                           self.summary("pesto", None, 8.0, 4.0, 4.0, 4.0))
        self.assertEqual((row.bench, row.pesto, row.pluto), ("nw", "pesto", "pluto static"))
        self.assertAlmostEqual(row.article, 2.5)
        self.assertAlmostEqual(row.instrumented, 2.5)
        self.assertAlmostEqual(row.busy, 3.0)
        self.assertAlmostEqual(row.balance, 2 / 3)  # worse balance, faster all the same
        self.assertAlmostEqual(row.outside, 1.25)
        self.assertAlmostEqual(row.busy * row.balance * row.outside, row.instrumented)
        self.assertEqual(row.notes, "")

    def test_one_row_per_pluto_schedule(self):
        rows = self.rows(self.summary("pluto", "static", 24.0, 8.0, 10.0, 10.0),
                         self.summary("pluto", "dynamic", 24.0, 8.0, 10.0, 10.0),
                         self.summary("pesto", None, 8.0, 4.0, 4.0, 4.0))
        self.assertEqual({r.pluto for r in rows}, {"pluto static", "pluto dynamic"})

    def test_run_that_does_not_reproduce_the_article_time_is_flagged(self):
        pluto = self.summary("pluto", "static", 24.0, 8.0, 10.0, 10.0)
        for best in (2.0, 8.0):  # overhead 2 and 0.5
            (row,) = self.rows(pluto, self.summary("pesto", None, 8.0, 4.0, 4.0, best))
            self.assertEqual(row.notes, f"not comparable with the article: pesto x{4.0 / best:.2f}")

    def test_slow_likwid_run_is_flagged(self):
        (row,) = self.rows(self.summary("pluto", "static", 24.0, 8.0, 10.0, 10.0, likwid=15.0),
                           self.summary("pesto", None, 8.0, 4.0, 4.0, 4.0, likwid=40.0))
        self.assertEqual(row.notes, "LIKWID unreliable: pesto x10.0")

    def test_missing_time_variant(self):
        pesto = self.summary("pesto", None, 8.0, 4.0, 4.0, 4.0)
        pesto["variants"] = {"time": {"error": "timeout"}}
        (row,) = self.rows(self.summary("pluto", "static", 24.0, 8.0, 10.0, 10.0), pesto)
        self.assertAlmostEqual(row.article, 2.5)
        self.assertEqual((row.instrumented, row.busy, row.balance, row.outside), (None,) * 4)
        self.assertEqual(row.notes, "no time variant: pesto")

    def test_no_row_without_both_tools(self):
        self.assertEqual(self.rows(self.summary("pesto", None, 8.0, 4.0, 4.0, 4.0)), [])

    def test_report_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, s in (("a", self.summary("pluto", "static", 24.0, 8.0, 10.0, 10.0)),
                            ("b", self.summary("pesto", None, 8.0, 4.0, 4.0, 4.0))):
                d = out / "2026-12-28" / "pb" / "xl" / name / "nw"
                d.mkdir(parents=True)
                (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
            argv = ["--out", tmp, "report", "--view", "speedup"]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(lb.main(argv + ["-f", "csv"]), 0)
                self.assertEqual(lb.main(argv + ["-f", "ods", "-o", str(out / "s.ods")]), 0)
            self.assertIn("pb,xl,nw,pesto,pluto static,2.50,2.50,3.00,0.67,1.25,", stdout.getvalue())
            self.assertTrue((out / "s.ods").exists())


if __name__ == "__main__":
    unittest.main()
