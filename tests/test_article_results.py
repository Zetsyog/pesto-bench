"""scripts/article/results.py: picking and displaying results over several dates."""

import contextlib
import csv
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

from pathlib import Path

from support import ROOT

SCRIPT = ROOT / "scripts" / "article" / "results.py"
_spec = importlib.util.spec_from_file_location("article_results", SCRIPT)
res = importlib.util.module_from_spec(_spec)
sys.modules["article_results"] = res
_spec.loader.exec_module(res)

CONFIG = """
[defaults]
results_dir = "{results}"

[suite.pb]
root = "/pb"
pluto_schedules = ["static", "guided, 4"]
sizes.xl = {{}}
sizes.xl2 = {{}}

[experiment.pb-pesto]
suite = "pb"
tool = "pesto"
benchmarks = ["la/gemm", "heat-3d", "lu"]

[experiment.pb-pluto]
suite = "pb"
tool = "pluto"
benchmarks = ["la/gemm", "heat-3d", "lu"]
"""


class ResultsTest(unittest.TestCase):  # pylint: disable=too-many-public-methods
    """A fake results tree with several dates."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = Path(self._dir.name)
        self.results = self.dir / "results"
        self.config = self.dir / "c.toml"
        self.config.write_text(CONFIG.format(results=self.results))
        self.mtime = 1_000_000

    def tearDown(self):
        self._dir.cleanup()

    def write(  # pylint: disable=too-many-arguments,too-many-locals
        self, date, exp, bench, *, size="xl", time=None, params=None, schedule=None,
        interrupted=False, incorrect=None, rel_err=None, timeouts=0, sweep=4,
        baseline_error=None, stddev_pct=1.0, timeout=5, cflags="-O3", raw=None,
    ):
        stem = bench + (f"_{res.article.schedule_slug(schedule)}" if schedule else "")
        path = self.results / date / "pb" / size / exp / f"{stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if raw is not None:
            path.write_text(raw)
        else:
            params = params or {"T": 1}
            perf = [{"params": params, "trimmed_mean": time, "stddev_pct": stddev_pct}] if time else []
            comps = [{"params": params, "equal": True}] if time else []
            best = {"params": params, "trimmed_mean": time} if time else None
            if incorrect is not None:
                bad = {"T": 99}
                comps.insert(0, {"params": bad, "equal": False, "max_rel_err": rel_err})
                best = {"params": bad, "trimmed_mean": incorrect}
            doc = {
                "version": 1,
                "interrupted": interrupted,
                "options": {
                    "pluto": {"enabled": exp.endswith("pluto")},
                    "force_omp_schedule": schedule,
                    "timeout": timeout,
                    "compiler_cflags": cflags,
                },
                "sweep": [{"params": {"T": i}, "time": None, "error": "Timeout expired"}
                          for i in range(timeouts)]
                + [{"params": {"T": i}, "time": 1.0, "error": None}
                   for i in range(sweep - timeouts)],
                "perf": perf,
                "comparison": {"baseline_error": baseline_error, "runs": comps},
                "best": best,
                "best_correct": {"params": params, "trimmed_mean": time} if time else None,
            }
            path.write_text(json.dumps(doc))
        self.mtime += 10
        os.utime(path, (self.mtime, self.mtime))
        return path

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = res.main(["-c", str(self.config), *args])
        return rc, out.getvalue(), err.getvalue()

    def rows(self, *args):
        """CSV output as a list of dicts (single table)."""
        rc, out, err = self.run_main("--format", "csv", *args)
        self.assertEqual(rc, 0, err)
        return list(csv.DictReader(io.StringIO(out)))

    def long(self, *args):
        return self.rows("--view", "long", *args)

    # ------------------------------------------------------------ picking

    def three_dates(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=2.0, params={"T": 1})
        self.write("2026-01-02", "pb-pesto", "gemm", time=1.0, params={"T": 2})
        self.write("2026-01-03", "pb-pesto", "gemm", time=3.0, params={"T": 3})

    def test_best_is_fastest(self):
        self.three_dates()
        (row,) = self.long("--params")
        self.assertEqual(row["time"], "1.000000")
        self.assertEqual(row["date"], "2026-01-02")
        self.assertEqual(row["params"], "T=2")
        self.assertEqual(row["results"], "3")

    def test_latest(self):
        self.three_dates()
        (row,) = self.long("--pick", "latest")
        self.assertEqual(row["date"], "2026-01-03")

    def test_latest_prefers_complete_runs(self):
        self.three_dates()
        self.write("2026-01-04", "pb-pesto", "gemm", time=0.5, interrupted=True)
        (row,) = self.long("--pick", "latest")
        self.assertEqual(row["date"], "2026-01-03")

    def test_latest_same_day_uses_mtime(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=2.0)
        self.write("2026-01-01", "pb-pesto", "gemm", time=4.0, size="xl2")
        (a, b) = self.long("--pick", "latest")
        self.assertEqual((a["size"], b["size"]), ("xl", "xl2"))

    def test_median(self):
        self.three_dates()
        (row,) = self.long("--pick", "median")
        self.assertEqual(row["time"], "2.000000")

    def test_all(self):
        self.three_dates()
        rows = self.long("--pick", "all")
        self.assertEqual([r["date"] for r in rows], ["2026-01-01", "2026-01-02", "2026-01-03"])

    def test_all_forces_long_view(self):
        self.three_dates()
        rows = self.rows("--pick", "all")
        self.assertIn("date", rows[0])

    def test_interrupted_counts_unless_complete_only(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=2.0)
        self.write("2026-01-02", "pb-pesto", "gemm", time=1.0, interrupted=True)
        (row,) = self.long()
        self.assertEqual((row["time"], row["flags"]), ("1.000000", "*"))
        (row,) = self.long("--complete-only")
        self.assertEqual(row["time"], "2.000000")

    def test_date_filters(self):
        self.three_dates()
        (row,) = self.long("--since", "2026-01-03")
        self.assertEqual(row["time"], "3.000000")
        (row,) = self.long("--until", "2026-01-01")
        self.assertEqual(row["time"], "2.000000")
        (row,) = self.long("--date", "2026-01-03", "--date", "2026-01-01")
        self.assertEqual(row["time"], "2.000000")

    def test_bench_filter_accepts_path(self):
        self.three_dates()
        self.write("2026-01-01", "pb-pesto", "lu", time=5.0)
        rows = self.long("-b", "la/gemm")
        self.assertEqual({r["bench"] for r in rows}, {"gemm"})

    # ------------------------------------------------------------ failures

    def test_no_correct_result_is_printed(self):
        self.write("2026-01-01", "pb-pesto", "lu", incorrect=0.5, rel_err=0.1)
        (row,) = self.long()
        self.assertEqual(row["time"], "no correct result")

    def test_all_timed_out(self):
        self.write("2026-01-01", "pb-pesto", "lu", timeouts=4, sweep=4, timeout=7)
        (row,) = self.long()
        self.assertEqual(row["time"], "all timed out (7 s)")
        self.assertEqual(row["timeouts"], "4/4")

    def test_partial_timeouts_are_counted(self):
        self.write("2026-01-01", "pb-pesto", "lu", time=1.0, timeouts=1, sweep=4)
        (row,) = self.long()
        self.assertEqual((row["time"], row["timeouts"]), ("1.000000", "1/4"))

    def test_correct_result_from_another_date_wins_over_timeouts(self):
        self.write("2026-01-01", "pb-pesto", "lu", time=1.0)
        self.write("2026-01-02", "pb-pesto", "lu", timeouts=4, sweep=4)
        (row,) = self.long()
        self.assertEqual((row["time"], row["date"]), ("1.000000", "2026-01-01"))

    def test_baseline_error(self):
        self.write("2026-01-01", "pb-pesto", "lu", baseline_error="exit code 1")
        (row,) = self.long()
        self.assertEqual(row["time"], "baseline error")

    def test_unreadable_is_tolerated(self):
        self.write("2026-01-01", "pb-pesto", "lu", raw="{not json")
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        rows = {r["bench"]: r for r in self.long()}
        self.assertEqual(rows["lu"]["time"], "unreadable")
        self.assertEqual(rows["gemm"]["time"], "1.000000")

    # ------------------------------------------------------------ incorrect

    def test_incorrect_hidden_by_default(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0, incorrect=0.5, rel_err=0.25)
        (row,) = self.long()
        self.assertNotIn("incorrect time", row)
        self.assertEqual(row["time"], "1.000000")

    def test_incorrect_option(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0, incorrect=0.5, rel_err=0.25)
        (row,) = self.long("--incorrect", "--params")
        self.assertEqual(row["incorrect time"], "0.500000")
        self.assertEqual(row["incorrect rel err"], "0.25")
        self.assertEqual(row["incorrect params"], "T=99")
        rc, out, _ = self.run_main("--incorrect")
        self.assertEqual(rc, 0)
        self.assertIn("0.500000 (rel err 0.25)", out)

    # ------------------------------------------------------------ schedules, pivot

    def pluto_schedules(self):
        self.write("2026-01-01", "pb-pluto", "gemm", time=4.0, schedule="static")
        self.write("2026-01-01", "pb-pluto", "gemm", time=3.0, schedule="guided, 4")
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.5)

    def test_all_schedules_by_default(self):
        self.pluto_schedules()
        rows = self.long("-e", "pb-pluto")
        self.assertEqual([r["schedule"] for r in rows], ["static", "guided, 4"])
        (row,) = self.rows()
        self.assertEqual(row["pb-pluto[static]"], "4.000000")
        self.assertEqual(row["pb-pluto[guided, 4]"], "3.000000")

    def test_collapse_schedules(self):
        self.pluto_schedules()
        (row,) = self.long("-e", "pb-pluto", "--collapse-schedules")
        self.assertEqual((row["schedule"], row["time"]), ("guided, 4", "3.000000"))
        rc, out, _ = self.run_main("--collapse-schedules")
        self.assertEqual(rc, 0)
        self.assertIn("3.000000 [guided, 4]", out)

    def test_collapse_single_schedule_shares_the_column(self):
        self.pluto_schedules()
        self.write("2026-01-01", "pb-pluto", "lu", time=2.0, schedule="static")
        rows = {r["bench"]: r for r in self.rows("--collapse-schedules")}
        self.assertNotIn("pb-pluto[static]", rows["lu"])
        self.assertEqual(rows["lu"]["pb-pluto"], "2.000000")

    def test_pivot_speedup(self):
        self.pluto_schedules()
        (row,) = self.rows()
        self.assertEqual(row["pb-pesto"], "1.500000")
        self.assertEqual(row["speedup pb-pesto"], "2.00")  # best pluto 3.0 / 1.5

    def test_pivot_missing_cell(self):
        self.pluto_schedules()
        self.write("2026-01-01", "pb-pesto", "lu", time=1.0)
        rows = {r["bench"]: r for r in self.rows()}
        self.assertEqual(rows["lu"]["pb-pluto[static]"], "-")
        self.assertEqual(rows["lu"]["speedup pb-pesto"], "")

    def test_rows_in_config_order(self):
        for bench in ("lu", "heat-3d", "gemm"):
            self.write("2026-01-01", "pb-pesto", bench, time=1.0)
        self.assertEqual([r["bench"] for r in self.rows()], ["gemm", "heat-3d", "lu"])

    # ------------------------------------------------------------ markers

    def test_noise_and_mixed_options_markers(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0, stddev_pct=9.0)
        self.write("2026-01-02", "pb-pesto", "gemm", time=2.0, cflags="-O2")
        (row,) = self.long()
        self.assertEqual(row["flags"], "!~")
        rc, out, _ = self.run_main()
        self.assertEqual(rc, 0)
        self.assertIn("1.000000!~", out)
        self.assertIn("~ the results", out)

    def test_markdown(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        rc, out, _ = self.run_main("--format", "markdown")
        self.assertEqual(rc, 0)
        self.assertIn("| xl | gemm | 1.000000 |", out)

    def test_nothing_found(self):
        rc, _, err = self.run_main()
        self.assertEqual(rc, 1)
        self.assertIn("No results directory", err)
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        rc, _, err = self.run_main("-b", "lu")
        self.assertEqual(rc, 1)
        self.assertIn("No result found", err)


if __name__ == "__main__":
    unittest.main()
