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
import unittest.mock
import xml.etree.ElementTree as ET
import zipfile

from pathlib import Path

from support import ROOT

SCRIPT = ROOT / "scripts" / "article" / "results.py"
_spec = importlib.util.spec_from_file_location("article_results", SCRIPT)
res = importlib.util.module_from_spec(_spec)
sys.modules["article_results"] = res
_spec.loader.exec_module(res)

ODS_NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}

STYLE_NS = "urn:oasis:names:tc:opendocument:xmlns:style:1.0"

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

[experiment.pb-pesto-rect]
suite = "pb"
tool = "pesto"
schedules = ["static", "guided, 4"]
benchmarks = ["la/gemm", "lu"]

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
        since = unittest.mock.patch.object(res, "ARTICLE_SINCE", "2026-01-01")  # dates of the tests
        since.start()
        self.addCleanup(since.stop)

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

    def test_default_since(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        self.write("2026-01-03", "pb-pesto", "gemm", time=3.0)
        with unittest.mock.patch.object(res, "ARTICLE_SINCE", "2026-01-02"):
            for args, time in (
                ((), "3.000000"),
                (("--since", ""), "1.000000"),
                (("--since", "2026-01-01"), "1.000000"),
                (("--date", "2026-01-01"), "1.000000"),
                (("--until", "2026-01-01"), "1.000000"),
            ):
                with self.subTest(args=args):
                    (row,) = self.long(*args)
                    self.assertEqual(row["time"], time)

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

    # ------------------------------------------------------------ ods

    def ods(self, *args):
        """Write an ods; its sheets as {name: [[(value, formula, note) per cell] per row]}."""
        out = self.dir / "out.ods"
        rc, _, err = self.run_main("--format", "ods", "-o", str(out), "--force", *args)
        self.assertEqual(rc, 0, err)
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.namelist()[0], "mimetype")
            self.assertEqual(z.read("mimetype"), res.ods.MIMETYPE.encode())
            root = ET.fromstring(z.read("content.xml"))
        sheets = {}
        for table in root.iter(f"{{{ODS_NS['table']}}}table"):
            rows = []
            for tr in table.iter(f"{{{ODS_NS['table']}}}table-row"):
                row = []
                for td in tr:
                    value = td.get(f"{{{ODS_NS['office']}}}value")
                    texts = [p.text or "" for p in td.findall("text:p", ODS_NS)]
                    note = td.find("office:annotation", ODS_NS)
                    row.append((
                        float(value) if value is not None else "\n".join(texts),
                        td.get(f"{{{ODS_NS['table']}}}formula"),
                        "\n".join(p.text or "" for p in note.findall("text:p", ODS_NS))
                        if note is not None else None,
                    ))
                rows.append(row)
            sheets[table.get(f"{{{ODS_NS['table']}}}name")] = rows
        return sheets

    def test_ods_layout(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0, params={"T0": 64, "T1": 8})
        self.write("2026-01-01", "pb-pluto", "gemm", time=2.0, params={"T0": 32, "T1": 16},
                   schedule="static")
        self.write("2026-01-01", "pb-pluto", "gemm", time=4.0, schedule="guided, 4")
        self.write("2026-01-01", "pb-pluto", "lu", schedule="static", timeouts=4, timeout=10)
        self.write("2026-01-01", "pb-pesto", "lu", time=None)
        self.write("2026-01-01", "pb-pesto", "gemm", size="xl2", time=3.0)
        sheets = self.ods()
        self.assertEqual(list(sheets), ["pb xl", "pb xl2"])
        top, sub, gemm, lu, mean = sheets["pb xl"]
        self.assertEqual([c[0] for c in top if c[0]],
                         ["Pluto static", "Pluto guided, 4", "pb-pesto", "Best volume-guided",
                          "Speedup over pluto static", "Speedup over pluto guided, 4"])
        self.assertEqual([c[0] for c in sub[:4]], ["Category", "Benchmark", "Time", "Best Tile Size"])
        self.assertEqual([c[0] for c in gemm[:8]], ["la", "gemm", 2.0, "32,16", 4.0, "1", 1.0, "64,8"])
        best, speed_static, speed_guided = gemm[8:]
        self.assertEqual(best[:2], (1.0, 'of:=IF(COUNT([.G3])=0;"";MIN([.G3]))'))
        self.assertEqual(speed_static[0], 2.0)
        self.assertEqual(speed_static[1], 'of:=IF(AND(ISNUMBER([.C3]);ISNUMBER([.I3]);[.I3]<>0);[.C3]/[.I3];"")')
        self.assertEqual(speed_guided[0], 4.0)
        # lu: pluto all timed out -> the timeout as text, noted; pesto without result
        self.assertEqual(lu[0][0], "pb")
        self.assertEqual(lu[2][0], ">10 s")
        self.assertIn("all timed out", lu[2][2])
        self.assertEqual(lu[6][0], "")
        self.assertEqual(lu[6][2].splitlines()[0], "no correct result")
        self.assertEqual(lu[8][0], "")  # no best volume-guided, no speedup
        self.assertEqual(lu[9][0], "")
        self.assertEqual(mean[1][0], "Geometric mean")
        self.assertEqual(mean[9][:2], (2.0, 'of:=IF(COUNT([.J3];[.J4])=0;"";GEOMEAN([.J3];[.J4]))'))

    def test_ods_rectangular_baseline(self):
        for bench, pesto, rect, pluto in (("gemm", 1.0, 0.5, 4.0), ("lu", 1.0, 2.0, 100.0)):
            self.write("2026-01-01", "pb-pesto", bench, time=pesto)
            self.write("2026-01-01", "pb-pesto-rect", bench, time=rect, schedule="static")
            self.write("2026-01-01", "pb-pluto", bench, time=pluto, schedule="static")
        self.write("2026-01-01", "pb-pluto", "gemm", time=3.0, schedule="guided, 4")
        self.mark_sequential("lu")
        top, _, gemm, lu, mean = self.ods("--loadbalance-dir", str(self.dir / "lb"))["pb xl"]
        self.assertEqual([c[0] for c in top if c[0]],
                         ["Pluto static", "Pluto guided, 4", "pb-pesto", "Rectangular static", "Best volume-guided",
                          "Speedup over pluto static", "Speedup over pluto guided, 4",
                          "Speedup over rectangular static",
                          "Rectangular static: speedup over pluto static"])
        # the baseline is faster, but is not the best volume-guided
        self.assertEqual([c[0] for c in gemm[10:]], [1.0, 4.0, 3.0, 0.5, 8.0])
        self.assertEqual(gemm[10][1], 'of:=IF(COUNT([.G3])=0;"";MIN([.G3]))')
        self.assertEqual(gemm[13][1], 'of:=IF(AND(ISNUMBER([.I3]);ISNUMBER([.K3]);[.K3]<>0);[.I3]/[.K3];"")')
        self.assertEqual(gemm[14][1], 'of:=IF(AND(ISNUMBER([.C3]);ISNUMBER([.I3]);[.I3]<>0);[.C3]/[.I3];"")')
        self.assertEqual([c[0] for c in lu[10:]], [1.0, 100.0, "", 2.0, 50.0])
        # lu is sequential with Pluto: left out of the means over Pluto only
        self.assertEqual([round(c[0], 9) for c in mean[11:]], [4.0, 3.0, 1.0, 8.0])
        self.assertIn("Pluto", mean[11][2])
        self.assertNotIn("Pluto", mean[13][2])

    def test_ods_rectangular_without_volume_guided(self):
        self.write("2026-01-01", "pb-pesto-rect", "gemm", time=1.0, schedule="static")
        self.write("2026-01-01", "pb-pluto", "gemm", time=2.0, schedule="static")
        top, _, gemm, _ = self.ods()["pb xl"]
        self.assertEqual([c[0] for c in top if c[0]], ["Pluto static", "Rectangular static",
                                                       "Rectangular static: speedup over pluto static"])
        self.assertEqual(gemm[6][0], 2.0)

    def mark_sequential(self, bench):
        """A summary of loadbalance.py: Pluto static found no parallel loop."""
        path = self.dir / "lb" / "2026-01-02" / "pb" / "xl" / "pb-pluto" / f"{bench}_static" / "summary.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "entry": {"suite": "pb", "size": "xl", "experiment": "pb-pluto", "bench": bench,
                      "schedule": "static", "tool": "pluto"},
            "variants": {"volume": {"error": "StepAwkLoadBalance: " + res.NO_PARALLEL_LOOP}},
        }))

    def test_ods_geomean_leaves_out_sequential_codes(self):
        for bench, pluto in (("gemm", 2.0), ("heat-3d", 8.0), ("lu", 100.0)):
            self.write("2026-01-01", "pb-pesto", bench, time=1.0)
            self.write("2026-01-01", "pb-pluto", bench, time=pluto, schedule="static")
        self.mark_sequential("lu")
        _, _, gemm, heat, lu, mean = self.ods("--loadbalance-dir", str(self.dir / "lb"))["pb xl"]
        self.assertEqual([r[7][0] for r in (gemm, heat, lu)], [2.0, 8.0, 100.0])
        self.assertIn("sequential", lu[2][2])
        self.assertAlmostEqual(mean[7][0], 4.0)
        self.assertNotIn("H5", mean[7][1])

    def test_benchmarks_removed_from_the_config_are_ignored(self):
        self.write("2026-01-01", "pb-pluto", "gemm", time=1.0, schedule="static")
        self.write("2026-01-01", "pb-pluto", "removed", time=1.0, schedule="static")
        self.write("2026-01-01", "pb-unknown", "removed", time=1.0)
        config = res.article.load_config(self.config)
        self.assertEqual([(r.experiment, r.bench) for r in res.scan(self.results, config)],
                         [("pb-pluto", "gemm"), ("pb-unknown", "removed")])

    def test_run_since(self):
        old = self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        new = self.write("2026-01-05", "pb-pesto", "gemm", time=2.0)
        runs = [res.load_result(p, self.results, []) for p in (old, new)]
        best = lambda rs, policy="best": [e.chosen.time for e in res.build_entries(rs, policy, False)]  # noqa: E731
        self.assertEqual(best(runs), [1.0])
        with unittest.mock.patch.dict(res.RUN_SINCE, {("pb", "xl", "pb-pesto", "gemm"): "2026-01-05"}):
            self.assertEqual(best(runs), [2.0])
            self.assertEqual(best(runs[:1]), [1.0])  # nothing else, e.g. --date 2026-01-01
            self.assertEqual(best(runs, "all"), [1.0, 2.0])

    def test_ods_timeout_gives_no_speedup(self):
        self.write("2026-01-01", "pb-pluto", "gemm", schedule="static", timeouts=4, timeout=10)
        self.write("2026-01-01", "pb-pesto", "gemm", time=2.0)
        self.write("2026-01-01", "pb-pluto", "lu", schedule="static", time=2.0)
        self.write("2026-01-01", "pb-pesto", "lu", timeouts=4, timeout=7)
        _, _, gemm, lu, _ = self.ods()["pb xl"]
        # category, bench, pluto (time, size), pesto (time, size), best volume-guided, speedup
        self.assertEqual([gemm[i][0] for i in (2, 4, 6, 7)], [">10 s", 2.0, 2.0, ""])
        self.assertEqual([lu[i][0] for i in (2, 4, 6, 7)], [2.0, ">7 s", "", ""])

    def test_ods_speedup_style(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        self.write("2026-01-01", "pb-pluto", "gemm", time=2.0, schedule="static")
        self.write("2026-01-01", "pb-pesto", "gemm", size="xl2", time=1.0)
        self.write("2026-01-01", "pb-pluto", "gemm", size="xl2", time=2.0, schedule="static")
        self.ods()
        with zipfile.ZipFile(self.dir / "out.ods") as z:
            root = ET.fromstring(z.read("content.xml"))
            styles = z.read("styles.xml").decode()
        style_attr = f"{{{ODS_NS['table']}}}style-name"
        tables = list(root.iter(f"{{{ODS_NS['table']}}}table"))
        self.assertEqual(len(tables), 2)
        for index, table in enumerate(tables):
            _, _, gemm, _ = list(table.iter(f"{{{ODS_NS['table']}}}table-row"))
            self.assertEqual(list(gemm)[-1].get(style_attr), f"speedup{index}")
        # LibreOffice applies a style's conditions only on the sheet of their base cell
        maps = {(m.get(f"{{{STYLE_NS}}}condition"), m.get(f"{{{STYLE_NS}}}apply-style-name"),
                 m.get(f"{{{STYLE_NS}}}base-cell-address"))
                for m in root.iter(f"{{{STYLE_NS}}}map")}
        self.assertEqual(maps, {(cond, target, f"'pb {size}'.A1")
                                for cond, target in (("cell-content()>1", "Good"), ("cell-content()<1", "Bad"))
                                for size in ("xl", "xl2")})
        self.assertIn('style:name="Good"', styles)
        self.assertIn('style:name="Bad"', styles)

    def test_ods_long_view(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.5)
        (header, row) = self.ods("--view", "long")["runs"]
        self.assertEqual(header[0][0], "suite")
        self.assertIn(1.5, [c[0] for c in row])
        self.assertIn("2026-01-01", [c[0] for c in row])

    def test_ods_output_checks(self):
        self.write("2026-01-01", "pb-pesto", "gemm", time=1.0)
        rc, _, err = self.run_main("--format", "ods")
        self.assertEqual(rc, 2)
        self.assertIn("--output", err)
        protected = self.dir / "data_article.ods"
        rc, _, err = self.run_main("--format", "ods", "-o", str(protected), "--force")
        self.assertEqual(rc, 2)
        self.assertIn("refusing", err)
        self.assertFalse(protected.exists())
        existing = self.dir / "existing.ods"
        existing.write_text("keep")
        rc, _, err = self.run_main("--format", "ods", "-o", str(existing))
        self.assertEqual(rc, 2)
        self.assertEqual(existing.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
