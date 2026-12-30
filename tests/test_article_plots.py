"""scripts/article/plots.py: the values behind the figures (almost nothing is drawn)."""

import contextlib
import csv
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import unittest.mock

from pathlib import Path

from support import ROOT

SCRIPT = ROOT / "scripts" / "article" / "plots.py"
_spec = importlib.util.spec_from_file_location("article_plots", SCRIPT)
plots = importlib.util.module_from_spec(_spec)
sys.modules["article_plots"] = plots
_spec.loader.exec_module(plots)

CONFIG = """
[defaults]
results_dir = "{results}"

[suite.pb]
root = "/pb"
pluto_schedules = ["static", "dynamic"]
sizes.xl2 = {{}}
sizes.xl = {{}}

[experiment.pb-pesto-hybrid]
suite = "pb"
tool = "pesto"
benchmarks = ["la/gemm", "la/lu"]

[experiment.pb-pesto-atiling]
suite = "pb"
tool = "pesto"
benchmarks = ["la/gemm"]

[experiment.pb-pesto-tpz]
suite = "pb"
tool = "pesto"
benchmarks = ["st/heat"]

[experiment.pb-pesto-rect]
suite = "pb"
tool = "pesto"
schedules = ["static", "dynamic"]
benchmarks = ["la/gemm", "la/lu"]

[experiment.pb-pluto]
suite = "pb"
tool = "pluto"
benchmarks = ["la/gemm", "la/lu", "st/heat"]
"""


class PlotsTest(unittest.TestCase):
    """A fake results tree."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        config = self.dir / "c.toml"
        config.write_text(CONFIG.format(results=self.dir / "results"))
        self.config = plots.article.load_config(config)

    def write(self, exp, bench, time=None, *, schedule=None, date="2026-12-20", sweep=None, params=None):
        """One finetune result of size xl; without time, every configuration timed out."""
        params = params or {"T": 8}
        stem = bench + (f"_{schedule}" if schedule else "")
        path = self.dir / "results" / date / "pb" / "xl" / exp / f"{stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if sweep is None:
            sweep = [(params, time)]
        best = {"params": params, "trimmed_mean": time} if time else None
        path.write_text(json.dumps({
            "options": {"pluto": {"enabled": schedule is not None}, "force_omp_schedule": schedule,
                        "timeout": 10},
            "sweep": [{"params": q, "time": t, "error": None if t else "Timeout expired"} for q, t in sweep],
            "perf": [{"params": params, "trimmed_mean": time, "stddev_pct": 1.0}] if time else [],
            "comparison": {"runs": []},
            "best": best,
            "best_correct": best,
        }))

    def panel(self, *argv, tiling="rect"):
        """The xl panel of a tiling."""
        args = plots.parse_args(["time", "-z", "xl", "--loadbalance-dir", str(self.dir / "lb"), *argv])
        (panel,) = [p for p in plots.load_panels(self.config, args) if p.tiling == tiling]
        return panel

    def test_panel_covers_every_benchmark_and_version(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "lu", schedule="static")
        p = self.panel()
        self.assertEqual(p.versions, ["pesto", "static", "dynamic"])
        self.assertEqual(p.benches, ["gemm", "lu"])
        self.assertEqual(p.cells["gemm", "pesto"].time, 1.0)
        self.assertEqual(p.cells["lu", "static"].status, plots.TIMEOUT)
        self.assertEqual(p.cells["lu", "pesto"].status, plots.MISSING)

    def test_a_group_per_tiling(self):
        self.write("pb-pesto-tpz", "heat", 1.0)
        self.write("pb-pluto", "heat", 3.0, schedule="static")
        p = self.panel(tiling="tpz")
        self.assertEqual((p.group, p.benches), ("pb-tpz", ["heat"]))
        self.assertEqual(plots.speedups(p, "static"), {"heat": 3.0})
        self.assertEqual(self.panel().group, "pb-rect")
        args = plots.parse_args(["time", "-b", "gemm"])  # no empty tpz panel
        self.assertEqual({q.group for q in plots.load_panels(self.config, args)}, {"pb-rect"})

    def test_a_suite_without_tilings_is_one_group(self):
        experiments = self.config["experiment"]
        for name in ("pb-pesto-atiling", "pb-pesto-tpz"):
            del experiments[name]
        experiments["pb-pesto"] = experiments.pop("pb-pesto-hybrid")
        p = self.panel(tiling="")
        self.assertEqual((p.group, p.benches), ("pb", ["gemm", "lu", "heat"]))

    def test_sizes_are_drawn_from_small_to_large(self):
        panels = plots.load_panels(self.config, plots.parse_args(["time"]))
        self.assertEqual([(p.tiling, p.size) for p in panels],
                         [("rect", "xl"), ("rect", "xl2"), ("tpz", "xl"), ("tpz", "xl2")])

    def test_pesto_is_the_fastest_experiment_as_in_the_spreadsheet(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pesto-atiling", "gemm", 0.5)
        self.write("pb-pluto", "gemm", 2.0, schedule="static")
        p = self.panel()
        self.assertEqual((p.cells["gemm", "pesto"].time, p.cells["gemm", "pesto"].experiment),
                         (0.5, "pb-pesto-atiling"))
        self.assertEqual(plots.speedups(p, "static"), {"gemm": 4.0})
        self.write("pb-pesto-atiling", "gemm")  # timed out: the hybrid is left
        self.assertEqual(self.panel().cells["gemm", "pesto"].experiment, "pb-pesto-hybrid")

    def test_every_pesto_experiment_of_the_article_is_drawn(self):
        """The spreadsheet takes the best of all of them."""
        experiments = plots.article.load_config(plots.article.DEFAULT_CONFIG)["experiment"]
        self.assertEqual([n for n, e in experiments.items()
                          if e["tool"] == "pesto" and not plots.is_pesto(n, e)], ["polybench-pesto-rect"])

    def test_rectangular_baseline_is_apart(self):
        """Drawn beside Pesto, never as Pesto, and only where some size of the group was measured."""
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", 4.0, schedule="static")
        self.assertEqual(self.panel().versions, ["pesto", "static", "dynamic"])
        self.write("pb-pesto-rect", "gemm", 0.5, schedule="static")
        p = self.panel()
        self.assertEqual(p.versions, ["pesto", "static", "dynamic", "rect static", "rect dynamic"])
        self.assertEqual((p.cells["gemm", "pesto"].time, p.cells["gemm", "static"].time), (1.0, 4.0))
        self.assertEqual(plots.speedups(p, "rect static"), {"gemm": 0.5})
        self.assertEqual(p.cells["gemm", "rect dynamic"].status, plots.MISSING)
        self.assertEqual(self.panel(tiling="tpz").versions, ["pesto", "static", "dynamic"])
        args = plots.parse_args(["time"])
        self.assertEqual({len(q.versions) for q in plots.load_panels(self.config, args) if q.tiling == "rect"}, {5})

    def test_versions_of_a_figure(self):
        self.write("pb-pesto-rect", "gemm", 0.5, schedule="static")
        fig = plots.Figures.__new__(plots.Figures)
        fig.args = plots.parse_args(["time"])
        p = self.panel()
        self.assertEqual(fig.versions(p), ["pesto", "static", "dynamic"])
        self.assertEqual(fig.versions(p, rectangular=True), p.versions)
        fig.args = plots.parse_args(["time", "--schedule", "static"])
        self.assertEqual(fig.versions(p, rectangular=True), ["pesto", "static", "rect static"])

    def test_labels(self):
        self.assertEqual([plots.label(v) for v in ("pesto", "rect static", "static")],
                         ["Pesto, volume-guided", "Pesto, rectangular static", "Pluto static"])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs matplotlib")
    def test_time_and_speedup_draw_the_baseline(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", 4.0, schedule="static")
        self.write("pb-pesto-rect", "gemm", 2.0, schedule="static")
        out = self.dir / "out"
        config = self.dir / "c.toml"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(plots.main(["time", "speedup", "-c", str(config), "-z", "xl", "-b", "gemm",
                                         "--loadbalance-dir", str(self.dir / "lb"), "-o", str(out)]), 0)
        rows = {}
        for kind in ("time", "speedup"):
            with (out / kind / "data" / "pb-rect-xl.csv").open(encoding="utf-8") as f:
                rows[kind] = list(csv.DictReader(f))
        self.assertEqual({r["version"]: r["time_s"] for r in rows["time"]},
                         {"pesto": "1.0", "static": "4.0", "dynamic": "", "rect static": "2.0", "rect dynamic": ""})
        self.assertEqual({r["baseline"]: r["speedup"] for r in rows["speedup"] if r["bench"] == "gemm"},
                         {"static": "4.0", "dynamic": "", "rect static": "2.0", "rect dynamic": ""})

    @staticmethod
    def summary(exp, params=None, **content):
        return {"entry": {"suite": "pb", "size": "xl", "experiment": exp, "bench": "gemm",
                          "schedule": None, "params": params or {"T": 8}}, **content}

    def test_overheads(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        hybrid = self.summary("pb-pesto-hybrid", forms={"best": {"median": {"share_sum": 0.1}}})
        failed = self.summary("pb-pesto-atiling", forms={}, error="no source")
        exact = self.summary("pb-pesto-atiling", forms={"exact": {}, "dichotomy": {}})
        found = plots.overheads(self.panel(), [hybrid, failed, exact], self.config)
        self.assertEqual(found, {"gemm": ({"share_sum": 0.1}, False)})
        self.write("pb-pesto-atiling", "gemm", 0.5)  # same parameters, but another code
        self.assertTrue(plots.overheads(self.panel(), [hybrid], self.config)["gemm"][1])
        atiling = self.summary("pb-pesto-atiling", forms={"best": {"median": {"share_sum": 0.2}}})
        for order in ([hybrid, atiling], [atiling, hybrid]):
            self.assertEqual(plots.overheads(self.panel(), order, self.config),
                             {"gemm": ({"share_sum": 0.2}, False)})

    def test_maxcuts(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        s = self.summary(
            "pb-pesto-hybrid",
            times={"script": {"median": 2.0, "times": [1.0, 2.0, 3.0]},
                   "trahrhe": {"median": 3.0, "times": [3.0, 3.0, 3.0]}},
            calls={"script": {"share": 0.0}, "trahrhe": {"share": 0.25}})
        x = plots.maxcuts(self.panel(), [s], self.config)["gemm"]
        self.assertEqual((x.ratio, x.low, x.high), (1.5, 3 / 2.5, 3 / 1.5))
        self.assertEqual((x.share["trahrhe"], x.stale), (0.25, False))
        self.assertEqual(plots.maxcuts(self.panel(), [s | {"error": "outputs differ"}], self.config), {})

    def test_best_pluto(self):
        cells = {("a", "static"): plots.Cell(plots.OK, 2.0), ("a", "dynamic"): plots.Cell(plots.OK, 1.0),
                 ("b", "static"): plots.Cell(plots.TIMEOUT), ("b", "dynamic"): plots.Cell()}
        panel = plots.Panel("pb", "xl", ["pesto", "static", "dynamic"], ["a", "b"], cells)
        self.assertEqual(plots.best_pluto(panel, "a", ["static", "dynamic"]), "dynamic")
        self.assertEqual(plots.best_pluto(panel, "a", ["static"]), "static")
        self.assertIsNone(plots.best_pluto(panel, "b", ["static", "dynamic"]))

    def test_old_dates_are_ignored(self):
        self.write("pb-pesto-hybrid", "gemm", 0.1, date="2026-12-13")
        self.assertEqual(self.panel().cells["gemm", "pesto"].status, plots.MISSING)
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.assertEqual(self.panel().cells["gemm", "pesto"].time, 1.0)
        self.assertEqual(self.panel("--since", "2026-12-01").cells["gemm", "pesto"].time, 0.1)

    def test_ablation_pairs_hybrid_and_full_algebraic(self):
        args = plots.parse_args(["ablation"])
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pesto-hybrid", "lu", 1.0)
        self.assertEqual(plots.ablation(self.config, args), [])
        self.write("pb-pesto-atiling", "gemm", 1.5)
        ((panel, cells),) = plots.ablation(self.config, args)
        self.assertEqual(panel.size, "xl")
        self.assertEqual({b: (h.time, f.time) for b, (h, f) in cells.items()}, {"gemm": (1.0, 1.5)})

    def test_speedup_is_above_one_when_pesto_is_faster(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", 4.0, schedule="static")
        self.write("pb-pesto-hybrid", "lu", 2.0)
        self.write("pb-pluto", "lu", 1.0, schedule="static")
        self.assertEqual(plots.speedups(self.panel(), "static"), {"gemm": 4.0, "lu": 0.5})

    def test_no_speedup_from_a_timeout(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", schedule="static")
        self.write("pb-pesto-tpz", "heat")
        self.write("pb-pluto", "heat", 1.0, schedule="static")
        for tiling in ("rect", "tpz"):
            self.assertEqual(plots.speedups(self.panel(tiling=tiling), "static"), {})

    def test_code_without_a_parallel_loop(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", 9.0, schedule="static")
        path = self.dir / "lb" / "2026-12-28" / "pb" / "xl" / "pb-pluto" / "gemm_static" / "summary.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "entry": {"suite": "pb", "size": "xl", "experiment": "pb-pluto", "bench": "gemm",
                      "schedule": "static", "tool": "pluto", "params": {"T": 8}},
            "variants": {"volume": {"error": "StepAwkLoadBalance: " + plots.res.NO_PARALLEL_LOOP}},
        }))
        p = self.panel()
        self.assertTrue(p.cells["gemm", "static"].sequential)
        self.assertFalse(p.cells["gemm", "pesto"].sequential)
        self.assertEqual(plots.speedups(p, "static"), {"gemm": 9.0})  # still drawn
        self.assertEqual(plots.balances(p, ["static"], [], self.config)["gemm", "static"].status,
                         plots.SEQUENTIAL)
        self.assertEqual(plots.load_sweeps(p, ["pesto", "static"], 0), {})

    def test_message_of_the_instrumentation(self):
        """The text that marks a code as not parallelized is the one of tools/loadbalance."""
        source = (ROOT / "tools" / "loadbalance" / "instrument.py").read_text(encoding="utf-8")
        self.assertIn(plots.res.NO_PARALLEL_LOOP, source)

    def test_run_since(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0, date="2026-12-20")
        self.write("pb-pesto-hybrid", "gemm", 2.0, date="2026-12-28")
        self.assertEqual(self.panel().cells["gemm", "pesto"].time, 1.0)
        with unittest.mock.patch.dict(
                plots.res.RUN_SINCE, {("pb", "xl", "pb-pesto-hybrid", "gemm"): "2026-12-28"}):
            self.assertEqual(self.panel().cells["gemm", "pesto"].time, 2.0)

    def test_thread_times(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", 1.0, schedule="static")
        entry = {"suite": "pb", "size": "xl", "experiment": "pb-pesto-hybrid", "bench": "gemm",
                 "schedule": None, "params": {"T": 8}}
        summary = {"date": "2026-12-28", "entry": entry, "variants": {"time": {"thread_time": [1.0, 0.0]}}}
        path = plots.lb.entry_dir(self.dir, "2026-12-28", entry) / "likwid-regions_CLOCK.csv"
        path.parent.mkdir(parents=True)
        path.write_text("".join(
            f"TABLE,Region {name},Group 1 Raw,CLOCK,1\nRegion Info,HWThread 0,HWThread 1\n"
            f"RDTSC Runtime [s],{a},{b}\n" for name, a, b in (("r0", 0.5, 0.25), ("r1", 1.0, 0))))

        def times(source, s=summary):
            return plots.thread_times(self.panel(), ["pesto", "static"], [s], self.config, source, self.dir)

        self.assertEqual(times("time"), {("gemm", "pesto"): [1.0, 0.0]})
        self.assertEqual(times("likwid"), {("gemm", "pesto"): [1.5, 0.25]})  # summed over the nests
        self.assertEqual(times("time", summary | {"variants": {"time": {"median": {}}}}), {})
        path.unlink()
        self.assertEqual(times("likwid"), {})

    def test_box_whiskers_are_the_extreme_threads(self):
        self.assertEqual(plots.box_stats([0.0, 1.0, 2.0, 3.0, 100.0]),
                         {"whislo": 0.0, "q1": 1.0, "med": 2.0, "q3": 3.0, "whishi": 100.0})

    def test_a_folder_per_figure(self):
        fig = plots.Figures.__new__(plots.Figures)
        fig.args = plots.parse_args(["time", "-o", str(self.dir / "out")])
        fig.plt = unittest.mock.Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            fig.save(unittest.mock.Mock(), "time", "npdp-l", ["a"], [[None], [1]])
        self.assertEqual((self.dir / "out" / "time" / "data" / "npdp-l.csv").read_text(), "a\n\"\"\n1\n")

    def test_one_file_per_size_and_one_for_all(self):
        fig = plots.Figures.__new__(plots.Figures)  # no matplotlib
        a, b = (plots.Panel("pb", z, [], [], {}) for z in ("xl", "xl2"))
        fig.panels = [a, b]
        self.assertEqual(fig.files(), [("pb", "pb", [a, b]), ("pb-xl", "pb", [a]), ("pb-xl2", "pb", [b])])
        fig.panels = [a]
        self.assertEqual(fig.files(), [("pb-xl", "pb", [a])])
        fig.panels = [plots.Panel("pb", "xl", [], [], {}, t) for t in ("rect", "tpz")]
        self.assertEqual([name for name, _, _ in fig.files()], ["pb-rect-xl", "pb-tpz-xl"])

    def test_tuning_curves_of_the_smallest_and_largest_sizes(self):
        """One column per group, a single size in each; nothing if a group has only one size."""
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        args = plots.parse_args(["tuning-curve", "--loadbalance-dir", str(self.dir / "lb")])
        groups = {}
        for p in plots.load_panels(self.config, args):
            groups.setdefault(p.group, []).append(p)
        ranks = plots.Figures.size_ranks(groups)
        self.assertEqual(
            {name: [[(p.group, p.size) for p in column] for column in columns]
             for name, columns in ranks.items()},
            {"small": [[("pb-rect", "xl")], [("pb-tpz", "xl")]],
             "large": [[("pb-rect", "xl2")], [("pb-tpz", "xl2")]]},
        )
        self.assertEqual(plots.Figures.size_ranks({g: p[:1] for g, p in groups.items()}), {})

    def test_geomean(self):
        self.assertAlmostEqual(plots.geomean([4.0, 0.25]), 1.0)
        self.assertAlmostEqual(plots.geomean([2.0, 8.0]), 4.0)
        self.assertIsNone(plots.geomean([]))

    def test_share_counts_stopped_configurations(self):
        sweep = plots.Sweep([({"T": 2}, None), ({"T": 4}, 1.0), ({"T": 8}, 1.1), ({"T": 16}, 1.4)])
        self.assertEqual(sweep.share(0), 25)
        self.assertEqual(sweep.share(10), 50)
        self.assertEqual(sweep.share(50), 75)

    def test_sweeps_need_every_version_and_only_pluto_is_trimmed(self):
        points = [({"T": 2}, 1.0), ({"T": 8}, 2.0), ({"T": 16}, None)]
        self.write("pb-pesto-hybrid", "gemm", 1.0, sweep=points)
        self.write("pb-pluto", "gemm", 1.0, schedule="static", sweep=points)
        self.write("pb-pesto-hybrid", "lu", 1.0, sweep=points)
        sweeps = plots.load_sweeps(self.panel(), ["pesto", "static"], 8)
        self.assertEqual(list(sweeps), ["gemm"])
        self.assertEqual(len(sweeps["gemm"]["pesto"].points), 3)
        self.assertEqual(sweeps["gemm"]["static"].points, [({"T": 8}, 2.0), ({"T": 16}, None)])
        self.assertEqual(sweeps["gemm"]["static"].best, 2.0)

    def test_timeout_that_hides_close_configurations_is_reported(self):
        self.write("pb-pesto-hybrid", "gemm", 8.0)  # 1.5 x 8 s > 10 s
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            plots.load_sweeps(self.panel(), ["pesto"], 0)
        self.assertIn("gemm pesto", err.getvalue())

    def test_partial_balances(self):
        self.write("pb-pesto-hybrid", "gemm", 1.0)
        self.write("pb-pluto", "gemm", 1.0, schedule="static")
        self.write("pb-pesto-hybrid", "lu", 1.0)
        self.write("pb-pluto", "lu", schedule="static")

        def summary(exp, bench, schedule, params, volume):
            return {
                "entry": {"suite": "pb", "size": "xl", "experiment": exp, "bench": bench,
                          "schedule": schedule, "params": params},
                "variants": {"volume": {"median": {"balance_volume": volume, "util64_volume": 0.4,
                                                   "uncounted": 2}}},
            }

        data = plots.balances(self.panel(), ["pesto", "static"], [
            summary("pb-pesto-hybrid", "gemm", None, {"T": 8}, 0.9),
            summary("pb-pesto-atiling", "gemm", None, {"T": 8}, 0.1),
            summary("pb-pluto", "gemm", "static", {"T": 4}, 0.5),
        ], self.config)
        pesto, static = data["gemm", "pesto"], data["gemm", "static"]
        self.assertEqual((pesto.status, pesto.volume, pesto.time, pesto.util_volume), ("ok", 0.9, None, 0.4))
        self.assertTrue(pesto.uncounted)
        self.assertFalse(pesto.stale)
        self.assertTrue(static.stale)  # measured on T=4, the best is T=8
        self.assertEqual(data["lu", "pesto"].status, plots.MISSING)
        self.assertEqual(data["lu", "static"].status, plots.TIMEOUT)


SCALING = """
[defaults]
results_dir = "{results}"

[suite.pb]
root = "/pb"
pluto_schedules = ["static", "dynamic"]
sizes.t1 = {{}}
sizes.t4 = {{}}
sizes.t16 = {{}}

[experiment.pb-sequential]
suite = "pb"
tool = "pesto"
benchmarks = ["la/syr2k", "la/gemm"]

[experiment.pb-pesto-hybrid]
suite = "pb"
tool = "pesto"
benchmarks = ["la/syr2k", "la/gemm"]

[experiment.pb-pesto-atiling]
suite = "pb"
tool = "pesto"
benchmarks = ["la/syr2k"]

[experiment.pb-pluto]
suite = "pb"
tool = "pluto"
benchmarks = ["la/syr2k", "la/gemm"]
"""


class ScalingTest(unittest.TestCase):
    """The scaling figure: sizes are thread counts."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        config = self.dir / "c.toml"
        config.write_text(SCALING.format(results=self.dir / "results"))
        self.config = plots.article.load_config(config)

    def write(self, size, exp, stem, time):
        path = self.dir / "results" / "2026-12-31" / "pb" / size / exp / f"{stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        best = {"params": {}, "trimmed_mean": time} if time else None
        schedule = stem.split("_")[1] if "_" in stem else None
        path.write_text(json.dumps({
            "options": {"pluto": {"enabled": schedule is not None}, "force_omp_schedule": schedule},
            "sweep": [{"params": {}, "time": time, "error": None if time else "Timeout expired"}],
            "perf": [], "comparison": {"runs": []}, "best": best, "best_correct": best,
        }))

    def scalings(self, *argv):
        args = plots.parse_args(["scaling", "--loadbalance-dir", str(self.dir / "lb"), *argv])
        return plots.scalings(self.config, args)

    def test_every_version_is_compared_with_the_sequential_code(self):
        self.write("t1", "pb-sequential", "syr2k", 8.0)
        self.write("t1", "pb-pesto-hybrid", "syr2k", 4.0)
        self.write("t16", "pb-pesto-hybrid", "syr2k", 0.5)
        self.write("t16", "pb-pesto-atiling", "syr2k", 0.25)
        self.write("t16", "pb-pluto", "syr2k_static", 1.0)
        self.write("t4", "pb-pluto", "syr2k_static", None)
        with contextlib.redirect_stderr(io.StringIO()):
            (s,) = self.scalings()
        self.assertEqual(list(s.cells), ["pesto", plots.FULL_ALGEBRAIC, "static"])  # no dynamic result
        self.assertEqual(list(s.cells["pesto"]), [1, 4, 16])  # by thread count, not by name
        self.assertEqual([s.speedup("pesto", n) for n in (1, 4, 16)], [2.0, None, 16.0])
        self.assertEqual(s.speedup(plots.FULL_ALGEBRAIC, 16), 32.0)
        self.assertEqual(s.speedup("static", 16), 8.0)
        self.assertEqual(s.cells["static"][4].status, plots.TIMEOUT)

    def test_size_filter_keeps_the_reference(self):
        self.write("t1", "pb-sequential", "syr2k", 8.0)
        self.write("t16", "pb-pesto-hybrid", "syr2k", 0.5)
        (s,) = self.scalings("-z", "t16")
        self.assertEqual(s.speedup("pesto", 16), 16.0)

    def test_no_speedup_without_the_sequential_time(self):
        self.write("t16", "pb-pesto-hybrid", "gemm", 1.0)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.scalings(), [])
        self.assertIn("gemm left out", err.getvalue())

    def test_uses_the_scaling_config_with_the_article_one(self):
        args = plots.parse_args(["scaling", "-z", "xl", "--results-dir", "/elsewhere"])
        config, used = plots.scaling_source(plots.article.load_config(args.config), args)
        self.assertEqual(config["defaults"]["results_dir"], "results/scaling")
        self.assertEqual((used.size, used.results_dir), ([], None))
        self.assertIs(plots.scaling_source(self.config, args)[1], args)


if __name__ == "__main__":
    unittest.main()
