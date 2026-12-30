"""scripts/article/run.py: config layering, command generation and filters."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

from pathlib import Path

from support import FIXTURES, ROOT

SCRIPT = ROOT / "scripts" / "article" / "run.py"
_spec = importlib.util.spec_from_file_location("article_run", SCRIPT)
run_mod = importlib.util.module_from_spec(_spec)
sys.modules["article_run"] = run_mod
_spec.loader.exec_module(run_mod)

CC = shutil.which(os.environ.get("CC", "")) or shutil.which("gcc") or shutil.which("cc")
ENV = {
    "POLYBENCH_DIR": "/pb",
    "NPDP_DIR": "/npdp",
    "PLUTO_BIN": "/opt/polycc",
    "CC": "gcc",
}


def expand(config, env=None, **filters):
    return run_mod.expand(config, run_mod.Filters(**filters), env or ENV, "2026-01-01")


def option(argv, name, count=1):
    """Values following option `name` (first occurrence)."""
    i = argv.index(name)
    return argv[i + 1] if count == 1 else argv[i + 1 : i + 1 + count]


def option_eq(argv, name):
    """Value of a `--name=value` argument."""
    return next(a.split("=", 1)[1] for a in argv if a.startswith(name + "="))


def params(argv):
    return {argv[i + 1]: argv[i + 2] for i, a in enumerate(argv) if a == "--param"}


class ScalingConfigTest(unittest.TestCase):
    """experiments/scaling.toml: the sizes are thread counts."""

    THREADS = (1, 4, 16, 32, 64)

    @classmethod
    def setUpClass(cls):
        cls.runs = expand(run_mod.load_config(run_mod.ROOT / "experiments" / "scaling.toml"))

    def test_env_file_has_the_thread_count_of_the_size(self):
        self.assertEqual({r.size for r in self.runs}, {f"t{p}" for p in self.THREADS})
        for r in self.runs:
            env = Path(r.argv[r.argv.index("--env") + 1]).read_text(encoding="utf-8")
            self.assertIn(f"OMP_NUM_THREADS={r.size[1:]}\n", env)

    def test_sequential_baseline_runs_once_without_parameters(self):
        seq = [r for r in self.runs if r.experiment.endswith("-sequential")]
        self.assertEqual(len(seq), len({r.bench for r in self.runs}))
        for r in seq:
            self.assertEqual((r.size, params(r.argv)), ("t1", {}))

    def test_parallel_tiles_are_a_multiple_of_the_threads(self):
        for r in self.runs:
            if r.tool != "pesto" or r.experiment.endswith("-sequential"):
                continue
            tiles = "DIV0" if r.experiment.endswith(("-hybrid", "-atiling")) else "DIV1"
            self.assertEqual(list(params(r.argv)), ["DIV0", "DIV1", "DIV2"])
            for value in params(r.argv)[tiles].strip("{}").split(","):
                self.assertEqual(int(value) % int(r.size[1:]), 0, r.name)


class RealConfigTest(unittest.TestCase):
    """experiments/article.toml."""

    @classmethod
    def setUpClass(cls):
        cls.config = run_mod.load_config(run_mod.DEFAULT_CONFIG)

    def one(self, **filters):
        runs = expand(self.config, **filters)
        self.assertEqual(len(runs), 1, [r.name for r in runs])
        return runs[0]

    def test_counts(self):
        runs = expand(self.config)
        by_exp = {}
        for r in runs:
            by_exp[r.experiment] = by_exp.get(r.experiment, 0) + 1
        exps = self.config["experiment"]
        self.assertEqual(by_exp["polybench-pesto-hybrid"], 2 * len(exps["polybench-pesto-hybrid"]["benchmarks"]))
        self.assertEqual(by_exp["polybench-pesto-atiling"],
                         2 * len(exps["polybench-pesto-atiling"]["benchmarks"]))
        self.assertEqual(exps["polybench-pesto-rect"]["benchmarks"], exps["polybench-pesto-hybrid"]["benchmarks"])
        self.assertEqual(by_exp["polybench-pesto-rect"], 2 * 3 * 16)
        self.assertEqual(by_exp["polybench-pluto"], 2 * 3 * len(exps["polybench-pluto"]["benchmarks"]))
        self.assertEqual(by_exp["npdp-pluto"], 2 * 3 * 9)
        self.assertEqual(len(runs), sum(by_exp.values()))

    def test_polybench_pesto_command(self):
        r = self.one(experiments=["polybench-pesto-hybrid"], benches=["gemm"], sizes=["xl2"])
        a = r.argv
        self.assertEqual(a[2:4], ["/pb/utilities/polybench.c", "/pb/linear-algebra/blas/gemm/gemm.hybrid.c"])
        self.assertEqual(option(a, "-I"), "/pb/utilities")
        self.assertEqual(option_eq(a, "--compiler-extra-flags"), "-lm -DPOLYBENCH_TIME -DXL2_DATASET")
        self.assertEqual(option(a, "--output-dump-baseline", 2),
                         ["/pb/utilities/polybench.c", "/pb/linear-algebra/blas/gemm/gemm.c"])
        self.assertEqual(option(a, "--timeout"), "10")
        self.assertEqual((option(a, "--perf-nrun"), option(a, "--perf-nmedianrun")), ("40", "20"))
        self.assertEqual(params(a), {"DIV0": "{64,96,128}", "DIV1": "[8,512,pow2]", "DIV2": "[2,512,pow2]"})
        self.assertNotIn("--pluto", a)
        self.assertNotIn("--force-omp-schedule", a)
        self.assertTrue(r.json.as_posix().endswith("2026-01-01/polybench/xl2/polybench-pesto-hybrid/gemm.json"))

    def test_no_div2_for_2d_kernels(self):
        r = self.one(experiments=["polybench-pesto-hybrid"], benches=["atax"], sizes=["xl"])
        self.assertNotIn("DIV2", params(r.argv))
        self.assertEqual(option(r.argv, "--timeout"), "10")

    def test_polybench_pesto_atiling_command(self):
        r = self.one(experiments=["polybench-pesto-atiling"], benches=["gemm"], sizes=["xl2"])
        a = r.argv
        self.assertEqual(a[3], "/pb/linear-algebra/blas/gemm/gemm.pesto.c")
        self.assertEqual(option(a, "--timeout"), "10")
        self.assertEqual(params(a), {"DIV0": "{64,96,128}", "DIV1": "[2,256,pow2]", "DIV2": "[2,256,pow2]"})
        self.assertNotIn("--force-omp-schedule", a)
        atax = self.one(experiments=["polybench-pesto-atiling"], benches=["atax"], sizes=["xl"])
        self.assertNotIn("DIV2", params(atax.argv))
        deriche = self.one(experiments=["polybench-pesto-atiling"], benches=["deriche"], sizes=["xl"])
        self.assertNotIn("DIV2", params(deriche.argv))

    def test_polybench_pesto_rect_command(self):
        """Tile sizes at every level: the ranges and the schedules of Pluto."""
        exp = "polybench-pesto-rect"
        runs = expand(self.config, experiments=[exp], benches=["gemm"], sizes=["xl2"])
        self.assertEqual([option(r.argv, "--force-omp-schedule") for r in runs], ["static", "dynamic", "guided"])
        sizes = "[2,512,pow2]"
        for r in runs:
            self.assertEqual(r.argv[3], "/pb/linear-algebra/blas/gemm/gemm.rect.c")
            self.assertEqual(params(r.argv), {"DIV0": sizes, "DIV1": sizes, "DIV2": sizes})
            self.assertNotIn("--pluto", r.argv)
        self.assertTrue(runs[1].json.as_posix().endswith("/xl2/polybench-pesto-rect/gemm_dynamic.json"))
        for bench in ("atax", "deriche"):
            for r in expand(self.config, experiments=[exp], benches=[bench], sizes=["xl"]):
                self.assertEqual(params(r.argv), {"DIV0": sizes, "DIV1": sizes})

    def test_polybench_pesto_last_dim_rect_command(self):
        exp = "polybench-pesto-last-dim-rect"
        r = self.one(experiments=[exp], benches=["gemm"], sizes=["xl2"])
        self.assertEqual(r.argv[3], "/pb/linear-algebra/blas/gemm/gemm.ldr.c")
        self.assertEqual(params(r.argv), {"DIV0": "{64,96,128}", "DIV1": "[2,512,pow2]", "DIV2": "[2,512,pow2]"})
        self.assertNotIn("--force-omp-schedule", r.argv)
        for bench in ("atax", "deriche"):
            r = self.one(experiments=[exp], benches=[bench], sizes=["xl"])
            self.assertNotIn("DIV2", params(r.argv))

    def test_npdp_pesto_command(self):
        r = self.one(experiments=["npdp-pesto"], benches=["mcm"], sizes=["xl"])
        a = r.argv
        self.assertEqual(a[2], "/npdp/mcm/mcm.pesto.c")
        self.assertIn("-DN=8000", option_eq(a, "--compiler-extra-flags"))
        self.assertEqual(option_eq(a, "--output-dump-flags"), "-DNPDP_DUMP")
        self.assertIn("--maxcut-instantiate", a)
        maxcut = [a[i + 1] for i, x in enumerate(a) if x == "--maxcut-param"]
        self.assertEqual(maxcut, ["n=8000", "l=0"])
        self.assertEqual(params(a)["DIV2"], "[2,512,pow2]")

    def test_npdp_sizes(self):
        big = self.one(experiments=["npdp-pesto"], benches=["nw"], sizes=["l"])
        self.assertIn("-DN=2000", option_eq(big.argv, "--compiler-extra-flags"))
        self.assertEqual(params(big.argv)["DIV2"], "[16,1024,pow2]")
        small = self.one(experiments=["npdp-pesto"], benches=["knuth"], sizes=["l"])
        self.assertIn("-DN=4000", option_eq(small.argv, "--compiler-extra-flags"))

    def test_pluto_command(self):
        runs = expand(self.config, experiments=["polybench-pluto"], benches=["heat-3d"], sizes=["xl2"])
        self.assertEqual([r.schedule for r in runs], ["static", "dynamic", "guided"])
        a = runs[1].argv
        self.assertEqual(option(a, "--pluto"), "/opt/polycc")
        self.assertEqual(option_eq(a, "--pluto-flags"),
                         "--tile --parallel --nounroll --prevector --diamond-tile --nocloogbacktrack")
        self.assertEqual(option(a, "--force-omp-schedule"), "dynamic")
        self.assertEqual(list(params(a)), ["T0", "T1", "T2", "T3"])
        self.assertTrue(runs[1].log.name == "heat-3d_dynamic.log")

    def test_nocloogbacktrack_only_heat_3d(self):
        r = expand(self.config, experiments=["polybench-pluto"], benches=["jacobi-2d"], sizes=["xl"])[0]
        self.assertNotIn("--nocloogbacktrack", option_eq(r.argv, "--pluto-flags"))
        self.assertNotIn("T3", params(r.argv))

    def test_input_files_for_cholesky_and_lu(self):
        for exp in ("polybench-pesto-tpz", "polybench-pluto"):
            for bench in ("cholesky", "lu"):
                r = expand(self.config, experiments=[exp], benches=[bench], sizes=["xl2"])[0]
                flag = f"-DREAD_FROM_INPUT_FILE={ROOT}/dataset/cholesky_2xl.bin"
                self.assertIn(flag, option_eq(r.argv, "--compiler-extra-flags"))
                self.assertEqual(r.input_files, [ROOT / "dataset" / "cholesky_2xl.bin"])
        gemm = expand(self.config, experiments=["polybench-pluto"], benches=["gemm"], sizes=["xl"])[0]
        self.assertEqual(gemm.input_files, [])

    def test_dataset_dir_override(self):
        r = expand(self.config, env=ENV | {"PB_DATASET_DIR": "/data"},
                   experiments=["polybench-pesto-tpz"], benches=["lu"], sizes=["xl"])[0]
        self.assertEqual(r.input_files, [Path("/data/cholesky_xl.bin")])

    def test_filters(self):
        self.assertEqual(len(expand(self.config, experiments=["polybench-pluto"],
                                    benches=["gemm"], sizes=["xl2"])), 3)
        by_path = expand(self.config, benches=["linear-algebra/blas/gemm"])
        by_name = expand(self.config, benches=["gemm"])
        self.assertEqual([r.name for r in by_path], [r.name for r in by_name])
        self.assertEqual({r.suite for r in expand(self.config, suites=["npdp"])}, {"npdp"})
        static = expand(self.config, experiments=["npdp-pluto"], schedules=["static"])
        self.assertEqual({r.schedule for r in static}, {"static"})

    def test_unknown_filter(self):
        with self.assertRaisesRegex(run_mod.ConfigError, "unknown bench nope"):
            expand(self.config, benches=["nope"])
        with self.assertRaisesRegex(run_mod.ConfigError, "unknown size"):
            expand(self.config, sizes=["huge"])

    def test_missing_env(self):
        with self.assertRaisesRegex(run_mod.ConfigError, "PLUTO_BIN"):
            expand(self.config, env={"POLYBENCH_DIR": "/pb"}, experiments=["polybench-pluto"])
        with self.assertRaisesRegex(run_mod.ConfigError, "NPDP_DIR"):
            expand(self.config, env={"POLYBENCH_DIR": "/pb"}, experiments=["npdp-pesto"])


LAYERED = """
[defaults]
flags = "-DDEF"
timeout = 1
params = { A = "1", B = "1", C = "1" }
extra_args = ["--top-n", "3"]

[suite.s]
root = "/root"
flags = "-DSUITE"
timeout = 2
params = { B = "2" }

[suite.s.sizes.small]
flags = "-DSMALL"
[suite.s.sizes.big]
flags = "-DBIG"

[suite.s.bench.b1]
flags = "-DSUITE_B1"
timeout = 3

[experiment.e]
suite = "s"
tool = "pesto"
benchmarks = ["dir/b1", "dir/b2"]
timeout = { small = 4, big = 5 }
params = { C = "", D = { small = "s", big = "b" } }
pluto_flags_extra = "--x"
source = "{bench}.{size}.c"

[experiment.e.bench.b1]
timeout = 6
params = { A = "6" }
extra_args = "--y {N}"
"""


class LayeringTest(unittest.TestCase):
    def setUp(self):
        self.config = tomllib.loads(LAYERED)
        run_mod.validate(self.config)

    def run_of(self, bench, size):
        return expand(self.config, env={}, benches=[bench], sizes=[size])[0]

    def test_priority_and_append(self):
        r = self.run_of("b1", "small")
        self.assertEqual(r.settings["timeout"], 6)  # experiment.bench wins
        self.assertEqual(r.settings["flags"], ["-DDEF", "-DSUITE", "-DSMALL", "-DSUITE_B1"])
        self.assertEqual(r.settings["extra_args"], ["--top-n", "3", "--y", ""])
        self.assertEqual(r.argv[-4:], ["--top-n", "3", "--y", ""])

    def test_per_size_and_merge(self):
        r = self.run_of("b2", "big")
        self.assertEqual(r.settings["timeout"], 5)  # experiment per size beats suite.bench (other bench)
        self.assertEqual(r.settings["params"], {"A": "1", "B": "2", "D": "b"})  # C removed
        self.assertEqual(r.argv[2], "/root/dir/b2/b2.big.c")
        self.assertEqual(r.settings["flags"], ["-DDEF", "-DSUITE", "-DBIG"])

    def test_suite_bench_beats_suite(self):
        config = tomllib.loads(LAYERED.replace("timeout = { small = 4, big = 5 }", ""))
        r = expand(config, env={}, benches=["b2"], sizes=["small"])[0]
        self.assertEqual(r.settings["timeout"], 2)
        r = expand(config, env={}, benches=["b1"], sizes=["small"])[0]
        self.assertEqual(r.settings["timeout"], 6)

    def test_unknown_key(self):
        bad = tomllib.loads(LAYERED.replace("[experiment.e.bench.b1]", "[experiment.e.bench.b1]\ntimout = 1"))
        with self.assertRaisesRegex(run_mod.ConfigError, "timout"):
            run_mod.validate(bad)

    def test_bench_override_for_unknown_benchmark(self):
        bad = tomllib.loads(LAYERED.replace("[experiment.e.bench.b1]", "[experiment.e.bench.b9]"))
        with self.assertRaisesRegex(run_mod.ConfigError, "b9"):
            run_mod.validate(bad)


@unittest.skipIf(CC is None, "no C compiler found")
class RunnerProcessTest(unittest.TestCase):
    """The runner as a process, on the toy fixture."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = Path(self._dir.name)
        (self.dir / "tmp").mkdir()
        self.config = self.dir / "toy.toml"
        self.config.write_text(f"""
[defaults]
cflags = "-O1"
perf_nrun = 2
perf_nmedianrun = 1
results_dir = "{self.dir / 'results'}"
failures_dir = "{self.dir / 'failures'}"

[suite.toy]
root = "{FIXTURES}"
dump_flags = "-DDUMP"
sizes.a = {{ flags = "-DSIZE_A" }}
sizes.b = {{ flags = "-DSIZE_B" }}

[suite.toy.bench.toy]   # size b reads an input file that does not exist
flags = {{ b = "-DREAD_FROM_INPUT_FILE={{datasets}}/nothing.bin" }}

[experiment.toy-pesto]
suite = "toy"
tool = "pesto"
benchmarks = ["toy"]
params = {{ T0 = "{{1,2}}" }}
""")

    def tearDown(self):
        self._dir.cleanup()

    def runner(self, *args):
        env = dict(os.environ, CC=str(CC), TMPDIR=str(self.dir / "tmp"),
                   PB_DATASET_DIR=str(self.dir / "datasets"))
        return subprocess.run([sys.executable, str(SCRIPT), "-c", str(self.config), *args],
                              capture_output=True, text=True, env=env, check=False)

    def test_dry_run_runs_nothing(self):
        p = self.runner("--dry-run")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("2 runs", p.stdout)
        self.assertIn("missing input file", p.stdout)
        self.assertFalse((self.dir / "results").exists())

    def test_run_and_summary(self):
        p = self.runner("--date", "d")
        # size b fails (missing input file), so the exit code is 1
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("missing input file", p.stdout)
        result = self.dir / "results" / "d" / "toy" / "a" / "toy-pesto" / "toy.json"
        data = json.loads(result.read_text())
        self.assertEqual(data["best_correct"]["params"], {"T0": 1})
        self.assertTrue(result.with_suffix(".log").is_file())
        self.assertRegex(p.stdout, r"ok +toy-pesto a toy +T0=1")
        self.assertIn("1 failed, 1 ok", p.stdout)

        again = self.runner("-z", "a", "--date", "d", "-b", "toy", "--skip-done")
        self.assertEqual(again.returncode, 0, again.stdout)
        self.assertIn("already done", again.stdout)


if __name__ == "__main__":
    unittest.main()
