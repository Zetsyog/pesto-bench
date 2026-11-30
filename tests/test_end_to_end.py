"""Run the finetune script on the toy fixture (needs a C compiler)."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from support import FIXTURES, TOOLS

TOY = FIXTURES / "toy"
CC = shutil.which(os.environ.get("CC", "")) or shutil.which("gcc") or shutil.which("cc")


def finetune_cmd(
    out_dir: Path, params: tuple[str, ...] = ("--param", "T0", "{1,2,3}")
) -> list[str]:
    return [
        sys.executable,
        str(TOOLS / "finetune"),
        str(TOY / "toy.c"),
        "--compiler-bin",
        str(CC),
        "--compiler-cflags=-O1",
        *params,
        "--perf-nrun",
        "3",
        "--perf-nmedianrun",
        "1",
        "--output-dump-baseline",
        str(TOY / "toy_ref.c"),
        "--output-dump-flags=-DDUMP",
        "--save-incorrect",
        str(out_dir / "incorrect"),
        "-o",
        str(out_dir / "r.json"),
        "-o",
        str(out_dir / "r.csv"),
    ]


@unittest.skipIf(CC is None, "no C compiler found")
class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = Path(self._dir.name)
        self.tmp = self.dir / "tmp"
        self.tmp.mkdir()
        self.env = dict(os.environ, TMPDIR=str(self.tmp))
        self.fixture_files = sorted(p.name for p in TOY.iterdir())

    def tearDown(self):
        self._dir.cleanup()

    def run_finetune(self, out_dir: Path, *extra: str, **kwargs) -> subprocess.Popen:
        out_dir.mkdir(exist_ok=True)
        return subprocess.Popen(  # pylint: disable=consider-using-with
            finetune_cmd(out_dir, **kwargs) + list(extra),
            cwd=out_dir,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def check_results(self, out_dir: Path) -> None:
        data = json.loads((out_dir / "r.json").read_text())
        self.assertFalse(data["interrupted"])

        sweep = {r["params"]["T0"]: r for r in data["sweep"]}
        self.assertEqual(sorted(sweep), [1, 2, 3])
        self.assertIsNone(sweep[3]["time"])
        self.assertIn("Build failed", sweep[3]["error"])
        self.assertAlmostEqual(sweep[1]["time"], 0.001)

        self.assertEqual(data["best"]["params"], {"T0": 1})
        self.assertEqual(data["best_correct"]["params"], {"T0": 2})

        runs = {r["params"]["T0"]: r for r in data["comparison"]["runs"]}
        self.assertFalse(runs[1]["equal"])
        self.assertEqual(runs[1]["n_mismatches"], 1)
        self.assertTrue(runs[2]["equal"])

        with open(out_dir / "r.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["T0"] for r in rows], ["1", "2"])
        self.assertEqual([r["correct"] for r in rows], ["false", "true"])

    def test_run(self):
        proc = self.run_finetune(self.dir / "a")
        output, _ = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 0, output)
        self.check_results(self.dir / "a")

        # nothing written next to the sources, no work dir left
        self.assertEqual(sorted(p.name for p in TOY.iterdir()), self.fixture_files)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_saved_incorrect_run(self):
        out = self.dir / "a"
        proc = self.run_finetune(out)
        output, _ = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 0, output)

        experiments = list((out / "incorrect").iterdir())
        self.assertEqual(len(experiments), 1)
        exp = experiments[0]
        self.assertTrue(exp.name.endswith("_toy"))
        self.assertTrue((exp / "baseline" / "baseline.dump.gz").is_file())
        self.assertTrue((exp / "baseline" / "toy_ref.bin").is_file())
        # only the incorrect configuration is saved
        self.assertEqual(sorted(p.name for p in exp.iterdir()), ["T0=1", "baseline"])

        saved = exp / "T0=1"
        for name in ("toy.c", "toy.bin", "output.dump.gz", "info.json", "rerun.sh"):
            self.assertTrue((saved / name).is_file(), name)
        info = json.loads((saved / "info.json").read_text())
        self.assertEqual(info["params"], {"T0": 1})
        self.assertEqual(info["comparison"]["n_mismatches"], 1)
        self.assertEqual(info["mismatches"][0]["got"], "8.50")
        self.assertEqual([c["step"] for c in info["commands"]], ["compile", "run"])
        self.assertTrue(all(str(saved) in c["argv"][-1] or c["step"] == "compile"
                            for c in info["commands"]))

        rerun = subprocess.run(
            [str(saved / "rerun.sh")], capture_output=True, text=True, check=False
        )
        self.assertEqual(rerun.returncode, 1, rerun.stdout + rerun.stderr)
        self.assertIn("1 mismatches", rerun.stdout)

        data = json.loads((out / "r.json").read_text())
        runs = {r["params"]["T0"]: r for r in data["comparison"]["runs"]}
        self.assertEqual(runs[1]["saved_to"], str(saved))
        self.assertIsNone(runs[2]["saved_to"])
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_save_and_load_best(self):
        best = self.dir / "best.json"
        proc = self.run_finetune(self.dir / "a", "--save-best", str(best))
        output, _ = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 0, output)
        saved = json.loads(best.read_text())
        self.assertTrue(saved["complete"])
        self.assertEqual(saved["param_names"], ["T0"])
        self.assertEqual([r["params"] for r in saved["runs"]], [{"T0": 1}, {"T0": 2}])

        # restart without the sweep and without --param
        out = self.dir / "b"
        proc = self.run_finetune(out, "--load-best", str(best), params=())
        output, _ = proc.communicate(timeout=120)
        self.assertEqual(proc.returncode, 0, output)
        self.assertIn("skipping the sweep", output)
        self.assertNotIn("Starting finetuning", output)
        data = json.loads((out / "r.json").read_text())
        self.assertEqual(data["sweep"], [])
        self.assertEqual(data["options"]["load_best"], str(best))
        self.assertEqual(
            sorted(r["params"]["T0"] for r in data["perf"]), [1, 2]
        )
        self.assertEqual(data["best_correct"]["params"], {"T0": 2})
        self.assertEqual(list(self.tmp.iterdir()), [])

        # --param names must match the file
        proc = self.run_finetune(
            self.dir / "c", "--load-best", str(best), params=("--param", "T9", "{1}")
        )
        output, _ = proc.communicate(timeout=120)
        self.assertNotEqual(proc.returncode, 0, output)
        self.assertIn("do not match", output)

    def test_concurrent_runs(self):
        procs = {name: self.run_finetune(self.dir / name) for name in ("a", "b")}
        for name, proc in procs.items():
            output, _ = proc.communicate(timeout=120)
            self.assertEqual(proc.returncode, 0, output)
            self.check_results(self.dir / name)
        self.assertEqual(list(self.tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
