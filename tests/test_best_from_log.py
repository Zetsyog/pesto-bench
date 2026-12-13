"""tools/best_from_log.py: best-runs file from a finetune log."""

import contextlib
import io
import json
import tempfile
import unittest

from pathlib import Path

import support  # noqa: F401  # pylint: disable=unused-import

import best_from_log  # pylint: disable=wrong-import-order
from finetune.bestruns import read_best_runs

LONG = "A_VERY_LONG_PARAMETER_NAME"  # truncated to 15 characters by finetune


def line(msg: str, level: str = "INFO") -> str:
    return f"2026-11-30 10:00:00 [{level}] finetune: {msg}\n"


def experiment(sweep_lines, names=("T0", LONG), top_n=20, finished=True):
    lines = [
        line("Starting finetune script..."),
        line("Parsed options:"),
        line("\tSources: [PosixPath('a.c')]"),
        line("\tParameters:"),
        *[line(f"\t\t{n}:\t{{1, 2}}") for n in names],
        line(f"\tTop N runs: {top_n}"),
        line("Starting experiment..."),
        line("Starting finetuning..."),
        line("\t" + " ".join(f"{n[:15]:<15}" for n in names) + "score"),
        *sweep_lines,
    ]
    if finished:
        lines.append(line("Measuring performance of the best runs..."))
        lines.append(line("\t1              2              0.5   0.5  0  0"))
    return lines


def sweep_line(values, score: str) -> str:
    return line("\t" + " ".join(f"{str(v)[:15]:<15}" for v in values) + score)


SWEEP = [
    sweep_line((1, 1), "0.300000"),
    sweep_line((1, 2), "N/A (Build failed: FTRunBuilderStepCompile failed)"),
    line("Compilation failed:", "ERROR"),
    line("\tsome compiler output 1 2", "ERROR"),
    sweep_line((2, 1), "0.100000"),
    sweep_line((2, 2), "5.00 (Timeout expired)"),
    sweep_line((4, 2), "0.45 (Pruned)"),
    sweep_line((4, 4), "N/A"),
    sweep_line((8, 8), "0.200000"),
]


class ParseLogTest(unittest.TestCase):
    def test_sweep(self):
        (exp,) = best_from_log.parse_log(experiment(SWEEP))
        self.assertTrue(exp.complete)
        self.assertEqual(exp.header, ["T0", LONG[:15]])
        self.assertEqual(best_from_log.full_param_names(exp), ["T0", LONG])
        self.assertEqual(exp.sweep, [(0.3, [1, 1]), (0.1, [2, 1]), (0.2, [8, 8])])
        self.assertEqual(exp.n_failed, 3)
        self.assertEqual(exp.n_pruned, 1)
        self.assertEqual(exp.options["Top N runs"], "20")

    def test_interrupted_and_several_experiments(self):
        lines = experiment(SWEEP) + experiment(SWEEP[:1], finished=False)
        lines += [line("Starting finetune script..."), line("Loading best runs ...")]
        exps = best_from_log.parse_log(lines)
        self.assertEqual([e.has_sweep for e in exps], [True, True, False])
        self.assertFalse(exps[1].complete)
        self.assertEqual(exps[1].sweep, [(0.3, [1, 1])])

    def test_ambiguous_truncated_name(self):
        names = ("T0", LONG)
        (exp,) = best_from_log.parse_log(experiment(SWEEP, names=names))
        exp.param_names.append(LONG + "_2")
        with self.assertRaises(ValueError):
            best_from_log.full_param_names(exp)


class MainTest(unittest.TestCase):
    def run_main(self, lines, *args):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "run.log"
            log.write_text("".join(lines))
            out = Path(d) / "best.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = best_from_log.main([str(log), "-o", str(out), *args])
            if code != 0:
                return code, None, None
            return code, json.loads(out.read_text()), read_best_runs(out)

    def test_top_n_from_log(self):
        code, doc, (names, runs, complete) = self.run_main(experiment(SWEEP, top_n=2))
        self.assertEqual(code, 0)
        self.assertEqual(names, ["T0", LONG])
        self.assertTrue(complete)
        self.assertEqual([r["params"] for r in doc["runs"]],
                         [{"T0": 2, LONG: 1}, {"T0": 8, LONG: 8}])
        self.assertEqual([t for t, _ in runs], [0.1, 0.2])

    def test_select_experiment(self):
        lines = experiment(SWEEP) + experiment(SWEEP[:1], finished=False)
        _, doc, _ = self.run_main(lines)
        self.assertFalse(doc["complete"])
        self.assertEqual(len(doc["runs"]), 1)
        _, doc, _ = self.run_main(lines, "--experiment", "0", "--top-n", "1")
        self.assertEqual(doc["runs"], [{"params": {"T0": 2, LONG: 1}, "time": 0.1}])
        self.assertEqual(self.run_main(lines, "--experiment", "5")[0], 1)

    def test_no_sweep(self):
        self.assertEqual(self.run_main([line("Starting finetune script...")])[0], 1)


if __name__ == "__main__":
    unittest.main()
