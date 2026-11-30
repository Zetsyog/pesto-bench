"""Best-runs file (--save-best / --load-best)."""

import json
import tempfile
import unittest

from pathlib import Path

import support  # noqa: F401  # pylint: disable=unused-import

from finetune.bestruns import parse_best_runs, read_best_runs, write_best_runs
from finetune.options import FTOptions
from finetune.params import FTParameterList, FTParamInstance


def doc(**overrides):
    d = {
        "version": 1,
        "complete": True,
        "param_names": ["T0", "T1"],
        "runs": [
            {"params": {"T0": 2, "T1": 8}, "time": 0.5},
            {"params": {"T0": 1, "T1": 4}, "time": 0.25},
        ],
    }
    d.update(overrides)
    return d


class BestRunsTest(unittest.TestCase):
    def test_round_trip(self):
        options = FTOptions()
        options.parameters = [FTParameterList("T0", [1, 2]), FTParameterList("T1", [4])]
        runs = [
            (0.1, (FTParamInstance("T0", 1), FTParamInstance("T1", 4))),
            (0.2, (FTParamInstance("T0", 2), FTParamInstance("T1", 4))),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "best.json"
            write_best_runs(path, runs, options, complete=False)
            data = json.loads(path.read_text())
            self.assertEqual(data["param_names"], ["T0", "T1"])
            self.assertFalse(data["complete"])
            names, loaded, complete = read_best_runs(path)
        self.assertEqual(names, ["T0", "T1"])
        self.assertFalse(complete)
        self.assertEqual(
            [(t, [(p.name, p.value) for p in ps]) for t, ps in loaded],
            [(0.1, [("T0", 1), ("T1", 4)]), (0.2, [("T0", 2), ("T1", 4)])],
        )

    def test_sorted_and_ordered_by_names(self):
        d = doc()
        d["runs"][0]["params"] = {"T1": 8, "T0": 2}
        _, runs, _ = parse_best_runs(d)
        self.assertEqual([t for t, _ in runs], [0.25, 0.5])
        self.assertEqual([p.name for p in runs[1][1]], ["T0", "T1"])

    def test_rejects_invalid(self):
        bad = [
            "not a dict",
            doc(version=2),
            doc(param_names=[]),
            doc(param_names=["T0", "T0"]),
            doc(runs={}),
            doc(runs=[{"params": {"T0": 1}, "time": 0.1}]),
            doc(runs=[{"params": {"T0": 1, "T1": "4"}, "time": 0.1}]),
            doc(runs=[{"params": {"T0": 1, "T1": True}, "time": 0.1}]),
            doc(runs=[{"params": {"T0": 1, "T1": 4}, "time": None}]),
        ]
        for d in bad:
            with self.subTest(d=d), self.assertRaises(ValueError):
                parse_best_runs(d)

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "best.json"
            path.write_text("{")
            with self.assertRaises(ValueError):
                read_best_runs(path)


if __name__ == "__main__":
    unittest.main()
