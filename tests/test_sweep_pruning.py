"""--sweep-timeout-ratio, --sweep-timeout-min and --sweep-order: timeout rule, order, sweep with fake runs."""

import unittest

import support  # noqa: F401  # pylint: disable=unused-import

from finetune.experiment import FTExperiment, middle_first_shuffle, sweep_timeout
from finetune.options import FTOptions
from finetune.params import FTParamInstance
from finetune.run import PRUNED_ERROR, TIMEOUT_ERROR, FTRun

from test_article_runner import expand, option, run_mod


class SweepTimeoutTest(unittest.TestCase):
    def test_off(self):
        self.assertEqual(sweep_timeout(0, 0, 2.0), (None, False))
        self.assertEqual(sweep_timeout(10, 0, 2.0), (10.0, False))

    def test_top_n_not_full(self):
        self.assertEqual(sweep_timeout(0, 1.5, None), (None, False))
        self.assertEqual(sweep_timeout(10, 1.5, None), (10.0, False))

    def test_ratio_of_reference(self):
        self.assertEqual(sweep_timeout(0, 1.5, 2.0), (3.0, True))
        self.assertEqual(sweep_timeout(10, 1.5, 2.0), (3.0, True))

    def test_static_timeout_is_a_bound(self):
        self.assertEqual(sweep_timeout(2, 1.5, 2.0), (2.0, False))

    def test_minimum(self):
        self.assertEqual(sweep_timeout(0, 1.5, 0.05, 0.5), (0.5, True))
        self.assertEqual(sweep_timeout(0, 1.5, 2.0, 0.5), (3.0, True))
        self.assertEqual(sweep_timeout(1, 1.5, 0.05, 5), (1.0, False))
        self.assertEqual(sweep_timeout(0, 1.5, None, 0.5), (None, False))
        self.assertEqual(sweep_timeout(10, 0, 0.05, 0.5), (10.0, False))


def configs(*values):
    return [tuple(FTParamInstance(f"T{i}", v) for i, v in enumerate(c)) for c in values]


def vals(instances):
    return [tuple(p.value for p in inst) for inst in instances]


class MiddleFirstShuffleTest(unittest.TestCase):
    def setUp(self):
        self.grid = configs(*[(a, b) for a in (8, 16, 32, 64, 128) for b in (32, 64, 128)])

    def test_middle_first(self):
        self.assertEqual(vals(middle_first_shuffle(self.grid))[0], (32, 64))

    def test_permutation(self):
        self.assertEqual(sorted(vals(middle_first_shuffle(self.grid))), sorted(vals(self.grid)))

    def test_deterministic(self):
        self.assertEqual(
            vals(middle_first_shuffle(self.grid)), vals(middle_first_shuffle(list(self.grid)))
        )
        self.assertNotEqual(vals(middle_first_shuffle(self.grid))[1:], vals(self.grid)[1:])

    def test_middle_missing_and_empty(self):
        zipped = configs((1, 4), (2, 6), (3, 5))  # middle (2, 5) is not a configuration
        self.assertEqual(sorted(vals(middle_first_shuffle(zipped))), sorted(vals(zipped)))
        self.assertEqual(middle_first_shuffle([]), [])


class FakeRun(FTRun):
    """Kernel time = T0 / 10 s, wall time = twice that (initialization)."""

    def __init__(self, params, timeouts):
        super().__init__(params, ["fake"])
        self.timeouts = timeouts

    def exec(self, env=None, timeout=None):
        self.timeouts.append(timeout)
        kernel = self.params[0].value / 10
        wall = 2 * kernel
        self.error_message = None
        if timeout is not None and wall > timeout:
            self.exit_code, self.kernel_execution_time = -1, float(timeout)
            self.wall_time, self.error_message = None, TIMEOUT_ERROR
        else:
            self.exit_code, self.kernel_execution_time, self.wall_time = 0, kernel, wall


class FakeExperiment(FTExperiment):
    def __init__(self, top_n):
        super().__init__(top_n=top_n)
        self.timeouts: list = []
        self.runs: list[FakeRun] = []

    def _ftrun_from_options(self, options, params, extra_flags=None):
        run = FakeRun(params, self.timeouts)
        self.runs.append(run)
        return run


class SweepPruningTest(unittest.TestCase):
    # kernel times 1, 2, 10, 2.5, 1.2, 3 s (wall times twice that)
    ORDER = (10, 20, 100, 25, 12, 30)

    def sweep(self, timeout=0, ratio=1.5, top_n=2, minimum=1.0):
        options = FTOptions()
        options.timeout, options.sweep_timeout_ratio = timeout, ratio
        options.sweep_timeout_min = minimum
        exp = FakeExperiment(top_n)
        exp._sweep(options, iter(configs(*[(v,) for v in self.ORDER])), False)  # pylint: disable=protected-access
        return exp

    def errors(self, exp):
        return [r.error_message for r in exp.runs]

    def test_prunes_runs_slower_than_top_n(self):
        exp = self.sweep()
        # no limit until 2 runs succeeded; then 1.5 x wall of the 2nd best:
        # 1.5 x 4 = 6 (prunes 10 s), still 6 after 2.5 s (not kept), then
        # 1.5 x 2.4 = 3.6 once 1.2 s is kept (prunes 3 s, wall 6)
        self.assertEqual(exp.timeouts[:5], [None, None, 6.0, 6.0, 6.0])
        self.assertAlmostEqual(exp.timeouts[5], 3.6)
        self.assertEqual(self.errors(exp), [None, None, PRUNED_ERROR, None, None, PRUNED_ERROR])
        self.assertEqual(exp.n_pruned, 2)
        self.assertEqual([vals([p])[0] for _, p in exp.best_runs.data], [(10,), (12,)])

    def test_same_best_runs_as_without_pruning(self):
        self.assertEqual(
            [t for t, _ in self.sweep().best_runs.data],
            [t for t, _ in self.sweep(ratio=0).best_runs.data],
        )

    def test_off(self):
        exp = self.sweep(ratio=0)
        self.assertEqual(exp.timeouts, [None] * 6)
        self.assertEqual(exp.n_pruned, 0)

    def test_quick_runs_not_pruned(self):
        exp = self.sweep(minimum=7)  # only the 10 s run (wall 20) is slower
        self.assertEqual(exp.timeouts, [None, None, 7, 7, 7, 7])
        self.assertEqual(self.errors(exp), [None, None, PRUNED_ERROR, None, None, None])
        self.assertEqual(exp.n_pruned, 1)

    def test_static_timeout_hit_first_is_a_timeout(self):
        exp = self.sweep(timeout=5)
        self.assertEqual(exp.timeouts[:3], [5.0, 5.0, 5.0])
        self.assertEqual(self.errors(exp)[2], TIMEOUT_ERROR)
        self.assertAlmostEqual(exp.timeouts[5], 3.6)
        self.assertEqual(self.errors(exp)[5], PRUNED_ERROR)
        self.assertEqual(exp.n_pruned, 1)


class RunnerTest(unittest.TestCase):
    def test_article_defaults_passed(self):
        config = run_mod.load_config(run_mod.DEFAULT_CONFIG)
        r = expand(config, experiments=["polybench-pluto"], benches=["heat-3d"], sizes=["xl"])[0]
        self.assertEqual(option(r.argv, "--sweep-timeout-ratio"), "1.5")
        self.assertEqual(option(r.argv, "--sweep-timeout-min"), "1.0")
        self.assertEqual(option(r.argv, "--sweep-order"), "shuffle")


if __name__ == "__main__":
    unittest.main()
