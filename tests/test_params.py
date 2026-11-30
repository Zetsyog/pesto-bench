"""Parameter expressions and parameter instance generation."""

import unittest

import support  # noqa: F401  # pylint: disable=unused-import

from finetune.experiment import FTExperiment
from finetune.params import (
    FTParameterDynVol,
    FTParameterList,
    FTParameterMinimize,
    FTParameterRange,
    FTParameterSet,
    parse_param_expr,
)


def values(instances):
    return [tuple(p.value for p in inst) for inst in instances]


class ParseParamExprTest(unittest.TestCase):
    def test_range_with_step(self):
        p = parse_param_expr("T0", "[16, 64, 16]")
        self.assertIsInstance(p, FTParameterRange)
        self.assertEqual((p.min_value, p.max_value, p.step, p.pow2), (16, 64, 16, False))

    def test_range_default_step(self):
        p = parse_param_expr("T0", "[0,30]")
        self.assertEqual((p.step, p.pow2), (10, False))

    def test_range_pow2(self):
        p = parse_param_expr("T0", "[8,256,pow2]")
        self.assertTrue(p.pow2)

    def test_list(self):
        p = parse_param_expr("T0", "{16, 32,64}")
        self.assertIsInstance(p, FTParameterList)
        self.assertEqual(p.values, [16, 32, 64])

    def test_set(self):
        p = parse_param_expr("T0", "{=1,2,3=}")
        self.assertIsInstance(p, FTParameterSet)
        self.assertEqual(p.values, [1, 2, 3])

    def test_dynamic(self):
        self.assertIsInstance(parse_param_expr("V", "dyn[min,1024]"), FTParameterMinimize)
        p = parse_param_expr("V", "dyn[tpz_vol,32,10000]")
        self.assertIsInstance(p, FTParameterDynVol)
        self.assertEqual((p.init_value, p.max_value), (32, 10000))

    def test_invalid(self):
        for expr in (
            "16",
            "[16]",
            "[64,16]",
            "[1,2,0]",
            "[1,2,3,4]",
            "{a,b}",
            "{=1,x=}",
            "dyn[min,0]",
            "dyn[foo,1]",
            "[[1,2]]",
        ):
            with self.subTest(expr=expr):
                self.assertIsNone(parse_param_expr("P", expr))


class GenParamInstancesTest(unittest.TestCase):
    def gen(self, *exprs):
        params = [parse_param_expr(f"P{i}", e) for i, e in enumerate(exprs)]
        return values(FTExperiment()._gen_param_instances(params))  # pylint: disable=protected-access

    def test_cartesian_product(self):
        self.assertEqual(
            self.gen("{1,2}", "[10,30,10]"),
            [(1, 10), (1, 20), (1, 30), (2, 10), (2, 20), (2, 30)],
        )

    def test_pow2_bounds_inclusive(self):
        self.assertEqual(self.gen("[3,32,pow2]"), [(4,), (8,), (16,), (32,)])

    def test_sets_are_zipped(self):
        self.assertEqual(self.gen("{=1,2,3=}", "{=4,5,6=}"), [(1, 4), (2, 5), (3, 6)])

    def test_dynamic_placeholder_last(self):
        params = [parse_param_expr("V", "dyn[min,10]"), parse_param_expr("T0", "{1,2}")]
        names = [
            tuple(p.name for p in inst)
            for inst in FTExperiment()._gen_param_instances(params)  # pylint: disable=protected-access
        ]
        self.assertEqual(names, [("T0", "V"), ("T0", "V")])


if __name__ == "__main__":
    unittest.main()
