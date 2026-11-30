"""Small pure helpers: statistics, time parsing, Pluto tiles, source transforms."""

import tempfile
import unittest

from pathlib import Path

import support  # noqa: F401  # pylint: disable=unused-import

from finetune.builder import tile_sizes_from_params
from finetune.experiment import trimmed_mean
from finetune.params import FTParamInstance
from finetune.run import parse_kernel_time
from finetune.transforms import (
    FTBuildContext,
    FTRunBuilderInsertIncludes,
    FTTransformSourceBundle,
    add_omp_schedule,
    extract_maxcut_command,
    substitute_shell_vars,
)


def params(**kw):
    return tuple(FTParamInstance(k, v) for k, v in kw.items())


class TrimmedMeanTest(unittest.TestCase):
    def test_middle_values(self):
        self.assertAlmostEqual(trimmed_mean([5, 1, 3, 100, 2], 3), (2 + 3 + 5) / 3)

    def test_median(self):
        self.assertEqual(trimmed_mean([5, 1, 3, 100, 2], 1), 3)

    def test_all_values(self):
        self.assertEqual(trimmed_mean([1, 2, 3, 6], 4), 3)

    def test_even_count(self):
        self.assertEqual(trimmed_mean([1, 2, 3, 100], 2), 2.5)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            trimmed_mean([1, 2], 0)
        with self.assertRaises(ValueError):
            trimmed_mean([1, 2], 3)


class ParseKernelTimeTest(unittest.TestCase):
    def test_polybench_line(self):
        self.assertEqual(parse_kernel_time("0.123456\n"), (0.123456, None))

    def test_ignores_text(self):
        self.assertEqual(parse_kernel_time("starting\n1.5\ndone 3\n"), (1.5, None))

    def test_none(self):
        self.assertEqual(parse_kernel_time("hello\n"), (None, "no time output"))
        self.assertEqual(parse_kernel_time(""), (None, "no time output"))

    def test_ambiguous(self):
        self.assertEqual(parse_kernel_time("1.0\n2.0\n"), (None, "ambiguous time output"))

    def test_rejects_non_finite(self):
        self.assertEqual(parse_kernel_time("nan\ninf\n"), (None, "no time output"))


class TileSizesTest(unittest.TestCase):
    def test_order_by_index(self):
        self.assertEqual(tile_sizes_from_params(params(T2=8, T0=32, T1=16)), [32, 16, 8])

    def test_one_based_and_gaps(self):
        self.assertEqual(tile_sizes_from_params(params(T1=4, T3=5)), [4, 5])

    def test_other_params_ignored(self):
        self.assertEqual(tile_sizes_from_params(params(DIV0=2, T0=7, TX=1)), [7])


class OmpScheduleTest(unittest.TestCase):
    def test_parallel_for(self):
        self.assertEqual(
            add_omp_schedule("#pragma omp parallel for private(i,j)\n", "static"),
            "#pragma omp parallel for private(i,j) schedule(static)\n",
        )

    def test_indented_for(self):
        self.assertEqual(
            add_omp_schedule("  #pragma omp for\n", "dynamic,1"),
            "  #pragma omp for schedule(dynamic,1)\n",
        )

    def test_not_a_loop(self):
        for line in (
            "#pragma omp parallel\n",
            "#pragma omp simd\n",
            "#pragma omp atomic\n",
            "#pragma omp barrier\n",
            "for (i = 0; i < n; i++)\n",
        ):
            with self.subTest(line=line):
                self.assertEqual(add_omp_schedule(line, "static"), line)

    def test_existing_schedule_kept(self):
        line = "#pragma omp parallel for schedule(dynamic)\n"
        self.assertEqual(add_omp_schedule(line, "static"), line)

    def test_line_continuation(self):
        self.assertEqual(
            add_omp_schedule("#pragma omp parallel for \\\n", "static"),
            "#pragma omp parallel for schedule(static) \\\n",
        )


class InsertIncludesTest(unittest.TestCase):
    def test_existing_include_not_duplicated(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "a.c"
            src.write_text('#include <math.h>\nint main(void){return 0;}\n')
            step = FTRunBuilderInsertIncludes(["math.h", "omp.h"])
            out = step.apply(
                FTTransformSourceBundle([src], [], []), (), FTBuildContext(Path(d), [])
            )
            text = out.sources[0].read_text()
            self.assertEqual(text.count("math.h"), 1)
            self.assertTrue(text.startswith("#include <omp.h>\n"))


# What Pesto's TpzTiling emits (lib/src/pass/TpzTiling.cpp)
PESTO_COMMENT = """/* max_cut_volume() comes from maxcut.h.
 * Regenerate it for THIS transformed domain (set --t to your DIV0 value):
    python3 gen_maxcut.py \\
      --domain "[N] -> { [t2, t4] : 0 <= t2 < N and 0 <= t4 < N }" \\
      --t {T} \\
      --f1 0 \\
      --func max_cut_volume \\
      --out maxcut.h
 * The --f1 above is min(x1) on this domain; it changes with the domain.
 */
int main(void) { return 0; }
"""


class MaxcutCommandTest(unittest.TestCase):
    script = Path("/opt/gen_maxcut.py")
    out = Path("/work/maxcut.h")

    def extract(self, t_arg, **values):
        return extract_maxcut_command(
            PESTO_COMMENT.replace("{T}", t_arg), values, self.script, self.out
        )

    def test_plain_variable(self):
        cmd = self.extract("$DIV0", DIV0=16)
        self.assertEqual(
            cmd,
            [
                "python3",
                "/opt/gen_maxcut.py",
                "--domain",
                "[N] -> { [t2, t4] : 0 <= t2 < N and 0 <= t4 < N }",
                "--t",
                "16",
                "--f1",
                "0",
                "--func",
                "max_cut_volume",
                "--out",
                "/work/maxcut.h",
            ],
        )

    def test_arithmetic(self):
        cmd = self.extract("$((DIV0 * 2))", DIV0=16)
        self.assertEqual(cmd[cmd.index("--t") + 1], "32")

    def test_other_parameter_name(self):
        cmd = self.extract("$((H + 1))", H=7)
        self.assertEqual(cmd[cmd.index("--t") + 1], "8")

    def test_missing_parameter(self):
        with self.assertRaises(KeyError):
            self.extract("$DIV0", T0=16)

    def test_no_command(self):
        self.assertIsNone(
            extract_maxcut_command("int main(void){}", {}, self.script, self.out)
        )

    def test_substitution_forms(self):
        self.assertEqual(
            substitute_shell_vars("$A ${B} $((A*B-1)) $((10/3))", {"A": 2, "B": 5}),
            "2 5 9 3",
        )
        with self.assertRaises(ValueError):
            substitute_shell_vars("$((__import__('os')))", {})


if __name__ == "__main__":
    unittest.main()
