"""scripts/article/overhead.py and tools/overhead/: wrapping of the calls, indicators, report."""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from support import ROOT

from loadbalance.instrument import InstrumentError
from overhead.instrument import HEADER, wrap_calls

SCRIPT = ROOT / "scripts" / "article" / "overhead.py"
_spec = importlib.util.spec_from_file_location("article_overhead", SCRIPT)
ovh = importlib.util.module_from_spec(_spec)
sys.modules["article_overhead"] = ovh
_spec.loader.exec_module(ovh)


class WrapTest(unittest.TestCase):
    """wrap_calls() on the shapes found in Pesto's output."""

    def check(self, source, expected, wrapped, left=0):
        self.assertEqual(wrap_calls(source), (expected, wrapped, left))

    def test_nested_parentheses_over_several_lines(self):
        self.check("lb = g_trahrhe_t4(max(1, (a) * b),\n   N);", "lb = PESTO_OVH(g_trahrhe_t4(max(1, (a) * b),\n   N));", 1)

    def test_several_calls_on_a_line(self):
        self.check("x = c ? d_Ehrhart(N) : max_cut_volume(max_cut_volume(z));",
                   "x = c ? PESTO_OVH(d_Ehrhart(N)) : PESTO_OVH(max_cut_volume(max_cut_volume(z)));", 2)

    def test_comments_strings_and_macros_are_kept(self):
        source = '/* max_cut_volume() */ // d_Ehrhart(1)\n#define F(x) \\\n  d_Ehrhart(x)\nputs("d_Ehrhart(");\n'
        self.check(source, source, 0, left=1)

    def test_parenthesis_in_a_literal(self):
        self.check("d_Ehrhart(')', N);", "PESTO_OVH(d_Ehrhart(')', N));", 1)

    def test_other_names_are_kept(self):
        self.check("trahrhe(1); d_Ehrharts(2);", "trahrhe(1); d_Ehrharts(2);", 0)

    def test_unbalanced(self):
        with self.assertRaises(InstrumentError):
            wrap_calls("d_Ehrhart(1;")


class IndicatorsTest(unittest.TestCase):
    """Report of overhead.h -> indicators."""

    def test_timer_is_subtracted_per_thread(self):
        m = ovh.summarize({"tsc_hz": 1e9, "timer_cycles": 10, "threads": [[1020, 2], [540, 4], [5, 1], [0, 0]]})
        self.assertEqual(m["calls"], 7)
        self.assertAlmostEqual(m["sum_time"], 1500e-9)
        self.assertAlmostEqual(m["max_time"], 1000e-9)
        i = ovh.indicators(1e-5, 1.1e-5, m)
        self.assertAlmostEqual(i["share_sum"], 1500e-9 / 4e-5)
        self.assertAlmostEqual(i["share_max"], 0.1)
        self.assertAlmostEqual(i["slowdown"], 1.1)

    def test_no_call(self):
        self.assertEqual(ovh.summarize({"tsc_hz": 1e9, "timer_cycles": 10, "threads": [[0, 0]]})["ns_per_call"], 0.0)

    def test_report_line(self):
        self.assertEqual(ovh.parse_report('x\n[overhead-json] {"a": 1}\n'), {"a": 1})
        self.assertIsNone(ovh.parse_report("x"))

    def test_skip_done(self):
        args = ovh.parse_args(["run"])
        exact = ovh.parse_args(["run", "--exact"])
        self.assertTrue(ovh.is_done({"forms": {"best": {}}}, args))
        self.assertFalse(ovh.is_done({"forms": {"best": {}}, "error": "x"}, args))
        self.assertFalse(ovh.is_done({"forms": {"dichotomy": {}, "exact": {}}}, exact))
        self.assertTrue(ovh.is_done({"forms": {"dichotomy": {}, "exact": {}}, "output": {}}, exact))

    def test_rows(self):
        entry = {"suite": "polybench", "size": "xl", "bench": "syr2k", "schedule": None,
                 "experiment": "polybench-pesto-hybrid", "params": {}}
        median = {"calls": 3, "ns_per_call": 50, "share_sum": 0.001, "share_max": 0.002, "plain_time": 1.5, "slowdown": 1}
        config = ovh.article.load_config(ovh.article.DEFAULT_CONFIG)
        rows = ovh.report_rows([{"entry": entry, "forms": {"best": {"median": median, "unwrapped_calls": 2}}},
                                {"entry": entry | {"bench": "syrk"}, "forms": {}, "error": "timeout"}],
                               ovh.results.Order(config))
        self.assertEqual(rows[0][2:], ["syr2k", "polybench-pesto-hybrid", "best", "3", "50.0", "0.1000", "0.2000",
                                       "1.500000", "1.000", "2 calls not measured"])
        self.assertEqual((rows[1][2], rows[1][-1]), ("syrk", "timeout"))
        self.assertTrue(all(len(r) == len(ovh.HEADER) for r in rows))


@unittest.skipUnless(shutil.which("gcc"), "needs gcc")
class HeaderTest(unittest.TestCase):
    """overhead.h in a parallel program."""

    def test_counts_and_values(self):
        definition = "#include <stdio.h>\nstatic long d_Ehrhart(long n) { return n * 2; }\n"  # in a .h with Pesto
        source = """int main(void) {
    long s = 0;
#pragma omp parallel for reduction(+ : s) num_threads(2)
    for (long i = 0; i < 100; i++) s += d_Ehrhart(i) + (i ? d_Ehrhart(1) : 0);
    printf("%ld\\n", s);
}
"""
        text, wrapped, _ = wrap_calls(source)
        self.assertEqual(wrapped, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.c"
            path.write_text(f'#include "{HEADER}"\n{definition}{text}')
            subprocess.run(["gcc", "-O2", "-Wall", "-Werror", "-fopenmp", str(path), "-o", f"{tmp}/a"], check=True)
            proc = subprocess.run([f"{tmp}/a"], check=True, capture_output=True, text=True)
        self.assertEqual(proc.stdout.strip(), str(2 * 4950 + 2 * 99))
        m = ovh.summarize(ovh.parse_report(proc.stderr))
        self.assertEqual(m["calls"], 199)
        self.assertGreater(m["timer_ns"], 0)


if __name__ == "__main__":
    unittest.main()
