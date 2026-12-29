"""scripts/maxcut_eval.py: derived sources, values of the headers, report."""

import importlib.util
import shutil
import sys
import tempfile
import unittest

from pathlib import Path

from support import ROOT

from overhead.instrument import MAXCUT_CALL, wrap_calls

_spec = importlib.util.spec_from_file_location("maxcut_eval", ROOT / "scripts" / "maxcut_eval.py")
mc = importlib.util.module_from_spec(_spec)
sys.modules["maxcut_eval"] = mc
_spec.loader.exec_module(mc)

SOURCE = """#include "maxcut.h"
/* max_cut_volume() comes from maxcut.h.
    python3 gen_maxcut.py \\
      --domain "[T, _PB_N] -> { [t1, t2] : T > 0 and 0 <= t1
 < 4T and t1 <= 2t2 <= _PB_N }" \\
      --t $((DIV0 * 2)) \\
      --f1 0 \\
      --out maxcut.h
 */
#include "a.tpz.trahrhe.n0.h"
v = max(d_Ehrhart(_PB_N) / DIV1, max_cut_volume(zt1) + 1);
"""


class SourceTest(unittest.TestCase):
    """gen: the trahrhe form of a source."""

    def test_derive(self):
        text = mc.derive(SOURCE, "a.maxcut.h")
        self.assertEqual(text, '#include "a.maxcut.h"\n#include "a.tpz.trahrhe.n0.h"\n'
                         "v = max(d_Ehrhart(_PB_N) / DIV1, max_cut_volume(T, _PB_N, zt1, ((DIV0 * 2))) + 1);\n")
        self.assertEqual(mc.maxcut_calls(text), ["T,_PB_N,zt1,((DIV0*2))"])

    def test_simple_width(self):
        self.assertEqual(mc.documented_command(SOURCE.replace("$((DIV0 * 2))", "$DIV0"))[1], "DIV0")

    def test_not_a_script_source(self):
        with self.assertRaises(mc.LBError):
            mc.derive("max_cut_volume(zt1);", "a.h")

    def test_domains(self):
        def domain(constraints):
            return mc.comparable_domain(f"[T] -> {{ [t1, t2] : {constraints} }}")

        ref = domain("T > 0 and 0 <= t1 < 4T and t1 <= 2t2 <= T")
        self.assertEqual(ref, domain("T >= 3 and t1 <= 2t2\n <= T and 0 <= t1 < 4T"))  # context, order, lines
        self.assertNotEqual(ref, domain("T > 0 and 0 <= t1 < 4T and t1 <= 2t2 <= 2T"))
        self.assertNotEqual(ref, domain("T > 0 and 0 <= t1 < 4T and 2t2 <= T"))

    def test_config(self):
        config = {"passes": [{"uuid": "pluto"}, {"uuid": "isl-tpz-tiling", "clast": 1}]}
        self.assertEqual(mc.with_maxcut(config, "trahrhe")["passes"][1]["maxcut"], "trahrhe")
        self.assertNotIn("maxcut", config["passes"][1])
        with self.assertRaises(mc.LBError):
            mc.with_maxcut({"passes": [{"uuid": "pluto"}]}, "trahrhe")

    def test_only_maxcut_is_timed(self):
        self.assertEqual(wrap_calls("d_Ehrhart(1); max_cut_volume(f(2));", MAXCUT_CALL),
                         ("d_Ehrhart(1); PESTO_OVH(max_cut_volume(f(2)));", 1, 0))


@unittest.skipUnless(shutil.which("gcc"), "needs gcc")
class ValuesTest(unittest.TestCase):
    """Values of both headers, on { [i, j] : 0 <= i < N and 0 <= j <= i }."""

    def test_triangle(self):
        # slices of width 2, windows of height 2: 3 points in the first slice, then 4
        trahrhe = """static long max_cut_volume(long N, long b, long t) {
    long m = 0;
    for (long c = 0; c < N; c++) {
        long n = 0;
        for (long i = b * t; i < (b + 1) * t && i < N; i++)
            for (long j = c; j < c + t && j <= i; j++) n++;
        if (n > m) m = n;
    }
    return m;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old.h", Path(tmp) / "new.h"
            old.write_text("long max_cut_volume(long b) { return b == 1 ? 2 : 4; }\n")
            new.write_text(trahrhe)
            pairs = mc.band_values(old, new, [6], 2, Path(tmp))
        self.assertEqual(pairs, [(4, 3), (2, 4), (4, 4)])
        s = mc.summarize_values(pairs)
        self.assertEqual((s["bands"], s["equal"], s["below"], s["min_ratio"]), (3, 1, 1, 0.5))

    def test_no_band(self):
        with self.assertRaises(mc.LBError):
            mc.summarize_values([])


class ReportTest(unittest.TestCase):
    """report: one row per entry."""

    ENTRY = {"size": "xl", "bench": "lu", "params": {"DIV0": 8, "DIV1": 64}}

    def test_row(self):
        times = {"script": {"median": 2.0, "iqr_pct": 1.0}, "trahrhe": {"median": 3.0, "iqr_pct": 2.0}}
        values = {"min_ratio": 0.5, "max_ratio": 1.25, "below": 1, "bands": 9,
                  "generation": {"seconds": 0.5, "without_sympy": True}}
        row = mc.report_row({"entry": self.ENTRY, "configurations": 100, "times": times, "values": values,
                             "calls": {"script": {"seconds": 0.002, "share": 0.001},
                                       "trahrhe": {"seconds": 0.6, "share": 0.2}}})
        self.assertEqual(row, ["xl", "lu", "8,64", "2.000000", "3.000000", "1.500", "1.0 / 2.0", "2.000 (0.10)",
                               "600.000 (20.00)",
                               "0.500..1.250", "1/9", "0.50", "50", "gen_maxcut.py without sympy"])
        self.assertEqual(len(row), len(mc.HEADER))

    def test_error(self):
        row = mc.report_row({"entry": self.ENTRY, "error": "timeout"})
        self.assertEqual((len(row), row[-1]), (len(mc.HEADER), "timeout"))


if __name__ == "__main__":
    unittest.main()
