"""Tolerant comparison of output dumps."""

import gzip
import io
import tempfile
import unittest

from contextlib import redirect_stdout

from pathlib import Path

import support  # noqa: F401  # pylint: disable=unused-import

from finetune.compare import compare_dumps, file_sha256, main

BASE = "==BEGIN DUMP_ARRAYS==\nbegin dump: C\n1000.00 2.50 nan\nend   dump: C\n"


class CompareDumpsTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = Path(self._dir.name)
        self.base = self.write("base", BASE)

    def tearDown(self):
        self._dir.cleanup()

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def compare(self, text, rtol=1e-5, atol=1e-2):
        return compare_dumps(self.base, self.write("run", text), rtol=rtol, atol=atol)

    def test_identical(self):
        r = self.compare(BASE)
        self.assertTrue(r.equal)
        self.assertEqual((r.n_values, r.n_mismatches, r.max_abs_err), (3, 0, 0.0))

    def test_within_tolerance(self):
        r = self.compare(BASE.replace("1000.00 2.50", "1000.01 2.51"))
        self.assertTrue(r.equal)
        self.assertAlmostEqual(r.max_abs_err, 0.01)

    def test_relative_tolerance_scales(self):
        base = self.write("big", "1000000.00\n")
        run = self.write("bigrun", "1000005.00\n")
        self.assertTrue(compare_dumps(base, run, rtol=1e-5, atol=0).equal)
        self.assertFalse(compare_dumps(base, run, rtol=1e-6, atol=0).equal)

    def test_out_of_tolerance(self):
        r = self.compare(BASE.replace("2.50", "2.60"))
        self.assertFalse(r.equal)
        self.assertEqual(r.n_mismatches, 1)
        self.assertIn("line 3", r.first_mismatch)

    def test_text_must_match(self):
        r = self.compare(BASE.replace("dump: C", "dump: D", 1))
        self.assertFalse(r.equal)
        self.assertIn("'C'", r.first_mismatch)

    def test_length_must_match(self):
        self.assertFalse(self.compare(BASE.replace(" nan", "")).equal)
        self.assertFalse(self.compare(BASE + "1.0\n").equal)

    def test_nan_matches_only_nan(self):
        self.assertFalse(self.compare(BASE.replace("nan", "0.00")).equal)

    def test_whitespace_layout_ignored(self):
        self.assertTrue(self.compare(BASE.replace("1000.00 2.50", "1000.00\n2.50")).equal)

    def test_exact_mode(self):
        self.assertFalse(
            self.compare(BASE.replace("2.50", "2.51"), rtol=0, atol=0).equal
        )
        self.assertTrue(self.compare(BASE, rtol=0, atol=0).equal)

    def test_mismatch_list(self):
        r = self.compare(BASE.replace("1000.00 2.50", "1000.50 2.60"))
        self.assertEqual(r.n_mismatches, 2)
        self.assertEqual([m.index for m in r.mismatches], [5, 6])
        first = r.mismatches[0]
        self.assertEqual((first.line, first.expected, first.got), (3, "1000.00", "1000.50"))
        self.assertAlmostEqual(first.abs_err, 0.5)
        self.assertAlmostEqual(first.rel_err, 0.0005)

    def test_mismatch_list_capped(self):
        base = self.write("many", " ".join(["1.00"] * 50) + "\n")
        run = self.write("manyrun", " ".join(["2.00"] * 50) + "\n")
        r = compare_dumps(base, run, rtol=0, atol=0, max_reported=5)
        self.assertEqual((r.n_mismatches, len(r.mismatches)), (50, 5))

    def test_length_mismatch_reported(self):
        r = self.compare(BASE + "1.0\n")
        self.assertEqual(r.mismatches[-1].expected, "<end of output>")

    def test_gzip_input(self):
        gz = self.dir / "base.gz"
        with gzip.open(gz, "wt", encoding="utf-8") as f:
            f.write(BASE)
        self.assertTrue(compare_dumps(gz, self.write("run", BASE), 1e-5, 1e-2).equal)

    def test_cli_exit_codes(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([str(self.base), str(self.write("same", BASE))]), 0)
            bad = self.write("bad", BASE.replace("2.50", "9.00"))
            self.assertEqual(main([str(self.base), str(bad)]), 1)
            self.assertEqual(main([str(self.base), str(bad), "--atol", "10"]), 0)
        self.assertIn("DIFFERENT", out.getvalue())

    def test_hash(self):
        self.assertEqual(file_sha256(self.base), file_sha256(self.write("copy", BASE)))


if __name__ == "__main__":
    unittest.main()
