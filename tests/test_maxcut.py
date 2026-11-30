"""gen_maxcut command extraction and domain instantiation."""

import os
import shutil
import sys
import tempfile
import unittest

from pathlib import Path

import support  # noqa: F401  # pylint: disable=unused-import

from finetune.builder import FTRunBuilder
from finetune.maxcut import (
    MaxcutDomainError,
    domain_params,
    extract_maxcut_command,
    instantiate_domain,
    macro_for,
    probe_macro_values,
    resolve_domain,
    substitute_shell_vars,
)
from finetune.params import FTParamInstance
from finetune.transforms import FTRunBuilderStepGenMaxcut

CC = shutil.which(os.environ.get("CC", "")) or shutil.which("gcc") or shutil.which("cc")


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


PB_DOMAIN = "[_PB_N] -> { [t2, t4] : 0 <= t2 < _PB_N and 0 <= t4 < 4_PB_N and _PB_N >= 10 }"
NPDP_DOMAIN = "[n, l] -> { [i, j] : l <= i < n and i <= j < n and n >= 1 }"


class InstantiateDomainTest(unittest.TestCase):
    def test_polybench(self):
        self.assertEqual(
            instantiate_domain(PB_DOMAIN, {"_PB_N": 300}),
            "[] -> { [t2, t4] : 0 <= t2 < 300 and 0 <= t4 < 4*300 }",
        )

    def test_violated_context(self):
        with self.assertRaisesRegex(MaxcutDomainError, "5 >= 10"):
            instantiate_domain(PB_DOMAIN, {"_PB_N": 5})

    def test_two_params(self):
        self.assertEqual(
            instantiate_domain(NPDP_DOMAIN, {"n": 2000, "l": 0}),
            "[] -> { [i, j] : 0 <= i < 2000 and i <= j < 2000 }",
        )

    def test_missing_value(self):
        with self.assertRaisesRegex(MaxcutDomainError, "l"):
            instantiate_domain(NPDP_DOMAIN, {"n": 2000})

    def test_disjunction_substituted_only(self):
        self.assertEqual(
            instantiate_domain("[n] -> { [i] : 0 <= i < n or i = n }", {"n": 7}),
            "[] -> { [i] : 0 <= i < 7 or i = 7 }",
        )

    def test_not_parametric(self):
        for domain in ("{ [i] : 0 <= i < 5 }", "[] -> { [i] : 0 <= i < 5 }"):
            self.assertEqual(instantiate_domain(domain, {}), domain)

    def test_domain_params(self):
        self.assertEqual(domain_params(NPDP_DOMAIN), ["n", "l"])
        self.assertEqual(domain_params("{ [i] : i >= 0 }"), [])

    def test_macro_for(self):
        self.assertEqual(macro_for("_PB_N"), "N")
        self.assertEqual(macro_for("n"), "n")


def maxcut_cmd(domain):
    return ["python3", "/opt/gen_maxcut.py", "--domain", domain, "--t", "4", "--out", "m.h"]


class ResolveDomainTest(unittest.TestCase):
    def test_explicit_values(self):
        cmd = resolve_domain(maxcut_cmd(NPDP_DOMAIN), {"n": 2000, "l": 0}, None)
        self.assertEqual(cmd[3], "[] -> { [i, j] : 0 <= i < 2000 and i <= j < 2000 }")

    def test_missing_without_probe(self):
        with self.assertRaisesRegex(MaxcutDomainError, "--maxcut-param"):
            resolve_domain(maxcut_cmd(NPDP_DOMAIN), {"n": 2000}, None)


@unittest.skipIf(CC is None, "no C compiler found")
class ProbeTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = Path(self._dir.name)
        (self.dir / "sizes.h").write_text("#define N 300\n#define M (2 * N)\n")
        self.source = '#include "sizes.h"\nint main(void) { return 0; }\n'
        self.cmd = [str(CC), "-iquote", str(self.dir)]

    def tearDown(self):
        self._dir.cleanup()

    def test_reads_macros(self):
        values = probe_macro_values(["_PB_N", "M", "unknown"], self.source, self.cmd, self.dir)
        self.assertEqual(values, {"_PB_N": 300, "M": 600})

    def test_explicit_wins_over_macro(self):
        cmd = resolve_domain(
            maxcut_cmd(PB_DOMAIN), {"_PB_N": 20}, (self.source, self.cmd, self.dir)
        )
        self.assertIn("t2 < 20", cmd[3])

    def test_build_error(self):
        with self.assertRaises(MaxcutDomainError):
            probe_macro_values(["N"], '#include "missing.h"\n', self.cmd, self.dir)


FAKE_GEN_MAXCUT = """import sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.write_text("/* " + repr(sys.argv[1:]) + " */\\n#define MAXCUT_OK 1\\n")
"""

GENERATED = """#include <stdio.h>
#include "sizes.h"
/* max_cut_volume() comes from maxcut.h.
 * Regenerate it for THIS transformed domain (set --t to your DIV0 value):
    python3 gen_maxcut.py \\\\
      --domain "DOMAIN" \\\\
      --t $((DIV0 * 2)) \\\\
      --func max_cut_volume \\\\
      --out maxcut.h
 */
#include "maxcut.h"
int main(void) { printf("%d\\n", MAXCUT_OK); return 0; }
"""


@unittest.skipIf(CC is None, "no C compiler found")
class GenMaxcutStepTest(unittest.TestCase):
    """The step on a Pesto-like source, with a fake gen_maxcut.py."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.dir = Path(self._dir.name)
        (self.dir / "sizes.h").write_text("#define N 300\n")
        self.script = self.dir / "gen_maxcut.py"
        self.script.write_text(FAKE_GEN_MAXCUT)
        self.src = self.dir / "bench.c"

    def tearDown(self):
        self._dir.cleanup()

    def build(self, domain, explicit=None, instantiate=True):
        self.src.write_text(GENERATED.replace("DOMAIN", domain))
        step = FTRunBuilderStepGenMaxcut(
            self.script,
            instantiate=instantiate,
            explicit_values=explicit,
            probe_compile=(Path(CC), [], []),
        )
        run = (
            FTRunBuilder(self.dir)
            .from_sources([self.src])
            .with_params((FTParamInstance("DIV0", 8),))
            .add_transform(step)
            .compile(Path(CC), [], [])
            .build()
        )
        self.addCleanup(run.cleanup)
        return run

    def maxcut_argv(self, run):
        return next(argv for step, argv in run.build_commands if step == "gen_maxcut")

    def test_domain_instantiated_from_macro(self):
        run = self.build(PB_DOMAIN)
        self.assertIsNone(run.build_error)
        argv = self.maxcut_argv(run)
        self.assertEqual(argv[argv.index("--domain") + 1],
                         "[] -> { [t2, t4] : 0 <= t2 < 300 and 0 <= t4 < 4*300 }")
        self.assertEqual(argv[argv.index("--t") + 1], "16")
        self.assertIn("4*300", (run.workdir / "maxcut.h").read_text())

    def test_explicit_value(self):
        run = self.build(NPDP_DOMAIN, explicit={"n": 50, "l": 0})
        argv = self.maxcut_argv(run)
        self.assertIn("j < 50", argv[argv.index("--domain") + 1])

    def test_missing_value_fails_build(self):
        run = self.build(NPDP_DOMAIN, explicit={"n": 50})
        self.assertIn("Build failed", run.build_error)

    def test_without_instantiation(self):
        run = self.build(PB_DOMAIN, instantiate=False)
        argv = self.maxcut_argv(run)
        self.assertEqual(argv[argv.index("--domain") + 1], PB_DOMAIN)


if __name__ == "__main__":
    unittest.main()
