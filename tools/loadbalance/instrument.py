"""Source instrumentation for the load-balance evaluation (scripts/article/loadbalance.py).

Three transforms, applied after every finetune transformation (Pluto, OpenMP schedule,
maxcut) and just before compilation, on the benchmark source only (not polybench.c,
which has its own parallel loop):

- StepAwkLoadBalance: Pesto's instrument_omp.awk (per-thread points and time per
  parallel region), with tools/loadbalance/loadbalance.h;
- StepLikwid(kernel=True): one LIKWID marker region "kernel" around the timed kernel
  (polybench_start/stop_instruments, NPDP_TIMER_START/STOP);
- StepLikwid(regions=True): one LIKWID marker region "r<k>" per parallel loop nest:
  `#pragma omp parallel for C` becomes `#pragma omp parallel C1 { START; #pragma omp
  for C2 nowait <loop> STOP; }` so that each thread stops its counters when its own
  iterations are done.
"""

import re
import shutil
import subprocess

from collections.abc import Callable
from pathlib import Path
from typing import Optional

from finetune.params import FTParamInstance
from finetune.transforms import (
    FTBuildContext,
    FTRunBuilderTransform,
    FTTransformSourceBundle,
)

HERE = Path(__file__).resolve().parent
LB_HEADER = HERE / "loadbalance.h"

# clauses that belong to `parallel`, the others go to `for`
PARALLEL_CLAUSES = {"num_threads", "if", "proc_bind", "shared", "default", "copyin"}

_PAR_FOR = re.compile(r"^(\s*)#\s*pragma\s+omp\s+parallel\s+for\b(.*)$")
_KERNEL_START = re.compile(r"^\s*(polybench_start_instruments|NPDP_TIMER_START)\s*;")
_KERNEL_STOP = re.compile(r"^\s*(polybench_stop_instruments|NPDP_TIMER_STOP)\s*;")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/")
_STRING = re.compile(r'"(\\.|[^"\\])*"|\'(\\.|[^\'\\])*\'')

LIKWID_HEADER = """\
#ifdef LIKWID_PERFMON
#include <likwid-marker.h>
#else
#define LIKWID_MARKER_INIT
#define LIKWID_MARKER_THREADINIT
#define LIKWID_MARKER_REGISTER(regionTag)
#define LIKWID_MARKER_START(regionTag)
#define LIKWID_MARKER_STOP(regionTag)
#define LIKWID_MARKER_CLOSE
#endif
"""


class InstrumentError(Exception):
    """The source does not have the expected shape."""


def bench_filter(bench_source: Path) -> Callable[[Path], bool]:
    """Predicate selecting the files derived from the benchmark source.

    The finetune transforms only add suffixes (gemm.hybrid.c -> gemm.hybrid.pluto.omp.c),
    so the files of the benchmark start with the first dotted part of its name.
    """
    prefix = bench_source.name.split(".")[0] + "."
    return lambda path: path.name.startswith(prefix)


def _code(line: str) -> str:
    """A C line without its strings and comments (a block comment must end on the line)."""
    return _BLOCK_COMMENT.sub(" ", _STRING.sub('""', line)).split("//")[0]


def _after_header(line: str) -> str:
    """What follows the parenthesized header of `for (...)` on the line."""
    k = line.index("(")
    depth = 0
    for j in range(k, len(line)):
        depth += line[j] == "("
        depth -= line[j] == ")"
        if depth == 0:
            return line[j + 1 :]
    return ""


_FOR = re.compile(r"^\s*for\s*\(")


def join_for_headers(text: str) -> str:
    """Put every `for (...)` header on one line, with its `{` when it is alone on the next one.

    clang-format (the gen_pesto scripts format Pesto's output) splits long headers over
    several lines; instrument_omp.awk only sees a loop whose `for (` line ends with `{`, and
    would count no point in such innermost loops. Only whitespace changes.
    """
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _FOR.match(line):
            code = _code(line)
            depth = code.count("(") - code.count(")")
            while depth > 0 and i + 1 < len(lines):
                i += 1
                nxt = lines[i].strip()
                line = line.rstrip() + " " + nxt
                code = _code(nxt)
                depth += code.count("(") - code.count(")")
            if not _code(line).rstrip().endswith("{") and i + 1 < len(lines) and lines[i + 1].strip() == "{":
                i += 1
                line = line.rstrip() + " {"
        out.append(line)
        i += 1
    return "\n".join(out)


def split_clauses(text: str) -> list[str]:
    """OpenMP clauses of a pragma tail: `a(x, f(y)) b c(z)` -> ['a(x, f(y))', 'b', 'c(z)']."""
    clauses, i, n = [], 0, len(text)
    while i < n:
        while i < n and (text[i].isspace() or text[i] == ","):
            i += 1
        if i >= n:
            break
        j = i
        while j < n and (text[j].isalnum() or text[j] == "_"):
            j += 1
        if j == i:
            raise InstrumentError(f"cannot parse OpenMP clauses: {text!r}")
        k = j
        while k < n and text[k].isspace():
            k += 1
        if k < n and text[k] == "(":
            depth = 0
            while k < n:
                depth += text[k] == "("
                depth -= text[k] == ")"
                k += 1
                if depth == 0:
                    break
            if depth:
                raise InstrumentError(f"unbalanced parentheses in OpenMP clauses: {text!r}")
            clauses.append(text[i:j] + re.sub(r"\s+", " ", text[j:k].strip()))
            i = k
        else:
            clauses.append(text[i:j])
            i = j
    return clauses


def _clause_name(clause: str) -> str:
    return clause.split("(")[0].strip()


def _loop_end(lines: list[str], start: int) -> int:
    """Index of the last line of the loop that starts at lines[start]."""
    depth, opened = 0, False
    for k in range(start, len(lines)):
        code = _code(lines[k])
        opened = opened or "{" in code
        depth += code.count("{") - code.count("}")
        if opened and depth <= 0:
            return k
        body = _after_header(code) if k == start else code
        if not opened and body.strip().endswith(";"):
            return k  # loop body without braces: a single statement
    raise InstrumentError(f"end of the loop at line {start + 1} not found")


def instrument_regions(text: str, prefix: str = "r") -> tuple[str, list[str]]:
    """Wrap every `#pragma omp parallel for` loop in a LIKWID region. Returns (text, names)."""
    lines = text.split("\n")
    out: list[str] = []
    names: list[str] = []
    i = 0
    while i < len(lines):
        m = _PAR_FOR.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        indent, tail = m.group(1), m.group(2)
        while tail.rstrip().endswith("\\"):  # continuation lines
            i += 1
            if i >= len(lines):
                raise InstrumentError("pragma continued past the end of the file")
            tail = tail.rstrip()[:-1] + " " + lines[i].strip()
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines) or not re.match(r"^\s*for\s*\(", lines[i]):
            raise InstrumentError(f"no for loop after the parallel for pragma at line {i}")
        end = _loop_end(lines, i)
        clauses = split_clauses(tail)
        par = [c for c in clauses if _clause_name(c) in PARALLEL_CLAUSES]
        for_ = [c for c in clauses if _clause_name(c) not in PARALLEL_CLAUSES and c != "nowait"]
        name = f"{prefix}{len(names)}"
        names.append(name)
        out.append(f"{indent}#pragma omp parallel {' '.join(par)}".rstrip())
        out.append(f"{indent}{{")
        out.append(f'{indent}LIKWID_MARKER_START("{name}");')
        out.append(f"{indent}#pragma omp for {' '.join(for_ + ['nowait'])}")
        out.extend(lines[i : end + 1])
        out.append(f'{indent}LIKWID_MARKER_STOP("{name}");')
        out.append(f"{indent}}}")
        i = end + 1
    return "\n".join(out), names


def instrument_likwid(text: str, kernel: bool, regions: bool) -> tuple[str, list[str]]:
    """LIKWID markers: init/close around the timed kernel, a "kernel" region and/or one
    region per parallel nest. Returns (text, region names)."""
    names: list[str] = []
    if regions:
        text, names = instrument_regions(join_for_headers(text))
    if kernel:
        names = ["kernel"] + names
    lines = text.split("\n")
    starts = [k for k, line in enumerate(lines) if _KERNEL_START.match(line)]
    stops = [k for k, line in enumerate(lines) if _KERNEL_STOP.match(line)]
    if len(starts) != 1 or len(stops) != 1 or stops[0] < starts[0]:
        raise InstrumentError(
            "expected one polybench_start/stop_instruments or NPDP_TIMER_START/STOP pair, "
            f"found {len(starts)} start(s) and {len(stops)} stop(s)"
        )
    start, stop = starts[0], stops[0]
    register = " ".join(f'LIKWID_MARKER_REGISTER("{n}");' for n in names)
    init = f"LIKWID_MARKER_INIT;\n#pragma omp parallel\n{{ LIKWID_MARKER_THREADINIT; {register} }}"
    out = lines[:start] + [init, lines[start]]
    if kernel:
        out.append('#pragma omp parallel\n{ LIKWID_MARKER_START("kernel"); }')
    out += lines[start + 1 : stop]
    if kernel:
        out.append('#pragma omp parallel\n{ LIKWID_MARKER_STOP("kernel"); }')
    out += [lines[stop], "LIKWID_MARKER_CLOSE;"] + lines[stop + 1 :]
    return LIKWID_HEADER + "\n".join(out), names


class _BenchTransform(FTRunBuilderTransform):
    """Rewrites the benchmark source to <name>.<suffix>.c; other sources are kept."""

    suffix = "instr"

    def __init__(self, is_bench: Callable[[Path], bool]):
        super().__init__()
        self._is_bench = is_bench
        self.error: Optional[str] = None
        self.output: Optional[Path] = None  # the instrumented source, once applied

    def rewrite(self, src: Path, out: Path, ctx: FTBuildContext) -> None:
        """Write the instrumented src to out. Raises InstrumentError."""
        raise NotImplementedError

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        bundle = FTTransformSourceBundle([], [], [])
        done = 0
        for src in input_bundle.sources:
            if not (src.is_file() and self._is_bench(src)):
                bundle.sources.append(src)
                continue
            out = src.with_suffix(f".{self.suffix}.c")
            try:
                self.rewrite(src, out, ctx)
            except (InstrumentError, OSError, subprocess.SubprocessError) as e:
                self.error = f"{type(self).__name__}: {e}"
                return None
            self.output = out
            bundle.sources.append(out)
            bundle.generated_files.append(out)
            done += 1
        if done != 1:
            self.error = f"{type(self).__name__}: {done} benchmark sources found, expected 1"
            return None
        return bundle


class StepAwkLoadBalance(_BenchTransform):
    """Pesto's instrument_omp.awk, with tools/loadbalance/loadbalance.h next to the source."""

    suffix = "lb"

    def __init__(self, is_bench: Callable[[Path], bool], awk_script: Path, awk: str = "awk"):
        super().__init__(is_bench)
        self._awk_script = awk_script
        self._awk = awk

    def rewrite(self, src: Path, out: Path, ctx: FTBuildContext) -> None:
        joined = out.with_suffix(".joined.c")
        joined.write_text(join_for_headers(src.read_text(encoding="utf-8")), encoding="utf-8")
        cmd = [self._awk, "-f", str(self._awk_script), str(joined)]
        ctx.commands.append(("instrument", cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise InstrumentError(f"awk failed: {proc.stderr.strip()}")
        if "LB_BEGIN();" not in proc.stdout:
            raise InstrumentError("no '#pragma omp parallel for' region found")
        if "LB_REPORT();" not in proc.stdout.replace("/* LB_REPORT() non place", ""):
            raise InstrumentError("LB_REPORT() not placed: no 'return' in main")
        out.write_text(proc.stdout, encoding="utf-8")
        # the quoted include is found next to the source first
        shutil.copy2(LB_HEADER, ctx.workdir / LB_HEADER.name)


class StepLikwid(_BenchTransform):
    """LIKWID markers around the kernel and/or each parallel nest."""

    def __init__(self, is_bench: Callable[[Path], bool], kernel: bool, regions: bool):
        super().__init__(is_bench)
        self.suffix = "likwid_" + "_".join(n for n, on in (("kernel", kernel), ("regions", regions)) if on)
        self._kernel = kernel
        self._regions = regions
        self.regions: list[str] = []

    def rewrite(self, src: Path, out: Path, ctx: FTBuildContext) -> None:
        text, self.regions = instrument_likwid(
            src.read_text(encoding="utf-8"), kernel=self._kernel, regions=self._regions
        )
        out.write_text(text, encoding="utf-8")
