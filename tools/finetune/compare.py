"""Tolerant comparison of benchmark output dumps.

Dumps are split into whitespace-separated tokens. Two numeric tokens match when
|run - base| <= atol + rtol * |base|. Any other token must match exactly, and
both dumps must have the same number of tokens.

Also usable as a script (stdlib only), e.g. from a saved run's rerun.sh:
    python3 compare.py BASELINE RUN [--rtol R] [--atol A]
Files ending in .gz are decompressed. Exit code: 0 if equal, 1 otherwise.
"""

import argparse
import gzip
import hashlib
import itertools
import math
import sys

from pathlib import Path
from typing import Iterator, NamedTuple, Optional


class Mismatch(NamedTuple):
    """One token that differs from the baseline."""

    index: int  # position of the token in the dump (0-based)
    line: int  # line number in the baseline dump
    expected: str
    got: str
    abs_err: Optional[float]  # None for text tokens or a length mismatch
    rel_err: Optional[float]


class CompareResult(NamedTuple):
    """Outcome of comparing a run dump with the baseline dump."""

    equal: bool
    n_values: int  # numeric tokens compared
    n_mismatches: int
    max_abs_err: float
    max_rel_err: float
    first_mismatch: Optional[str]
    mismatches: list[Mismatch] = []  # the first max_reported ones

    def summary(self) -> str:
        """One-line description for the log."""
        text = (
            f"{self.n_values} values, {self.n_mismatches} mismatches, "
            f"max abs err {self.max_abs_err:.3g}, max rel err {self.max_rel_err:.3g}"
        )
        if self.first_mismatch:
            text += f", first mismatch: {self.first_mismatch}"
        return text


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read by chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _tokens(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (line number, token) for every token of the file (.gz supported)."""
    with _open_text(path) as f:
        for lineno, line in enumerate(f, 1):
            for tok in line.split():
                yield lineno, tok


def _to_float(tok: str) -> Optional[float]:
    try:
        return float(tok)
    except ValueError:
        return None


def compare_dumps(  # pylint: disable=too-many-locals,too-many-branches
    baseline: Path,
    candidate: Path,
    rtol: float,
    atol: float,
    max_reported: int = 20,
) -> CompareResult:
    """Compare a candidate dump with the baseline dump.

    The first `max_reported` differences are returned in `mismatches`.
    """
    n_values = 0
    n_mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
    first: Optional[str] = None
    mismatches: list[Mismatch] = []

    def report(m: Mismatch) -> None:
        if len(mismatches) < max_reported:
            mismatches.append(m)

    for index, (base_item, cand_item) in enumerate(
        itertools.zip_longest(_tokens(baseline), _tokens(candidate))
    ):
        if base_item is None or cand_item is None:
            n_mismatches += 1
            if first is None:
                first = "output has a different number of tokens than the baseline"
            report(
                Mismatch(
                    index,
                    base_item[0] if base_item else 0,
                    base_item[1] if base_item else "<end of output>",
                    cand_item[1] if cand_item else "<end of output>",
                    None,
                    None,
                )
            )
            break

        (lineno, base_tok), (_, cand_tok) = base_item, cand_item
        base_val = _to_float(base_tok)
        cand_val = _to_float(cand_tok)

        if base_val is None or cand_val is None:
            # text token: must match exactly
            if base_tok != cand_tok:
                n_mismatches += 1
                if first is None:
                    first = f"line {lineno}: expected '{base_tok}', got '{cand_tok}'"
                report(Mismatch(index, lineno, base_tok, cand_tok, None, None))
            continue

        n_values += 1
        if math.isnan(base_val) or math.isnan(cand_val) or math.isinf(base_val):
            ok = (math.isnan(base_val) and math.isnan(cand_val)) or base_val == cand_val
            diff = 0.0 if ok else math.inf
        else:
            diff = abs(cand_val - base_val)
            ok = diff <= atol + rtol * abs(base_val)

        max_abs = max(max_abs, diff)
        rel = 0.0
        if diff > 0:
            rel = diff / abs(base_val) if base_val else math.inf
            max_rel = max(max_rel, rel)

        if not ok:
            n_mismatches += 1
            if first is None:
                first = f"line {lineno}: expected {base_tok}, got {cand_tok}"
            report(Mismatch(index, lineno, base_tok, cand_tok, diff, rel))

    return CompareResult(
        equal=n_mismatches == 0,
        n_values=n_values,
        n_mismatches=n_mismatches,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        first_mismatch=first,
        mismatches=mismatches,
    )


def main(argv: Optional[list[str]] = None) -> int:
    """Command line: compare two dumps, print the result, exit 0 if equal."""
    ap = argparse.ArgumentParser(
        description="Compare an output dump with a baseline dump (.gz supported)."
    )
    ap.add_argument("baseline", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--max-reported", type=int, default=20)
    args = ap.parse_args(argv)

    result = compare_dumps(
        args.baseline, args.run, args.rtol, args.atol, args.max_reported
    )
    print(("EQUAL: " if result.equal else "DIFFERENT: ") + result.summary())
    for m in result.mismatches:
        err = "" if m.abs_err is None else f"  abs err {m.abs_err:.3g}, rel err {m.rel_err:.3g}"
        print(f"  token {m.index} (line {m.line}): expected {m.expected}, got {m.got}{err}")
    return 0 if result.equal else 1


if __name__ == "__main__":
    sys.exit(main())
