"""Tolerant comparison of benchmark output dumps.

Dumps are split into whitespace-separated tokens. Two numeric tokens match when
|run - base| <= atol + rtol * |base|. Any other token must match exactly, and
both dumps must have the same number of tokens.
"""

import hashlib
import itertools
import math

from pathlib import Path
from typing import Iterator, NamedTuple, Optional


class CompareResult(NamedTuple):
    """Outcome of comparing a run dump with the baseline dump."""

    equal: bool
    n_values: int  # numeric tokens compared
    n_mismatches: int
    max_abs_err: float
    max_rel_err: float
    first_mismatch: Optional[str]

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


def _tokens(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (line number, token) for every token of the file."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            for tok in line.split():
                yield lineno, tok


def _to_float(tok: str) -> Optional[float]:
    try:
        return float(tok)
    except ValueError:
        return None


def compare_dumps(
    baseline: Path, candidate: Path, rtol: float, atol: float
) -> CompareResult:
    """Compare a candidate dump with the baseline dump."""
    n_values = 0
    n_mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
    first: Optional[str] = None

    for base_item, cand_item in itertools.zip_longest(
        _tokens(baseline), _tokens(candidate)
    ):
        if base_item is None or cand_item is None:
            n_mismatches += 1
            if first is None:
                first = "output has a different number of tokens than the baseline"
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
            continue

        n_values += 1
        if math.isnan(base_val) or math.isnan(cand_val) or math.isinf(base_val):
            ok = (math.isnan(base_val) and math.isnan(cand_val)) or base_val == cand_val
            diff = 0.0 if ok else math.inf
        else:
            diff = abs(cand_val - base_val)
            ok = diff <= atol + rtol * abs(base_val)

        max_abs = max(max_abs, diff)
        if diff > 0:
            max_rel = max(max_rel, diff / abs(base_val) if base_val else math.inf)

        if not ok:
            n_mismatches += 1
            if first is None:
                first = f"line {lineno}: expected {base_tok}, got {cand_tok}"

    return CompareResult(
        equal=n_mismatches == 0,
        n_values=n_values,
        n_mismatches=n_mismatches,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        first_mismatch=first,
    )
