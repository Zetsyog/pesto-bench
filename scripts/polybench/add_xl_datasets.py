#!/usr/bin/env python3
"""Add XL2..XL6 dataset sizes to a vanilla PolyBench/C 4.2.1 tree.

XLi sizes are EXTRALARGE sizes multiplied by i. Each benchmark header gets a
`#ifdef XLi_DATASET` block per extra dataset, and the "Default to
LARGE_DATASET" guard is extended so that selecting an XL dataset does not also
select LARGE.

Usage: add_xl_datasets.py <polybench_dir>

The script is idempotent: headers that already define XL2_DATASET are skipped.
"""

import re
import sys
from pathlib import Path

XL_FACTORS = range(2, 7)  # XL2 .. XL6
DEFAULT_GUARD = "!defined(EXTRALARGE_DATASET)"
SIZE_BLOCK_END = re.compile(r"^#\s*endif\s*/\*\s*!\(.*\)\s*\*/", re.MULTILINE)


def parse_spec(path: Path) -> dict:
    """Parse utilities/polybench.spec into {kernel: {category, params, sizes}}."""
    data = {}
    with path.open() as f:
        datasets = f.readline().split()[4:]
        for line in f:
            fields = line.split()
            if not fields:
                continue
            kernel, category = fields[0], fields[1]
            nparams = 0
            while not fields[3 + nparams].isdigit():
                nparams += 1
            params = fields[3 : 3 + nparams]
            values = list(map(int, fields[3 + nparams :]))
            sizes = {
                ds: values[i * nparams : (i + 1) * nparams]
                for i, ds in enumerate(datasets)
            }
            data[kernel] = {"category": category, "params": params, "sizes": sizes}
    return data


def xl_blocks(params: list, xl_sizes: list) -> str:
    out = []
    for factor in XL_FACTORS:
        out.append(f"#  ifdef XL{factor}_DATASET")
        for p, v in zip(params, xl_sizes):
            out.append(f"#   define {p} {v * factor}")
        out.append("#  endif\n")
    return "\n".join(out) + "\n"


def patch_header(header: Path, entry: dict) -> bool:
    text = header.read_text()
    if "XL2_DATASET" in text:
        return False
    if DEFAULT_GUARD not in text:
        raise RuntimeError(f"{header}: default dataset guard not found")
    match = SIZE_BLOCK_END.search(text)
    if match is None:
        raise RuntimeError(f"{header}: end of dataset size block not found")

    blocks = xl_blocks(entry["params"], entry["sizes"]["EXTRALARGE"])
    text = text[: match.start()] + blocks + text[match.start() :]
    xl_guards = "".join(f" && !defined(XL{i}_DATASET)" for i in XL_FACTORS)
    text = text.replace(DEFAULT_GUARD, DEFAULT_GUARD + xl_guards, 1)
    header.write_text(text)
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    root = Path(sys.argv[1])
    spec = parse_spec(root / "utilities" / "polybench.spec")
    patched = 0
    for kernel, entry in spec.items():
        header = root / entry["category"] / kernel / f"{kernel}.h"
        if not header.is_file():
            print(f"warning: {header} not found, skipping", file=sys.stderr)
            continue
        if patch_header(header, entry):
            patched += 1
    print(f"Added XL datasets to {patched} header(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
