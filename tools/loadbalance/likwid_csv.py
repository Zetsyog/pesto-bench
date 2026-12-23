"""Parse the CSV file of `likwid-perfctr -m -o out.csv` (marker API) and reduce it to
per-CPU values and balance indicators.

The file is a sequence of tables, each introduced by a line

    TABLE,Region <name>,Group <n> <kind>,<group>,<rows>

with kind `Raw`, `Raw Stat`, `Metric` or `Metric Stat`. In the per-CPU tables
(`Raw`, `Metric`) a header row names the columns `HWThread <k>`; every other row starts
with a label (an event and its counter, a metric, or a region info such as
`RDTSC Runtime [s]`) followed by one value per CPU. The Stat tables are recomputed from the
per-CPU values and ignored.
"""

import csv
import io
import re

from dataclasses import dataclass, field
from typing import Optional

_TABLE = re.compile(r"^Region (?P<region>.+)$")
_KIND = re.compile(r"^Group \d+ (?P<kind>Raw|Raw Stat|Metric|Metric Stat)$")
_CPU = re.compile(r"^HWThread (\d+)$")

# events of unhalted core cycles, by architecture (CLOCK group)
BUSY_EVENTS = ("CPU_CLK_UNHALTED_CORE", "CPU_CLOCKS_UNHALTED", "ACTUAL_CPU_CLOCK")
RUNTIME_LABELS = ("RDTSC Runtime [s]", "Runtime (RDTSC) [s]")
FLOP_RATE = re.compile(r"^DP \[MFLOP/s\]$")
MEM_BW = re.compile(r"^Memory bandwidth \[MBytes/s\]$")


@dataclass
class Region:
    """Per-CPU values of one marker region."""

    name: str
    group: str = ""
    cpus: list[int] = field(default_factory=list)
    raw: dict[str, list[Optional[float]]] = field(default_factory=dict)  # event or region info
    metric: dict[str, list[Optional[float]]] = field(default_factory=dict)


def _num(text: str) -> Optional[float]:
    try:
        v = float(text)
    except ValueError:
        return None
    return v if v == v else None  # NaN -> None


def parse(text: str) -> dict[str, Region]:
    """Regions of a likwid-perfctr CSV file, by name."""
    regions: dict[str, Region] = {}
    region: Optional[Region] = None
    kind = ""
    cols: list[tuple[int, int]] = []  # (column index, cpu)
    for row in csv.reader(io.StringIO(text)):
        row = [c.strip() for c in row]
        while row and row[-1] == "":
            row.pop()
        if not row:
            continue
        if row[0] == "TABLE":
            m = _TABLE.match(row[1]) if len(row) > 1 else None
            k = _KIND.match(row[2]) if len(row) > 2 else None
            if m and k:
                region = regions.setdefault(m["region"], Region(m["region"]))
                region.group = row[3] if len(row) > 3 else region.group
                kind = k["kind"]
            else:
                region, kind = None, ""
            cols = []
            continue
        if region is None or kind not in ("Raw", "Metric"):
            continue
        header = [(j, int(m.group(1))) for j, c in enumerate(row) if (m := _CPU.match(c))]
        if header:
            cols = header
            if not region.cpus:
                region.cpus = [cpu for _, cpu in cols]
            continue
        if not cols:
            continue
        label = row[0]
        values = [_num(row[j]) if j < len(row) else None for j, _ in cols]
        (region.raw if kind == "Raw" else region.metric)[label] = values
    return regions


def balance(values: list[Optional[float]]) -> Optional[float]:
    """avg / max over every CPU (a CPU without a value counts 0): 1 is perfect."""
    vals = [v or 0.0 for v in values]
    top = max(vals, default=0.0)
    return sum(vals) / len(vals) / top if top > 0 else None


def _first(table: dict[str, list[Optional[float]]], names) -> Optional[tuple[str, list]]:
    for name, values in table.items():
        base = name.split()[0] if name else name
        if any(name == n or base == n for n in names):
            return name, values
    return None


def summarize(region: Region) -> dict:
    """Balance indicators of one region over the measured CPUs.

    - every raw event: per-CPU values, sum and balance (avg/max);
    - busy: unhalted core cycles (CLOCK group), balance = share of the CPUs' time spent
      working, when run with a passive wait policy;
    - flops: DP MFLOP/s x runtime per CPU (FLOPS_DP group);
    - mem_bw: memory bandwidth, measured per socket, so only its sum is meaningful.
    """
    out: dict = {"group": region.group, "cpus": region.cpus, "events": {}}
    for name, values in region.raw.items():
        vals = [v or 0.0 for v in values]
        out["events"][name] = {"sum": sum(vals), "balance": balance(values), "per_cpu": values}
    runtime = _first(region.raw, RUNTIME_LABELS) or _first(region.metric, RUNTIME_LABELS)
    if runtime:
        out["runtime_max"] = max((v or 0.0 for v in runtime[1]), default=0.0)
        out["runtime_balance"] = balance(runtime[1])
    busy = _first(region.raw, BUSY_EVENTS)
    if busy:
        out["busy_event"] = busy[0]
        out["busy_balance"] = balance(busy[1])
    rate = next((v for k, v in region.metric.items() if FLOP_RATE.match(k)), None)
    if rate and runtime:
        flops = [(r or 0.0) * 1e6 * (t or 0.0) for r, t in zip(rate, runtime[1])]
        out["flops_total"] = sum(flops)
        out["flops_balance"] = balance(flops)
    bw = next((v for k, v in region.metric.items() if MEM_BW.match(k)), None)
    if bw:
        out["mem_bw_sum"] = sum(v or 0.0 for v in bw)
    return out
