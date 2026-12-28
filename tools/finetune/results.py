"""Machine-readable results of an experiment (`-o results.json`, `-o results.csv`).

See doc/Finetune.md, section "Outputs", for the format.
"""

import csv
import json
import logging
import math
import subprocess

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .options import FTOptions
from .params import FTParamInstance

logger = logging.getLogger("finetune")

FORMAT_VERSION = 1
OUTPUT_SUFFIXES = (".json", ".csv")


def params_dict(params: tuple[FTParamInstance, ...]) -> dict[str, int]:
    """Parameter instances as {name: value}."""
    return {p.name: p.value for p in params}


@dataclass
class SweepRecord:
    """One run of the sweep (one run per configuration)."""

    params: dict[str, int]
    time: Optional[float]
    error: Optional[str]


@dataclass
class PerfRecord:
    """Re-measurement of one of the best configurations."""

    params: dict[str, int]
    sweep_time: float
    times: list[float]
    trimmed_mean: Optional[float] = None
    stddev: Optional[float] = None
    stddev_pct: Optional[float] = None
    error: Optional[str] = None


@dataclass
class CompareRecord:
    """Output comparison of one configuration with the baseline."""

    params: dict[str, int]
    hash: Optional[str] = None
    equal: bool = False
    n_values: int = 0
    n_mismatches: int = 0
    max_abs_err: Optional[float] = None
    max_rel_err: Optional[float] = None
    first_mismatch: Optional[str] = None
    error: Optional[str] = None
    saved_to: Optional[str] = None  # --save-incorrect directory of this run


@dataclass
class ExperimentResults:
    """Everything an experiment measured."""

    interrupted: bool = False
    sweep: list[SweepRecord] = field(default_factory=list)
    perf: list[PerfRecord] = field(default_factory=list)
    comparison_enabled: bool = False
    baseline_hash: Optional[str] = None
    baseline_error: Optional[str] = None
    comparisons: list[CompareRecord] = field(default_factory=list)

    def ranked_perf(self) -> list[PerfRecord]:
        """Successful perf records, fastest trimmed mean first."""
        ok = [r for r in self.perf if r.trimmed_mean is not None]
        return sorted(ok, key=lambda r: r.trimmed_mean)  # type: ignore[arg-type, return-value]

    def best(self) -> Optional[PerfRecord]:
        """Fastest configuration (trimmed mean), correct or not."""
        ranked = self.ranked_perf()
        return ranked[0] if ranked else None

    def best_correct(self) -> Optional[PerfRecord]:
        """Fastest configuration whose output matches the baseline."""
        correct = [c.params for c in self.comparisons if c.equal]
        return next((r for r in self.ranked_perf() if r.params in correct), None)

    def comparison_of(self, params: dict[str, int]) -> Optional[CompareRecord]:
        """Comparison record of a configuration, None if it was not checked."""
        return next((c for c in self.comparisons if c.params == params), None)


def _clean(value: Any) -> Any:
    """Replace non-finite floats (not valid JSON) by None, recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _compiler_version(options: FTOptions) -> Optional[str]:
    try:
        res = subprocess.run(
            [str(options.compiler_binary), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        return None
    lines = res.stdout.splitlines()
    return lines[0].strip() if lines else None


def options_dict(options: FTOptions) -> dict[str, Any]:
    """The options that define the experiment."""
    return {
        "sources": [str(s) for s in options.sources],
        "parameters": [str(p).replace("\t", " ") for p in options.parameters],
        "compiler": str(options.compiler_binary),
        "compiler_version": _compiler_version(options),
        "compiler_cflags": options.compiler_cflags,
        "compiler_extra_flags": options.compiler_extra_flags,
        "pluto": {
            "enabled": options.pluto_enabled,
            "binary": str(options.pluto_bin) if options.pluto_bin else None,
            "flags": options.pluto_flags,
            "custom_vec_pragma": options.pluto_custom_vec_pragma,
        },
        "force_omp_schedule": options.force_omp_schedule,
        "env": options.env,
        "timeout": options.timeout,
        "dump_timeout": options.dump_timeout,
        "sweep_timeout_ratio": options.sweep_timeout_ratio,
        "sweep_timeout_min": options.sweep_timeout_min,
        "sweep_order": options.sweep_order,
        "perf_nrun": options.perf_nrun,
        "perf_nmedianrun": options.perf_nmedianrun,
        "top_n": options.top_n_runs,
        "save_best": str(options.save_best) if options.save_best else None,
        "load_best": str(options.load_best) if options.load_best else None,
        "output_dump_baseline": [str(s) for s in options.output_dump_baseline_sources],
        "output_dump_flags": options.output_dump_extra_flags,
        "output_compare_rtol": options.output_compare_rtol,
        "output_compare_atol": options.output_compare_atol,
        "gen_maxcut": str(options.gen_maxcut_script) if options.gen_maxcut_script else None,
        "maxcut_instantiate": options.maxcut_instantiate,
        "maxcut_params": options.maxcut_params,
    }


def results_dict(results: ExperimentResults, options: FTOptions) -> dict[str, Any]:
    """The JSON document."""
    best = results.best()
    best_correct = results.best_correct()
    comparison = None
    if results.comparison_enabled:
        comparison = {
            "baseline_hash": results.baseline_hash,
            "baseline_error": results.baseline_error,
            "runs": [asdict(c) for c in results.comparisons],
        }
    return _clean(
        {
            "version": FORMAT_VERSION,
            "interrupted": results.interrupted,
            "options": options_dict(options),
            "sweep": [asdict(r) for r in results.sweep],
            "perf": [asdict(r) for r in results.perf],
            "comparison": comparison,
            "best": (
                {"params": best.params, "trimmed_mean": best.trimmed_mean}
                if best
                else None
            ),
            "best_correct": (
                {"params": best_correct.params, "trimmed_mean": best_correct.trimmed_mean}
                if best_correct
                else None
            ),
        }
    )


CSV_COLUMNS = [
    "sweep_time",
    "trimmed_mean",
    "stddev",
    "stddev_pct",
    "error",
    "correct",
    "max_abs_err",
    "max_rel_err",
]


def write_csv(path: Path, results: ExperimentResults, options: FTOptions) -> None:
    """One row per re-measured configuration, fastest first, failed ones last."""
    param_names = [p.name for p in options.parameters]
    rows = results.ranked_perf() + [r for r in results.perf if r.trimmed_mean is None]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(param_names + CSV_COLUMNS)
        for r in rows:
            comp = results.comparison_of(r.params)
            correct = "" if comp is None or comp.error else str(comp.equal).lower()
            values = [
                r.sweep_time,
                r.trimmed_mean,
                r.stddev,
                r.stddev_pct,
                r.error,
                correct,
                comp.max_abs_err if comp else None,
                comp.max_rel_err if comp else None,
            ]
            writer.writerow(
                [r.params.get(n, "") for n in param_names]
                + ["" if v is None else v for v in _clean(values)]
            )


def write_outputs(results: ExperimentResults, options: FTOptions) -> None:
    """Write every `-o` file. Errors are logged, not raised."""
    for path in options.outputs:
        try:
            if path.suffix == ".json":
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(results_dict(results, options), f, indent=2)
                    f.write("\n")
            else:
                write_csv(path, results, options)
            logger.info("Results written to '%s'.", path)
        except OSError as e:
            logger.error("Failed to write results to '%s': %s", path, e)
