"""Save incorrect runs of the correctness check (`--save-incorrect DIR`).

Layout (see doc/Finetune.md, "Correctness check"):

    DIR/<YYYYmmdd-HHMMSS>_<benchmark>/
      baseline/            baseline sources, binary, baseline.dump.gz
      <NAME=value_...>/    sources, generated files, binary, output.dump.gz,
                           info.json, rerun.sh
"""

import datetime
import gzip
import json
import logging
import shlex
import shutil

from pathlib import Path
from typing import Any, Optional

from .compare import CompareResult
from .options import FTOptions
from .params import FTParamInstance
from .results import _clean
from .run import FTRun
from .workdir import forget_workdir

logger = logging.getLogger("finetune")

COMPARE_SCRIPT = Path(__file__).resolve().parent / "compare.py"
BASELINE_DUMP = "baseline.dump"
OUTPUT_DUMP = "output.dump"


def _gzip(path: Path) -> Path:
    """Compress path to path.gz and remove the original."""
    out = path.with_name(path.name + ".gz")
    with open(path, "rb") as fin, gzip.open(out, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    path.unlink()
    return out


def _unique_dir(path: Path) -> Path:
    """path, or path_2, path_3, ... if it already exists."""
    candidate, n = path, 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.name}_{n}")
    return candidate


def _rewrite(argv: list[str], old: Path, new: Path) -> list[str]:
    return [arg.replace(str(old), str(new)) for arg in argv]


def _move_run(ftrun: FTRun, dest: Path) -> tuple[Path, list[tuple[str, list[str]]], list[str]]:
    """Move the run's work dir to dest. Returns (dest, build commands, run command)
    with paths rewritten to dest. The run no longer owns the directory."""
    assert ftrun.workdir is not None
    old = ftrun.workdir
    shutil.move(str(old), str(dest))
    forget_workdir(old)
    ftrun.workdir = None  # cleanup() must not remove the saved files
    commands = [(step, _rewrite(argv, old, dest)) for step, argv in ftrun.build_commands]
    return dest, commands, _rewrite(ftrun.command, old, dest)


def params_dirname(params: tuple[FTParamInstance, ...]) -> str:
    """Directory name of a configuration: NAME=value joined with '_'."""
    return "_".join(f"{p.name}={p.value}" for p in params) or "run"


class IncorrectRunSaver:
    """Saves the incorrect runs of one experiment."""

    def __init__(self, root: Path, options: FTOptions):
        self.root = root
        self.options = options
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        bench = options.sources[-1].stem if options.sources else "benchmark"
        self._name = f"{stamp}_{bench}"
        self.experiment_dir: Optional[Path] = None
        self._baseline_run: Optional[FTRun] = None
        self._baseline_hash: Optional[str] = None

    def set_baseline(self, baseline_run: FTRun, baseline_hash: str) -> None:
        """Baseline run (its work dir holds baseline.dump). Copied at the first save."""
        self._baseline_run = baseline_run
        self._baseline_hash = baseline_hash

    def _experiment_dir(self) -> Path:
        if self.experiment_dir is None:
            self.experiment_dir = _unique_dir(self.root / self._name)
            self.experiment_dir.mkdir(parents=True)
            if self._baseline_run is not None and self._baseline_run.workdir:
                # copied, not moved: the check still reads the baseline dump
                dest = self.experiment_dir / "baseline"
                shutil.copytree(self._baseline_run.workdir, dest)
                if (dest / BASELINE_DUMP).exists():
                    _gzip(dest / BASELINE_DUMP)
        return self.experiment_dir

    def save(
        self,
        ftrun: FTRun,
        params: tuple[FTParamInstance, ...],
        result: CompareResult,
        output_hash: Optional[str],
    ) -> Optional[Path]:
        """Save an incorrect run. Returns its directory, None if saving failed."""
        try:
            exp = self._experiment_dir()
            dest, commands, run_cmd = _move_run(
                ftrun, _unique_dir(exp / params_dirname(params))
            )
            if (dest / OUTPUT_DUMP).exists():
                _gzip(dest / OUTPUT_DUMP)
            (dest / "info.json").write_text(
                json.dumps(
                    self._info(params, result, output_hash, commands, run_cmd, dest),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            rerun = dest / "rerun.sh"
            rerun.write_text(self._rerun_script(run_cmd, dest), encoding="utf-8")
            rerun.chmod(0o755)
        except OSError as e:
            logger.error("Failed to save the incorrect run: %s", e)
            return None
        logger.info(
            "Saved incorrect run {%s} to '%s'.",
            ", ".join(f"{p.name}={p.value}" for p in params),
            dest,
        )
        return dest

    def _info(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        params: tuple[FTParamInstance, ...],
        result: CompareResult,
        output_hash: Optional[str],
        commands: list[tuple[str, list[str]]],
        run_cmd: list[str],
        dest: Path,
    ) -> dict[str, Any]:
        options = self.options
        return _clean(
            {
                "params": {p.name: p.value for p in params},
                "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "sources": [str(s) for s in options.sources],
                "baseline_sources": [str(s) for s in options.output_dump_baseline_sources],
                "comparison": {
                    "equal": result.equal,
                    "n_values": result.n_values,
                    "n_mismatches": result.n_mismatches,
                    "max_abs_err": result.max_abs_err,
                    "max_rel_err": result.max_rel_err,
                    "rtol": options.output_compare_rtol,
                    "atol": options.output_compare_atol,
                    "first_mismatch": result.first_mismatch,
                    "output_hash": output_hash,
                    "baseline_hash": self._baseline_hash,
                },
                "mismatches": [m._asdict() for m in result.mismatches],
                "commands": [{"step": s, "argv": a} for s, a in commands]
                + [{"step": "run", "argv": run_cmd, "cwd": str(dest)}],
                "env": options.env,
                "files": {
                    "output_dump": OUTPUT_DUMP + ".gz",
                    "baseline_dump": f"../baseline/{BASELINE_DUMP}.gz",
                    "rerun": "rerun.sh",
                },
            }
        )

    def _rerun_script(self, run_cmd: list[str], dest: Path) -> str:
        options = self.options
        binary = "./" + Path(run_cmd[0]).name if run_cmd else "./<missing binary>"
        exports = "".join(
            f"export {k}={shlex.quote(v)}\n" for k, v in options.env.items()
        )
        return f"""#!/usr/bin/env bash
# Re-run this incorrect configuration and compare its output with the baseline.
# Saved by finetune from {dest}
set -u
cd "$(dirname "$0")"
{exports}{binary} 2> output.rerun.dump
status=$?
if [ "$status" -ne 0 ]; then
    echo "run failed with exit code $status" >&2
    exit "$status"
fi
python3 {shlex.quote(str(COMPARE_SCRIPT))} ../baseline/{BASELINE_DUMP}.gz output.rerun.dump \\
    --rtol {options.output_compare_rtol!r} --atol {options.output_compare_atol!r}
"""
