"""A single execution of a benchmark binary."""

import logging
import math
import os
import re
import subprocess
import time

from collections.abc import Callable
from pathlib import Path
from typing import Optional

from .params import FTParamInstance
from .workdir import remove_workdir

logger = logging.getLogger("finetune")

# error_message of a run killed by --timeout
TIMEOUT_ERROR = "Timeout expired"
# error_message of a sweep run killed by --sweep-timeout-ratio: it was already
# slower than the --top-n best, so it could not be kept
PRUNED_ERROR = "Pruned"

_TIME_LINE = re.compile(r"^\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*$")


def parse_kernel_time(stdout: str) -> tuple[Optional[float], Optional[str]]:
    """Extract the kernel time from the program stdout.

    stdout must contain exactly one line that is a finite number
    (PolyBench and NPDP print it with "%0.6f\\n"). Returns (time, None) on
    success, (None, reason) otherwise.
    """
    values = [float(line) for line in stdout.splitlines() if _TIME_LINE.match(line)]
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return None, "no time output"
    if len(values) > 1:
        return None, "ambiguous time output"
    return values[0], None


class FTRun:
    """FTRun represents a single run of the benchmark with a given set of parameters.
    It can have a compile step if the benchmark needs to be compiled with the given parameters.
    Other processing steps can be added. Thoses steps are executed for each run. This means that
    those steps should depend on the parameters.
    Else they should be moved to the FTExperiment class.
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(self, params: tuple[FTParamInstance, ...], command: list[str]):
        self.params: tuple[FTParamInstance, ...] = params

        self.command: list[str] = list(command)

        self.exit_code: Optional[int] = None
        self.kernel_execution_time: Optional[float] = None
        # wall-clock time of the last exec(): startup, initialization and kernel
        self.wall_time: Optional[float] = None

        self.stderr_fd: Optional[int] = None

        self.cleanup_files: list[Path] = []
        self.error_message: Optional[str] = None

        # Set when the binary could not be built. exec() is then a no-op
        # and the run reports an error.
        self.build_error: Optional[str] = None

        # Directory holding the copied sources, generated files and binary.
        # Removed by cleanup().
        self.workdir: Optional[Path] = None

        # (step name, argv) of the commands that built the binary
        self.build_commands: list[tuple[str, list[str]]] = []

        # Called by log_result(). Used by FTExperiment to record sweep results.
        self.on_result: Optional[Callable[["FTRun"], None]] = None

    def exec(
        self, env: Optional[dict[str, str]] = None, timeout: float | None = None
    ) -> None:
        """Execute the run
        An FTRun is a single run of the benchmark with a given set of parameters.
        `env` is added on top of the current environment.
        """
        if timeout == 0:
            timeout = None

        self.exit_code = None
        self.kernel_execution_time = None
        self.wall_time = None
        self.error_message = None

        if self.build_error:
            self.error_message = self.build_error
            return

        run_env = {**os.environ, **env} if env is not None else None

        start = time.monotonic()
        try:
            proc = subprocess.Popen(
                self.command,
                stdout=subprocess.PIPE,
                stderr=self.stderr_fd if self.stderr_fd else subprocess.PIPE,
                text=True,
                env=run_env,
                cwd=self.workdir,
                restore_signals=False,
            )
        except OSError as e:
            logger.error("Failed to start binary '%s': %s", self.command[0], e)
            self.error_message = "Failed to start"
            return

        try:
            stdout, _ = proc.communicate(timeout=timeout)
            self.wall_time = time.monotonic() - start
            self.exit_code = proc.returncode
            self.kernel_execution_time, reason = parse_kernel_time(stdout)
            if reason and self.exit_code == 0:
                self.error_message = reason
        except subprocess.TimeoutExpired:
            assert timeout is not None
            proc.kill()
            proc.wait()
            self.exit_code = -1
            self.kernel_execution_time = float(timeout)
            self.error_message = TIMEOUT_ERROR
        except subprocess.SubprocessError as e:
            proc.kill()
            proc.wait()
            logger.error("Failed to run binary: %s", e)
        except BaseException:
            # KeyboardInterrupt: do not leave the child running
            proc.kill()
            proc.wait()
            raise

    def cleanup(self) -> None:
        """Cleanup the run
        This will remove any file generated by the run, such as output files.
        """
        for file in self.cleanup_files:
            if file.exists():
                try:
                    file.unlink()
                except OSError as e:
                    logger.warning("Failed to remove file '%s': %s", file, e)
        if self.workdir is not None:
            remove_workdir(self.workdir)
            self.workdir = None

    def has_error(self) -> bool:
        """Check if an error occurred during the run."""
        return (
            self.exit_code is not None and self.exit_code != 0
        ) or self.kernel_execution_time is None

    def log_result(self, logger_instance: logging.Logger) -> None:
        """Log the result of the run."""
        score_str = ""
        # Log the result
        if self.has_error():
            # If the run has an error, we log it as N/A
            score_str += "N/A"
            if self.error_message:
                if self.error_message in (TIMEOUT_ERROR, PRUNED_ERROR):
                    score_str = f"{self.kernel_execution_time:.2f}"
                score_str += f" ({self.error_message})"
            elif self.exit_code is not None:
                # If there is an exit code, we log it
                score_str += f" (exit code: {self.exit_code})"
        else:  # valid run with execution time
            # add execution time to log
            score_str += f"{self.kernel_execution_time:.6f}"

        logger_instance.info(
            "\t%s%s",
            " ".join(f"{str(p.value)[:15]:<15}" for p in self.params),
            score_str,
        )
        if self.on_result is not None:
            self.on_result(self)

    def error_str(self) -> Optional[str]:
        """Short description of the error, None if the run succeeded."""
        if not self.has_error():
            return None
        if self.error_message:
            return self.error_message
        if self.exit_code is not None:
            return f"exit code {self.exit_code}"
        return "no time output"
