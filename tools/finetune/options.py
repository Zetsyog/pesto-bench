"""Command line options of the finetune script."""

import sys
import argparse
import logging
import math
import shutil
import subprocess

from pathlib import Path
from typing import Optional

from .params import (
    FTParameter,
    FTParameterList,
    FTParameterSet,
    FTParamInstance,
    parse_param_expr,
)

logger = logging.getLogger("finetune")


class FTOptions:
    """Global options for the finetune script."""

    def __init__(self):
        self.parser = self._init_parser()

        self.sources: list[Path] = []
        self.log_output: Optional[Path] = None
        self.outputs: list[Path] = []
        self.save_best: Optional[Path] = None
        self.load_best: Optional[Path] = None
        # runs read from --load-best (fastest first), None without it
        self.loaded_best_runs: Optional[
            list[tuple[float, tuple[FTParamInstance, ...]]]
        ] = None
        self.loaded_best_complete: bool = True
        self.pluto_enabled: bool = False
        self.pluto_bin: Optional[Path] = None
        self.pluto_flags: list[str] = ["--tile", "--nounrolljam", "--parallel"]
        self.pluto_custom_vec_pragma: Optional[str] = None
        self.parameters: list[FTParameter] = []
        self.compiler_binary: Path = Path(shutil.which("gcc") or "gcc")
        self.compiler_cflags: list[str] = ["-march=native", "-O3", "-fopenmp"]
        self.compiler_extra_flags: list[str] = []
        self.top_n_runs: int = 20
        self.output_dump_baseline_sources: list[Path] = []
        self.output_dump_extra_flags: list[str] = []
        self.output_compare_rtol: float = 1e-5
        self.output_compare_atol: float = 1e-2
        self.env: dict[str, str] = {}
        self.save_incorrect: Optional[Path] = None
        self.force_omp_schedule: Optional[str] = None
        self.minimize_min_step: int = 500
        self.timeout: int = 0
        self.dump_timeout: int = 0
        # 0: off. Else a sweep run is killed after this ratio times the wall
        # time of the --top-n-th best sweep run (see experiment.py).
        self.sweep_timeout_ratio: float = 0.0
        # seconds before which --sweep-timeout-ratio never kills a run
        self.sweep_timeout_min: float = 1.0
        self.sweep_order: str = "product"
        self.work_dir: Optional[Path] = None
        self.perf_nrun: int = 5
        self.perf_nmedianrun: int = 3
        self.additional_includes: list[str] = []
        self.gen_maxcut_script: Optional[Path] = None
        self.maxcut_instantiate: bool = False
        self.maxcut_params: dict[str, int] = {}

    def _init_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="finetune",
            description="Finetune parameters for a benchmark to find best performance.",
        )
        parser.add_argument(
            "sources",
            default=None,
            nargs="*",
            type=Path,
            metavar="PATH",
            help="Path to the source file to be compiled and run.",
        )

        parser.add_argument(
            "--log-file",
            action="store",
            default=None,
            type=Path,
            required=False,
            metavar="LOG_FILE",
            dest="log_output",
            help="Path to the log file where the output will be written.",
        )

        parser.add_argument(
            "-o",
            "--output",
            action="append",
            default=[],
            type=Path,
            metavar="PATH",
            dest="outputs",
            help="Write the results to PATH. The format is given by the extension: "
            ".json (everything) or .csv (one row per re-measured configuration). "
            "Can be specified multiple times.",
        )

        parser.add_argument(
            "--save-best",
            default=None,
            type=Path,
            metavar="FILE",
            dest="save_best",
            help="Write the --top-n best configurations of the sweep and their "
            "sweep time to FILE (JSON), right after the sweep or when it is "
            "interrupted. Use it with --load-best to restart without the sweep.",
        )

        parser.add_argument(
            "--load-best",
            default=None,
            type=Path,
            metavar="FILE",
            dest="load_best",
            help="Skip the sweep and use the configurations of FILE (written by "
            "--save-best). --param is then optional; if given, its names must "
            "match the file.",
        )

        parser.add_argument(
            "--work-dir",
            default=None,
            type=Path,
            metavar="DIR",
            dest="work_dir",
            help="Directory where the per-run work directories are created. "
            "Default: the system temporary directory ($TMPDIR or /tmp).",
        )

        parser.add_argument(
            "--pluto",
            nargs="?",
            const=True,
            default=None,
            type=str,
            metavar="PLUTO_CMD",
            dest="pluto",
            help="Finetuning is done using Pluto.",
        )

        parser.add_argument(
            "--pluto-flags",
            action="extend",
            nargs="+",
            default=[],
            type=str,
            metavar="FLAG",
            dest="pluto_flags",
            help="Additional flags to pass to the Pluto compiler. "
            "Can be specified multiple times.",
        )

        parser.add_argument(
            "--pluto-custom-vec-pragma",
            default=None,
            type=str,
            dest="pluto_custom_vec_pragma",
            metavar="PRAGMA",
            help="Custom vectorization pragma to use with Pluto. "
            "If not specified, the default pragma will be used. ",
        )

        parser.add_argument(
            "--param",
            action="append",
            nargs=2,
            default=[],
            type=str,
            metavar=("NAME", "EXPR"),
            dest="experiment_params",
            help="Experiment parameters that must be finetuned. ",
        )

        parser.add_argument(
            "--compiler-cflags",
            action="extend",
            nargs="+",
            default=[],
            type=str,
            metavar="FLAG",
            dest="compiler_cflags",
            help="Extra flags to pass to the compiler when compiling the source file. "
            "Can be specified multiple times.",
        )

        parser.add_argument(
            "--compiler-extra-flags",
            action="extend",
            nargs="+",
            default=[],
            type=str,
            metavar="FLAG",
            dest="compiler_extra_flags",
            help="Extra flags to pass to the compiler when compiling the source file. ",
        )

        parser.add_argument(
            "-I",
            "--include-dir",
            action="extend",
            nargs="+",
            default=[],
            type=Path,
            metavar="PATH",
            dest="include_dirs",
            help="Additional include directories for the compiler. "
            "Can be specified multiple times.",
        )

        parser.add_argument(
            "--output-dump-baseline",
            action="extend",
            nargs="+",
            default=[],
            type=Path,
            metavar="PATH",
            dest="output_dump_baseline",
            help="Path to the the source(s) file(s) that will be used as "
            "a baseline for output comparison. ",
        )

        parser.add_argument(
            "--output-dump-flags",
            action="extend",
            nargs="+",
            default=["-DPOLYBENCH_DUMP_ARRAYS"],
            type=str,
            dest="output_dump_flags",
            metavar="FLAG",
            help="Extra flags to pass to the compiler when compiling the source file for output dumping. ",
        )

        parser.add_argument(
            "--output-compare-rtol",
            default=1e-5,
            type=float,
            metavar="RTOL",
            dest="output_compare_rtol",
            help="Relative tolerance when comparing numeric values of the output "
            "dump with the baseline: |run - base| <= atol + rtol * |base|. "
            "Default: 1e-5.",
        )

        parser.add_argument(
            "--output-compare-atol",
            default=1e-2,
            type=float,
            metavar="ATOL",
            dest="output_compare_atol",
            help="Absolute tolerance when comparing numeric values of the output "
            "dump with the baseline. Default: 1e-2. "
            "Use --output-compare-rtol 0 --output-compare-atol 0 for an exact comparison.",
        )

        parser.add_argument(
            "--compiler-bin",
            type=str,
            default=None,
            metavar="BIN",
            dest="compiler_binary",
            help="Path to the compiler binary to use for compilation. "
            "If not specified, the default compiler [gcc] will be used.",
        )

        parser.add_argument(
            "--env",
            type=Path,
            default=None,
            metavar="ENV_FILE",
            dest="env",
            help="Path to a file containing environment variables to load "
            "before running the benchmark. ",
        )

        parser.add_argument(
            "--save-incorrect",
            "--save-incorrect-sources",
            nargs="?",
            const=True,
            default=None,
            type=Path,
            metavar="DIR",
            dest="save_incorrect",
            help="Save every incorrect run of the correctness check (sources, "
            "generated files, binary, output dump, info.json, rerun.sh) under "
            "DIR/<date>_<benchmark>/<params>/. Default DIR: 'incorrect'. "
            "--save-incorrect-sources is an alias.",
        )

        parser.add_argument(
            "--force-omp-schedule",
            default=False,
            type=str,
            metavar="OMP_SCHEDULE",
            dest="force_omp_schedule",
            help="Force the OpenMP schedule to be used for the benchmark. "
            "This will override the OMP_SCHEDULE environment variable. ",
        )

        parser.add_argument(
            "--timeout",
            default=0,
            type=int,
            metavar="SECONDS",
            dest="timeout",
            help="Timeout in seconds for each timed run (sweep and re-measurement). "
            "0 means no timeout. ",
        )
        parser.add_argument(
            "--dump-timeout",
            default=0,
            type=int,
            metavar="SECONDS",
            dest="dump_timeout",
            help="Timeout in seconds for the output dump runs (baseline and candidates) "
            "of the correctness check. 0 means no timeout (default). ",
        )
        parser.add_argument(
            "--sweep-timeout-ratio",
            default=0.0,
            type=float,
            metavar="K",
            dest="sweep_timeout_ratio",
            help="Once the sweep has --top-n results, kill a sweep run after K times "
            "the wall time of the --top-n-th best one and log it as 'Pruned': it "
            "could not have been kept. --timeout stays an upper bound. "
            "0 means off (default); otherwise K must be at least 1.",
        )
        parser.add_argument(
            "--sweep-timeout-min",
            default=1.0,
            type=float,
            metavar="SECONDS",
            dest="sweep_timeout_min",
            help="--sweep-timeout-ratio never kills a run before this wall time: a "
            "ratio is not meaningful for quick runs. Default: 1; 0 means no minimum.",
        )
        parser.add_argument(
            "--sweep-order",
            default="product",
            choices=["product", "shuffle"],
            dest="sweep_order",
            help="Order of the sweep. product (default): Cartesian product order. "
            "shuffle: the middle configuration first, then the others in a fixed "
            "random order; with --sweep-timeout-ratio, good runs are found sooner.",
        )
        parser.add_argument(
            "--top-n",
            default=20,
            type=int,
            metavar="N",
            dest="top_n_runs",
            help="Number of best configurations of the sweep that are re-measured "
            "(default: 20). ",
        )
        parser.add_argument(
            "--perf-nrun",
            default=5,
            type=int,
            metavar="N",
            dest="perf_nrun",
            help="Number of runs for performance measurement. ",
        )
        parser.add_argument(
            "--perf-nmedianrun",
            default=3,
            type=int,
            metavar="N",
            dest="perf_nmedianrun",
            help="Number of median runs for performance measurement. ",
        )

        parser.add_argument(
            "--insert-include",
            action="extend",
            nargs="+",
            default=[],
            type=str,
            metavar="INCLUDE_FILE",
            dest="insert_include",
            help="Name of header files that will be inserted into the source code before compilation. "
            "Can be specified multiple times.",
        )

        parser.add_argument(
            "--gen-maxcut",
            nargs=1,
            type=Path,
            metavar="SCRIPT",
            dest="gen_maxcut",
            help="Path to Pesto's gen_maxcut.py: generate maxcut.h for each "
            "configuration with the command written in the Pesto-generated source.",
        )

        parser.add_argument(
            "--maxcut-instantiate",
            action="store_true",
            dest="maxcut_instantiate",
            help="Instantiate the parametric isl domain of the gen_maxcut command "
            "with the problem size. Parameters not given with --maxcut-param are "
            "read from the benchmark macros (_PB_X -> macro X, P -> macro P).",
        )

        parser.add_argument(
            "--maxcut-param",
            action="append",
            default=[],
            metavar="NAME=VALUE",
            dest="maxcut_params",
            help="Value of a parameter of the gen_maxcut domain (repeatable). "
            "Implies --maxcut-instantiate. Example: --maxcut-param n=2000.",
        )

        return parser

    def parse(self, argv: Optional[list[str]] = None) -> None:
        """Parse the command line arguments (default: sys.argv) and initialize the options."""

        ns = self.parser.parse_args(argv)

        self.sources = ns.sources
        self.log_output = ns.log_output
        self.outputs = ns.outputs
        for path in self.outputs:
            if path.suffix not in (".json", ".csv"):
                logger.error(
                    "Output '%s': unknown format, use a .json or .csv extension.", path
                )
                sys.exit(1)

        if not ns.sources or len(self.sources) == 0:
            logger.error(
                "No source files specified. Please provide at least one source."
            )
            sys.exit(1)

        for param in ns.experiment_params:
            name, expr = param

            if any(p.name == name for p in self.parameters):
                logger.error("Parameter '%s' is already defined.", name)
                sys.exit(1)

            parsed_param = parse_param_expr(name, expr)
            if not parsed_param:
                logger.error(
                    "Invalid parameter expression for parameter %s: '%s'", name, expr
                )
                sys.exit(1)

            self.parameters.append(parsed_param)

        # sanity check over paramters
        # check there is at most one dynamic parameter
        if len([p for p in self.parameters if p.dynamic]) > 1:
            logger.error("Only one dynamic parameter is supported.")
            sys.exit(1)

        # if there is one parameter set, all parameters must be parameter sets
        # and they must have the same number of values
        param_sets = [p for p in self.parameters if isinstance(p, FTParameterSet)]
        if len(param_sets) > 0 and len(param_sets) != len(self.parameters):
            logger.error(
                "If one parameter is a parameter set, all parameters must be parameter sets."
            )
            sys.exit(1)
        if len(param_sets) > 0:
            num_values = len(param_sets[0].values)
            for p in param_sets:
                if len(p.values) != num_values:
                    logger.error(
                        "All parameter sets must have the same number of values."
                    )
                    sys.exit(1)

        if ns.include_dirs:
            for include_dir in ns.include_dirs:
                if not include_dir.exists():
                    logger.error("Include directory '%s' does not exist.", include_dir)
                    sys.exit(1)
                self.compiler_extra_flags.extend(["-I", f"{include_dir.absolute()}"])

        if ns.compiler_cflags:
            self.compiler_cflags = []
            for flag in ns.compiler_cflags:
                self.compiler_cflags.extend(flag.split())

        if ns.compiler_extra_flags:
            for flag in ns.compiler_extra_flags:
                self.compiler_extra_flags.extend(flag.split())

        self.output_dump_baseline_sources.extend(ns.output_dump_baseline)
        # check all output dump baseline sources exist
        for src in self.output_dump_baseline_sources:
            if not src.exists():
                logger.error(
                    "Output dump baseline '%s' does not exist.",
                    src,
                )
                sys.exit(1)

        for flag in ns.output_dump_flags:
            self.output_dump_extra_flags.extend(flag.split())

        if ns.output_compare_rtol < 0 or ns.output_compare_atol < 0:
            logger.error("Output comparison tolerances must be non-negative.")
            sys.exit(1)
        self.output_compare_rtol = ns.output_compare_rtol
        self.output_compare_atol = ns.output_compare_atol

        if ns.compiler_binary:
            compiler_path = shutil.which(str(ns.compiler_binary))
            if not compiler_path:
                logger.error(
                    "Compiler binary '%s' not found. Please specify a valid compiler binary.",
                    ns.compiler_binary,
                )
                sys.exit(1)
            self.compiler_binary = Path(compiler_path)

        # check if the given option is a valid bash command
        try:
            result = subprocess.run(
                [self.compiler_binary, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            logger.info(
                "Using compiler '%s': %s", self.compiler_binary, result.stdout.strip()
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error(
                "Compiler '%s' is not valid or not found: %s", self.compiler_binary, e
            )
            sys.exit(1)

        # pluto stuff
        self.pluto_enabled = ns.pluto is not None
        if ns.pluto:
            pluto_path = (
                shutil.which("polycc")
                if ns.pluto is True
                else shutil.which(str(ns.pluto))
            )
            if not pluto_path:
                logger.error(
                    "Pluto binary '%s' not found. Please install Pluto or specify a valid path.",
                    ns.pluto,
                )
                sys.exit(1)
            self.pluto_bin = Path(pluto_path)

        if ns.pluto_flags:
            self.pluto_flags = []
            for flag in ns.pluto_flags:
                self.pluto_flags.extend(flag.split())

        if ns.pluto_custom_vec_pragma:
            self.pluto_custom_vec_pragma = ns.pluto_custom_vec_pragma

        if self.pluto_enabled:
            # check if pluto is available
            try:
                result = subprocess.run(
                    [str(self.pluto_bin), "--version"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                # result code of polycc --version is 1 so no check for it
                # we could check the output but for now we just check that it runs
            except FileNotFoundError:
                logger.error(
                    "Pluto binary '%s' is not valid. "
                    "Please provide a valid path to the Pluto compiler.",
                    self.pluto_bin,
                )
                sys.exit(1)
            logger.info(
                "Using Pluto binary '%s': %s", self.pluto_bin, result.stdout.strip()
            )

        if ns.env:
            if not ns.env.exists():
                logger.error("Environment file '%s' does not exist.", ns.env)
                sys.exit(1)
            with open(ns.env, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    key, _, value = line.partition("=")
                    if not key or not value:
                        logger.error("Invalid environment variable line: '%s'", line)
                        continue
                    self.env[key] = value.strip('"').strip("'")

        if ns.save_incorrect:
            if ns.save_incorrect is True:
                self.save_incorrect = Path("incorrect")
            else:
                self.save_incorrect = Path(ns.save_incorrect)
            self.save_incorrect = self.save_incorrect.absolute()

            if not self.save_incorrect.exists():
                try:
                    self.save_incorrect.mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    logger.error(
                        "Failed to create directory '%s' for saving incorrect sources: %s",
                        self.save_incorrect,
                        e,
                    )
                    sys.exit(1)

        if ns.force_omp_schedule:
            self.force_omp_schedule = ns.force_omp_schedule
            # set the OMP_SCHEDULE environment variable to the given value
            self.env["OMP_SCHEDULE"] = str(self.force_omp_schedule)

        self.timeout = ns.timeout
        self.dump_timeout = ns.dump_timeout
        if self.timeout < 0 or self.dump_timeout < 0:
            logger.error("Timeouts must be non-negative.")
            sys.exit(1)
        self.top_n_runs = ns.top_n_runs
        if self.top_n_runs < 1:
            logger.error("--top-n must be at least 1.")
            sys.exit(1)
        self.sweep_timeout_ratio = ns.sweep_timeout_ratio
        if self.sweep_timeout_ratio != 0 and not self.sweep_timeout_ratio >= 1:
            logger.error("--sweep-timeout-ratio must be 0 (off) or at least 1.")
            sys.exit(1)
        self.sweep_timeout_min = ns.sweep_timeout_min
        if not (self.sweep_timeout_min >= 0 and math.isfinite(self.sweep_timeout_min)):
            logger.error("--sweep-timeout-min must be a non-negative number.")
            sys.exit(1)
        self.sweep_order = ns.sweep_order

        self.save_best = ns.save_best
        if ns.load_best is not None:
            self._load_best(ns.load_best)
        if ns.work_dir is not None:
            if not ns.work_dir.is_dir():
                logger.error("Work directory '%s' does not exist.", ns.work_dir)
                sys.exit(1)
            self.work_dir = ns.work_dir.absolute()
        self.perf_nrun = ns.perf_nrun
        self.perf_nmedianrun = ns.perf_nmedianrun
        if not 1 <= self.perf_nmedianrun <= self.perf_nrun:
            logger.error(
                "--perf-nmedianrun must be between 1 and --perf-nrun (%d). Got %d.",
                self.perf_nrun,
                self.perf_nmedianrun,
            )
            sys.exit(1)

        # include directives
        if ns.insert_include:
            self.additional_includes = [str(p) for p in ns.insert_include]

        # gen maxcut script
        if ns.gen_maxcut:
            gen_maxcut_script = ns.gen_maxcut[0]
            if not gen_maxcut_script.exists():
                logger.error(
                    "gen_maxcut script '%s' does not exist.", gen_maxcut_script
                )
                sys.exit(1)
            self.gen_maxcut_script = gen_maxcut_script

        for item in ns.maxcut_params:
            name, sep, value = item.partition("=")
            name = name.strip()
            try:
                if not sep or not name:
                    raise ValueError
                parsed = int(value.strip())
            except ValueError:
                logger.error(
                    "Invalid --maxcut-param '%s': expected NAME=VALUE with an "
                    "integer value.",
                    item,
                )
                sys.exit(1)
            if name in self.maxcut_params:
                logger.error("--maxcut-param '%s' is given twice.", name)
                sys.exit(1)
            self.maxcut_params[name] = parsed
        self.maxcut_instantiate = ns.maxcut_instantiate or bool(self.maxcut_params)
        if self.maxcut_instantiate and not self.gen_maxcut_script:
            logger.error("--maxcut-instantiate and --maxcut-param need --gen-maxcut.")
            sys.exit(1)

    def _load_best(self, path: Path) -> None:
        """Read --load-best and reconcile it with --param and --top-n."""
        # imported here: bestruns imports results, which imports this module
        from .bestruns import read_best_runs  # pylint: disable=import-outside-toplevel

        try:
            names, runs, complete = read_best_runs(path)
        except (OSError, ValueError) as e:
            logger.error("Cannot load best runs from '%s': %s", path, e)
            sys.exit(1)
        self.load_best = path

        if not self.parameters:
            # parameter declarations rebuilt from the file (headers, CSV columns)
            values: dict[str, set[int]] = {name: set() for name in names}
            for _, params in runs:
                for p in params:
                    values[p.name].add(p.value)
            self.parameters = [
                FTParameterList(name, sorted(values[name])) for name in names
            ]
        elif {p.name for p in self.parameters} != set(names):
            logger.error(
                "--param names (%s) do not match the parameters of '%s' (%s).",
                ", ".join(p.name for p in self.parameters),
                path,
                ", ".join(names),
            )
            sys.exit(1)

        if not complete:
            logger.warning(
                "'%s' was written by an interrupted sweep: its best runs may not "
                "be the best of the whole parameter space.",
                path,
            )
        if not runs:
            logger.error("'%s' contains no run.", path)
            sys.exit(1)
        if len(runs) > self.top_n_runs:
            logger.info(
                "'%s' has %d runs, keeping the %d best (--top-n).",
                path,
                len(runs),
                self.top_n_runs,
            )
            runs = runs[: self.top_n_runs]
        elif len(runs) < self.top_n_runs:
            logger.warning(
                "'%s' has only %d runs (--top-n is %d).",
                path,
                len(runs),
                self.top_n_runs,
            )
        self.loaded_best_runs = runs
        self.loaded_best_complete = complete

    def dump(self, level: int = logging.INFO) -> None:
        """Dump the parsed options to the logger."""
        logger.log(level, "Parsed options:")
        logger.log(level, "\tSources: %s", self.sources)
        logger.log(level, "\tOutputs: %s", self.outputs)
        logger.log(level, "\tLog output: %s", self.log_output)
        logger.log(level, "\tSave incorrect: %s", self.save_incorrect)
        logger.log(level, "\tForce OpenMP schedule: %s", self.force_omp_schedule)

        logger.log(level, "\tCompiler binary: %s", self.compiler_binary)
        logger.log(level, "\tCompiler version:")
        try:
            result = subprocess.run(
                [str(self.compiler_binary.absolute()), "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    logger.log(level, "\t\t%s", line.strip())
            else:
                for line in result.stderr.splitlines():
                    logger.error("\t\t%s", line.strip())
        except FileNotFoundError:
            logger.error("Compiler binary '%s' not found.", self.compiler_binary)
        logger.log(level, "\tCompiler cflags: %s", self.compiler_cflags)
        logger.log(level, "\tCompiler extra flags: %s", self.compiler_extra_flags)
        logger.log(level, "\tParameters:")
        for param in self.parameters:
            logger.log(level, "\t\t%s", param)

        logger.log(level, "\tPluto: %s", self.pluto_enabled)
        logger.log(level, "\tPluto binary: %s", self.pluto_bin)
        if self.pluto_enabled:
            assert self.pluto_bin is not None
            logger.log(level, "\tPluto version:")
            try:
                result = subprocess.run(
                    [str(self.pluto_bin.absolute()), "--version"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )

                for line in result.stdout.splitlines():
                    logger.log(level, "\t\t%s", line.strip())

            except FileNotFoundError:
                logger.error("Pluto binary '%s' not found.", self.pluto_bin)

        logger.log(level, "\tPluto flags: %s", self.pluto_flags)
        logger.log(
            level,
            "\tPluto custom vectorization pragma: %s",
            self.pluto_custom_vec_pragma,
        )
        logger.log(level, "\tTop N runs: %d", self.top_n_runs)
        logger.log(level, "\tSave best: %s", self.save_best)
        logger.log(level, "\tLoad best: %s", self.load_best)
        logger.log(level, "\tTimeout: %d", self.timeout)
        logger.log(level, "\tDump timeout: %d", self.dump_timeout)
        logger.log(level, "\tSweep timeout ratio: %g", self.sweep_timeout_ratio)
        logger.log(level, "\tSweep timeout min: %g", self.sweep_timeout_min)
        logger.log(level, "\tSweep order: %s", self.sweep_order)
        logger.log(level, "\tWork dir: %s", self.work_dir)
        logger.log(
            level,
            "\tOutput dump baseline sources: %s",
            self.output_dump_baseline_sources,
        )
        logger.log(
            level,
            "\tOutput compare tolerance: rtol=%g atol=%g",
            self.output_compare_rtol,
            self.output_compare_atol,
        )
        logger.log(level, "\tGen maxcut script: %s", self.gen_maxcut_script)
        logger.log(
            level,
            "\tMaxcut domain instantiation: %s %s",
            self.maxcut_instantiate,
            " ".join(f"{k}={v}" for k, v in self.maxcut_params.items()),
        )
        logger.log(level, "\tenv:")
        for key, value in self.env.items():
            logger.log(level, "\t\t%s=%s", key, value)
