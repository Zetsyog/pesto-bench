"""The finetuning experiment: parameter sweep, re-measurement of the best runs
and output comparison with a baseline."""

import itertools
import logging
import random
import statistics
import sys

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Optional

from .bestruns import write_best_runs
from .builder import FTRunBuilder
from .compare import compare_dumps, file_sha256
from .dynamic import DynamicSearchMixin
from .options import FTOptions
from .results import (
    CompareRecord,
    ExperimentResults,
    PerfRecord,
    SweepRecord,
    params_dict,
)
from .params import (
    FixedSizeSortedList,
    FTParameter,
    FTParameterList,
    FTParameterRange,
    FTParameterSet,
    FTParamInstance,
)
from .run import PRUNED_ERROR, TIMEOUT_ERROR, FTRun
from .save import BASELINE_DUMP, OUTPUT_DUMP, IncorrectRunSaver
from .transforms import (
    FTRunBuilderInsertIncludes,
    FTRunBuilderStepGenMaxcut,
    FTRunBuilderStepOmpSchedule,
    FTRunBuilderTransform,
)

logger = logging.getLogger("finetune")


def build_ftrun(
    options: FTOptions,
    params: tuple[FTParamInstance, ...],
    extra_flags: Optional[list[str]] = None,
    pre_compile: Sequence[FTRunBuilderTransform] = (),
) -> FTRun:
    """Build the run of one configuration from the given options.

    Every run (sweep, performance measurement and output comparison) is
    built here so they all go through the same transformations.
    `extra_flags` are added to the compiler extra flags (e.g. dump flags).
    `pre_compile` transforms are applied last, just before compilation
    (e.g. instrumentation, scripts/article/loadbalance.py).
    """
    builder = (
        FTRunBuilder(options.work_dir)
        .from_sources(options.sources)
        .with_params(params)
    )

    if options.pluto_enabled:
        assert options.pluto_bin is not None
        builder.pluto(
            pluto_bin=options.pluto_bin,
            pluto_flags=options.pluto_flags,
            custom_vec_pragma=options.pluto_custom_vec_pragma,
        )
    if options.force_omp_schedule:
        builder.add_transform(FTRunBuilderStepOmpSchedule(options.force_omp_schedule))

    if len(options.additional_includes) > 0:
        builder.add_transform(FTRunBuilderInsertIncludes(options.additional_includes))

    if options.gen_maxcut_script:
        builder.add_transform(
            FTRunBuilderStepGenMaxcut(
                options.gen_maxcut_script,
                instantiate=options.maxcut_instantiate,
                explicit_values=options.maxcut_params,
                probe_compile=(
                    options.compiler_binary,
                    options.compiler_cflags,
                    options.compiler_extra_flags,
                ),
            )
        )

    for transform in pre_compile:
        builder.add_transform(transform)

    builder.compile(
        compiler_bin=options.compiler_binary,
        cflags=options.compiler_cflags,
        extra_flags=options.compiler_extra_flags + (extra_flags or []),
        set_parameters_macro=True,
    )
    return builder.build()


def _params_str(params: tuple[FTParamInstance, ...]) -> str:
    return ", ".join(f"{p.name}={p.value}" for p in params)


def trimmed_mean(scores: list[float], k: int) -> float:
    """Mean of the k values around the median of scores (1 <= k <= len(scores))."""
    if not 1 <= k <= len(scores):
        raise ValueError(f"k must be in [1, {len(scores)}], got {k}")
    ordered = sorted(scores)
    start = (len(ordered) - k) // 2
    window = ordered[start : start + k]
    return sum(window) / len(window)


def sweep_timeout(
    timeout: int,
    ratio: float,
    reference_wall: Optional[float],
    min_timeout: float = 0.0,
) -> tuple[Optional[float], bool]:
    """Timeout of the next sweep run, and whether hitting it means pruned.

    `timeout` is --timeout (0: none), `ratio` --sweep-timeout-ratio (0: off) and
    `reference_wall` the wall time of the --top-n-th best sweep run so far (None
    until --top-n runs have succeeded). A run slower than that one cannot enter
    the --top-n, so it is killed after `ratio` times its wall time, with ratio
    >= 1 as a margin for the noise of a single run. The noise of quick runs is not
    proportional to their time, so no run is pruned before `min_timeout` seconds
    (--sweep-timeout-min). --timeout stays a bound.
    """
    static = float(timeout) if timeout > 0 else None
    if ratio <= 0 or reference_wall is None:
        return static, False
    dynamic = max(ratio * reference_wall, min_timeout)
    if static is not None and static <= dynamic:
        return static, False
    return dynamic, True


def middle_first_shuffle(
    instances: list[tuple[FTParamInstance, ...]], seed: int = 0
) -> list[tuple[FTParamInstance, ...]]:
    """The sweep configurations in --sweep-order shuffle order.

    First the middle configuration (the median value of each parameter, a
    reasonable guess), then the others in a random order fixed by `seed`. Good
    runs are then found early, which tightens --sweep-timeout-ratio sooner than
    the Cartesian product order (all the smallest values first).
    """
    if not instances:
        return []
    n = len(instances[0])
    columns = [sorted({inst[i].value for inst in instances}) for i in range(n)]
    middle = tuple(col[len(col) // 2] for col in columns)
    first = [inst for inst in instances if tuple(p.value for p in inst) == middle][:1]
    rest = [inst for inst in instances if not first or inst is not first[0]]
    random.Random(seed).shuffle(rest)
    return first + rest


class FTExperiment(DynamicSearchMixin):
    """FTExperiment represents a single experiment that will finetune the benchmark parameters
    and run the benchmark with the given parameters.
    It will also perform output comparison with the baseline to ensure correctness of results.
    """

    def __init__(self, top_n: int = 20):
        self.best_runs: FixedSizeSortedList[
            tuple[float, tuple[FTParamInstance, ...]]
        ] = FixedSizeSortedList(max_size=top_n)

        self.trimmed_mean_results: list[tuple[float, tuple[FTParamInstance, ...]]] = []

        # machine-readable results, written by the -o outputs
        self.results = ExperimentResults()

        # set while sweeping: every run built then records its result
        self._recording_sweep = False

        # (kernel time, wall time) of the --top-n best sweep runs, for
        # --sweep-timeout-ratio
        self._sweep_walls: FixedSizeSortedList[tuple[float, float]] = (
            FixedSizeSortedList(max_size=top_n)
        )
        self.n_pruned = 0

    def _record_sweep(self, ftrun: FTRun) -> None:
        self.results.sweep.append(
            SweepRecord(
                params=params_dict(ftrun.params),
                time=None if ftrun.has_error() else ftrun.kernel_execution_time,
                error=ftrun.error_str(),
            )
        )

    def _gen_param_instances(
        self, param_list: list[FTParameter]
    ) -> Iterator[tuple[FTParamInstance, ...]]:
        """
        Generate all possible parameter instances for the given parameters.
        This will generate a Cartesian product of the parameters.
        """

        # Generate instances for range parameters
        def powers_of_two_in_range(min_value: int, max_value: int):
            """Yield all powers of two in [min_value, max_value] (inclusive)."""
            v = 1
            while v <= max_value:
                if v >= min_value:
                    yield v
                v <<= 1

        param_product_list: list[list[FTParamInstance]] = []

        nondyn_parameters = [p for p in param_list if not p.dynamic]

        set_parameters = [p for p in param_list if isinstance(p, FTParameterSet)]
        if len(set_parameters) > 0 and len(set_parameters) == len(nondyn_parameters):
            set_param_len = len(set_parameters[0].values)
            return iter(
                tuple(FTParamInstance(p.name, p.values[i]) for p in set_parameters)
                for i in range(set_param_len)
            )

        for param in nondyn_parameters:
            if isinstance(param, FTParameterRange):
                if param.pow2:
                    values = powers_of_two_in_range(param.min_value, param.max_value)
                else:
                    values = range(param.min_value, param.max_value + 1, param.step)
                param_product_list.append(
                    [FTParamInstance(param.name, v) for v in values]
                )
            if isinstance(param, FTParameterList):
                param_product_list.append(
                    [FTParamInstance(param.name, v) for v in param.values]
                )

        dyn_params = [p for p in param_list if p.dynamic]
        if len(dyn_params) > 1:
            logger.error(
                "Only one dynamic parameter is allowed. "
                "Multiple dynamic parameters are not supported yet."
            )
            sys.exit(1)
        if len(dyn_params) == 1:
            # value for dynamic parameter will be set later
            # just add a placeholder
            # this is why they are called dynamic
            param_product_list.append([FTParamInstance(dyn_params[0].name, -1)])

        return itertools.product(*param_product_list)

    def _ftrun_from_options(
        self,
        options: FTOptions,
        params: tuple[FTParamInstance, ...],
        extra_flags: Optional[list[str]] = None,
    ) -> FTRun:
        """Create an FTRun instance from the given options (see build_ftrun)."""
        ftrun = build_ftrun(options, params, extra_flags)
        if self._recording_sweep:
            ftrun.on_result = self._record_sweep
        return ftrun

    def _finetune(self, options: FTOptions) -> None:
        """
        Finetune the benchmark with the given options.
        Perform an exhaustive search over the given parameters (essentially tiles sizes)
        """

        param_instance_tuple_list = self._gen_param_instances(options.parameters)

        has_dyn_param = any(param.dynamic for param in options.parameters)
        if has_dyn_param and (
            options.sweep_timeout_ratio > 0 or options.sweep_order != "product"
        ):
            logger.warning(
                "--sweep-timeout-ratio and --sweep-order are ignored with a "
                "dynamic parameter."
            )
        elif options.sweep_order == "shuffle":
            param_instance_tuple_list = iter(
                middle_first_shuffle(list(param_instance_tuple_list))
            )

        param_name_list = [p for p in options.parameters if not p.dynamic]
        param_name_list.extend([p for p in options.parameters if p.dynamic])

        logger.info(
            "\t%s%s",
            " ".join(f"{param.name[:15]:<15}" for param in param_name_list),
            "score",
        )
        self._recording_sweep = True
        complete = False
        try:
            self._sweep(options, param_instance_tuple_list, has_dyn_param)
            complete = True
            if options.sweep_timeout_ratio > 0:
                logger.info(
                    "%d sweep runs pruned (--sweep-timeout-ratio %g, --sweep-timeout-min %g).",
                    self.n_pruned,
                    options.sweep_timeout_ratio,
                    options.sweep_timeout_min,
                )
        finally:
            self._recording_sweep = False
            # also on Ctrl-C: the best runs so far are kept
            if options.save_best:
                write_best_runs(
                    options.save_best, self.best_runs.data, options, complete
                )

    def _sweep(
        self,
        options: FTOptions,
        param_instance_tuple_list: Iterator[tuple[FTParamInstance, ...]],
        has_dyn_param: bool,
    ) -> None:
        for param_instance_tuple in param_instance_tuple_list:
            if has_dyn_param:
                self._finetune_dynamic_param(options, param_instance_tuple)
                continue

            walls = self._sweep_walls.data
            timeout, pruning = sweep_timeout(
                options.timeout,
                options.sweep_timeout_ratio,
                walls[-1][1] if len(walls) == self.best_runs.max_size else None,
                options.sweep_timeout_min,
            )

            ftrun = self._ftrun_from_options(options, param_instance_tuple)
            ftrun.exec(env=options.env, timeout=timeout)
            ftrun.cleanup()

            if pruning and ftrun.error_message == TIMEOUT_ERROR:
                ftrun.error_message = PRUNED_ERROR
                self.n_pruned += 1

            # keep track of the best runs
            if not ftrun.has_error() and ftrun.kernel_execution_time is not None:
                self.best_runs.insert((ftrun.kernel_execution_time, ftrun.params))
                if ftrun.wall_time is not None:
                    self._sweep_walls.insert(
                        (ftrun.kernel_execution_time, ftrun.wall_time)
                    )

            # Log the result
            ftrun.log_result(logger)

    def _measure_perf(self, options: FTOptions) -> None:
        """Re-run the best runs multiple times to get a better average performance."""
        logger.info(
            "\t%s%s%s%s%s",
            " ".join(f"{p.name[:15]:<15}" for p in options.parameters),
            f"{'score':<15}",
            f"{'Trimmed Mean':<15}",
            f"{'STD Dev':<15}",
            f"{'STD Dev %':<15}",
        )
        self.trimmed_mean_results.clear()

        for score, param_instances in self.best_runs.data:
            record = PerfRecord(
                params=params_dict(param_instances), sweep_time=score, times=[]
            )
            self.results.perf.append(record)

            ftrun = self._ftrun_from_options(options, param_instances)

            # run the best runs multiple times to get a better average
            for _ in range(options.perf_nrun):
                ftrun.exec(env=options.env, timeout=options.timeout)

                if ftrun.exit_code != 0:
                    logger.error(
                        "Run failed with exit code: %s",
                        ftrun.exit_code
                        if ftrun.exit_code is not None
                        else ftrun.error_message,
                    )
                    break

                if ftrun.kernel_execution_time is None:
                    logger.error("No execution time found in output.")
                    break

                record.times.append(ftrun.kernel_execution_time)

            ftrun.cleanup()

            if len(record.times) < options.perf_nrun:
                logger.error(
                    "Not enough runs completed. Expected %d, got %d.",
                    options.perf_nrun,
                    len(record.times),
                )
                logger.error("An error may have occurred during the runs. Skipping.")
                record.error = ftrun.error_str() or "run failed"
                continue

            stddev = statistics.stdev(record.times) if len(record.times) > 1 else 0.0
            mean_score = trimmed_mean(record.times, options.perf_nmedianrun)
            record.trimmed_mean = mean_score
            record.stddev = stddev
            record.stddev_pct = stddev / mean_score * 100 if mean_score else None
            self.trimmed_mean_results.append((mean_score, param_instances))

            logger.info(
                "\t%s%s%s%s%s",
                " ".join(f"{p.value:<15}" for p in param_instances),
                f"{score:<15.6f}",
                f"{mean_score:<15.6f}",
                f"{stddev:<15.6f}",
                f"{(stddev / mean_score * 100) if mean_score else 0.0:<15.2f}",
            )

        # Sort the trimmed mean results by score
        self.trimmed_mean_results.sort(key=lambda x: x[0])

    @staticmethod
    def _run_dump(ftrun: FTRun, options: FTOptions, dump_path: Path) -> bool:
        """Execute a run with stderr redirected to dump_path. True on success."""
        with open(dump_path, "w", encoding="utf-8") as stderr_file:
            ftrun.stderr_fd = stderr_file.fileno()
            ftrun.exec(env=options.env, timeout=options.dump_timeout)
        return ftrun.exit_code == 0

    def _compare_output_with_baseline(self, options: FTOptions) -> None:
        """Compare the output of the best runs with the baseline output.

        Runs are checked in trimmed-mean order and the check stops at the first
        run whose output matches the baseline within the tolerance.
        """
        if not options.output_dump_baseline_sources:
            logger.error("No baseline output specified for comparison.")
            return

        if len(self.trimmed_mean_results) == 0:
            logger.error("No trimmed mean results available for comparison.")
            return

        saver = (
            IncorrectRunSaver(options.save_incorrect, options)
            if options.save_incorrect
            else None
        )
        baseline_run: Optional[FTRun] = None

        try:
            # First, run the baseline to generate the expected output
            self.results.comparison_enabled = True
            baseline_run = (
                FTRunBuilder(options.work_dir)
                .from_sources(options.output_dump_baseline_sources)
                .compile(
                    options.compiler_binary,
                    cflags=options.compiler_cflags,
                    extra_flags=options.compiler_extra_flags
                    + options.output_dump_extra_flags,
                )
                .build()
            )
            assert baseline_run.workdir is not None
            baseline_dump = baseline_run.workdir / BASELINE_DUMP
            if not self._run_dump(baseline_run, options, baseline_dump):
                logger.error(
                    "Baseline run failed with exit code: %s",
                    baseline_run.exit_code
                    if baseline_run.exit_code is not None
                    else baseline_run.error_message,
                )
                self.results.baseline_error = baseline_run.error_str() or "run failed"
                return

            self.results.baseline_hash = file_sha256(baseline_dump)
            logger.info("Baseline output hash: %s", self.results.baseline_hash)
            if saver is not None:
                saver.set_baseline(baseline_run, self.results.baseline_hash)
            logger.info(
                "Output comparison tolerance: rtol=%g atol=%g",
                options.output_compare_rtol,
                options.output_compare_atol,
            )

            correct: Optional[tuple[float, tuple[FTParamInstance, ...]]] = None
            for mean_score, param_instances in self.trimmed_mean_results:
                record = CompareRecord(params=params_dict(param_instances))
                self.results.comparisons.append(record)

                ftrun = self._ftrun_from_options(
                    options, param_instances, options.output_dump_extra_flags
                )
                assert ftrun.workdir is not None
                run_dump = ftrun.workdir / OUTPUT_DUMP
                if not self._run_dump(ftrun, options, run_dump):
                    record.error = ftrun.error_str() or "run failed"
                    logger.error(
                        "Run with parameters {%s} failed with exit code: %s",
                        _params_str(param_instances),
                        ftrun.exit_code
                        if ftrun.exit_code is not None
                        else ftrun.error_message,
                    )
                    ftrun.cleanup()
                    continue

                record.hash = file_sha256(run_dump)
                logger.info(
                    "Run {%s} output hash: %s", _params_str(param_instances), record.hash
                )
                result = compare_dumps(
                    baseline_dump,
                    run_dump,
                    rtol=options.output_compare_rtol,
                    atol=options.output_compare_atol,
                )
                record.equal = result.equal
                record.n_values = result.n_values
                record.n_mismatches = result.n_mismatches
                record.max_abs_err = result.max_abs_err
                record.max_rel_err = result.max_rel_err
                record.first_mismatch = result.first_mismatch
                logger.info(
                    "Run {%s} output comparison: %s",
                    _params_str(param_instances),
                    result.summary(),
                )
                if result.n_values == 0:
                    logger.warning(
                        "No numeric value in the output dump: "
                        "check the output dump flags (%s).",
                        " ".join(options.output_dump_extra_flags),
                    )

                if not result.equal and saver is not None:
                    saved = saver.save(ftrun, param_instances, result, record.hash)
                    record.saved_to = str(saved) if saved else None
                ftrun.cleanup()

                if result.equal:
                    logger.info(
                        "Run with parameters {%s} is correct.",
                        _params_str(param_instances),
                    )
                    correct = (mean_score, param_instances)
                    break
                logger.warning(
                    "Run with parameters {%s} is incorrect.",
                    _params_str(param_instances),
                )

            if correct is None:
                logger.error("No run produced an output matching the baseline.")
            else:
                logger.info(
                    "Best correct run: {%s} trimmed mean %.6f",
                    _params_str(correct[1]),
                    correct[0],
                )
        finally:
            if baseline_run is not None:
                baseline_run.cleanup()

    def start(self, options: FTOptions) -> None:
        """Start the given experiment
        An experiment will first try to finetune the benchmark parameters
        and then run the benchmark with the given parameters.
        Then it will perform output comparison with the baseline to ensure correctness of results.
        This is the main entry point for starting an experiment.
        """

        for source in options.sources:
            logger.info("Input source %s sha256: %s", source, file_sha256(source))

        if options.loaded_best_runs is not None:
            logger.info(
                "Loading best runs from '%s', skipping the sweep...",
                options.load_best,
            )
            for run in options.loaded_best_runs:
                self.best_runs.insert(run)
            if options.save_best:
                write_best_runs(
                    options.save_best,
                    self.best_runs.data,
                    options,
                    complete=options.loaded_best_complete,
                )
        else:
            # do finetuning
            logger.info("Starting finetuning...")
            self._finetune(options)

        # then re-run the best runs but multiple times to get a better average
        # allows to get a better estimate of the performance
        logger.info("Measuring performance of the best runs...")
        self._measure_perf(options)

        if len(self.trimmed_mean_results) > 0:
            best_score, best_params = self.trimmed_mean_results[0]
            logger.info("Best run (trimmed mean):")
            logger.info(
                "\t%s%s",
                " ".join(f"{p.name[:15]:<15}" for p in options.parameters),
                f"{'Trimmed Mean':<15}",
            )
            logger.info(
                "\t%s%s",
                " ".join(f"{str(p.value)[:15]:<15}" for p in best_params),
                f"{best_score:<15.6f}",
            )

        if options.output_dump_baseline_sources:
            logger.info("Comparing output with baseline...")
            self._compare_output_with_baseline(options)
