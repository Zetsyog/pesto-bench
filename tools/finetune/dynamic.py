"""Search strategies for dynamic parameters (`dyn[min,...]`, `dyn[tpz_vol,...]`).

These are no longer used by the benchmark scripts. The code was moved here from
the former single-file finetune.py without behavior changes.
"""

import logging
import math

from .options import FTOptions
from .params import FTParameterDynVol, FTParameterMinimize, FTParamInstance

logger = logging.getLogger("finetune")


class DynamicSearchMixin:
    """Dynamic parameter searches. Mixed into FTExperiment, which provides
    `best_runs` and `_ftrun_from_options`."""

    # pylint: disable=no-member

    def _finetune_minimize(
        self, options: FTOptions, init_param_instance: tuple[FTParamInstance, ...]
    ) -> None:
        param = next(
            p for p in options.parameters if p.name == init_param_instance[-1].name
        )
        if not isinstance(param, FTParameterMinimize):
            logger.error(
                "Minimize parameter must be the last parameter in the list. Got %s",
                init_param_instance[-1],
            )
            return

        init_value = param.init_value

        if init_value == 1:
            nworking_runs = 0
            while True:
                param_instance = init_param_instance[:-1] + (
                    FTParamInstance(options.parameters[-1].name, init_value),
                )

                ftrun = self._ftrun_from_options(options, param_instance)
                ftrun.exec(
                    env=options.env,
                    timeout=options.timeout if options.timeout > 0 else None,
                )
                ftrun.cleanup()

                # keep track of the best runs
                if not ftrun.has_error() and ftrun.kernel_execution_time is not None:
                    self.best_runs.insert((ftrun.kernel_execution_time, ftrun.params))

                if ftrun.kernel_execution_time is not None:
                    nworking_runs += 1

                # Log the result
                ftrun.log_result(logger)

                if nworking_runs >= 2:
                    break

                init_value *= 10

        value = init_value
        step = value // 2

        while step > options.minimize_min_step:
            param_instance = init_param_instance[:-1] + (
                FTParamInstance(options.parameters[-1].name, value),
            )

            ftrun = self._ftrun_from_options(options, param_instance)
            ftrun.exec(
                env=options.env,
                timeout=options.timeout if options.timeout > 0 else None,
            )
            ftrun.cleanup()

            # keep track of the best runs
            if not ftrun.has_error() and ftrun.kernel_execution_time is not None:
                self.best_runs.insert((ftrun.kernel_execution_time, ftrun.params))

            if ftrun.kernel_execution_time is None:
                value = value + step
            else:
                value = value - step
                step = step // 2

            # round value to the nearest hundred
            if value >= 100:
                value = (value + 50) // 100 * 100
            # round step to the nearest hundred
            if step >= 100:
                step = (step + 50) // 100 * 100

            # Log the result
            ftrun.log_result(logger)

    def _finetune_dyntpz_vol(
        self, options: FTOptions, init_param_instance: tuple[FTParamInstance, ...]
    ) -> None:
        param = next(
            p for p in options.parameters if p.name == init_param_instance[-1].name
        )
        if not isinstance(param, FTParameterDynVol):
            logger.error(
                "Could not find tpz dyn param. Got %s",
                init_param_instance[-1],
            )
            return

        value = param.init_value
        max_run_nb = 20

        run_history: list[tuple[int, float]] = []
        valid_runs = 0

        # first we want to find an volume where the program terminates correctly
        while valid_runs < 4:
            param_instance = init_param_instance[:-1] + (
                FTParamInstance(options.parameters[-1].name, value),
            )

            ftrun = self._ftrun_from_options(options, param_instance)
            ftrun.exec(
                env=options.env,
                timeout=options.timeout if options.timeout > 0 else None,
            )
            ftrun.cleanup()

            # keep track of the best runs
            if not ftrun.has_error() and ftrun.kernel_execution_time is not None:
                self.best_runs.insert((ftrun.kernel_execution_time, ftrun.params))

            if ftrun.kernel_execution_time is not None:
                run_history.append((value, ftrun.kernel_execution_time))
                valid_runs += 1
            else:
                run_history.append((value, float("inf")))

            value *= 10

            # Log the result
            ftrun.log_result(logger)

        assert len(run_history) > 2

        # sort the runs by the parameter value
        run_history.sort(key=lambda x: x[0])

        # find the value with min execution time
        min_idx = min(range(len(run_history)), key=lambda i: run_history[i][1])

        # we want to have a left and right value around the minimum
        if len(run_history) < 2:
            logger.error(
                "Could not find two values for parameter '%s' that run without error. "
                "Got %d.",
                options.parameters[-1].name,
                len(run_history),
            )
            return

        left = run_history[min_idx - 1] if min_idx > 0 else None
        right = run_history[min_idx + 1] if min_idx < len(run_history) - 1 else None
        middle = run_history[min_idx]

        if left is None:
            left = run_history[min_idx]
        if right is None:
            right = run_history[min_idx]

        assert left is not None
        assert right is not None

        step = (right[0] - left[0]) // 2

        phi = (math.sqrt(5) - 1) / 2  # Golden ratio conjugate

        run_nb = 0
        while step > options.minimize_min_step:
            l_val = math.log(left[0]) + phi * (math.log(right[0]) - math.log(left[0]))
            l_val = int(math.exp(l_val))
            r_val = math.log(right[0]) - phi * (math.log(right[0]) - math.log(left[0]))
            r_val = int(math.exp(r_val))

            if l_val > r_val:
                l_val, r_val = r_val, l_val

            # round to the nearest 10
            if l_val >= 10:
                l_val = (l_val + 5) // 10 * 10
            if r_val >= 10:
                r_val = (r_val + 5) // 10 * 10

            l_instance = init_param_instance[:-1] + (
                FTParamInstance(options.parameters[-1].name, l_val),
            )

            r_instance = init_param_instance[:-1] + (
                FTParamInstance(options.parameters[-1].name, r_val),
            )

            l_ftrun = self._ftrun_from_options(options, l_instance)
            l_ftrun.exec(env=options.env, timeout=options.timeout)
            l_ftrun.cleanup()

            r_ftrun = self._ftrun_from_options(options, r_instance)
            r_ftrun.exec(env=options.env, timeout=options.timeout)
            r_ftrun.cleanup()

            if l_ftrun.kernel_execution_time is not None:
                if not l_ftrun.has_error():
                    self.best_runs.insert(
                        (l_ftrun.kernel_execution_time, l_ftrun.params)
                    )
                run_history.append((l_val, l_ftrun.kernel_execution_time))

            if r_ftrun.kernel_execution_time is not None:
                if not r_ftrun.has_error():
                    self.best_runs.insert(
                        (r_ftrun.kernel_execution_time, r_ftrun.params)
                    )
                run_history.append((r_val, r_ftrun.kernel_execution_time))

            if l_ftrun.has_error():
                left = (l_val, float("inf"))

            # update middle
            if l_ftrun.kernel_execution_time is not None:
                if l_ftrun.kernel_execution_time < middle[1]:
                    middle = (l_val, l_ftrun.kernel_execution_time)
            if r_ftrun.kernel_execution_time is not None:
                if r_ftrun.kernel_execution_time < middle[1]:
                    middle = (r_val, r_ftrun.kernel_execution_time)

            if l_ftrun.kernel_execution_time is not None:
                if l_ftrun.kernel_execution_time > middle[1]:
                    left = (l_val, l_ftrun.kernel_execution_time)
                if l_ftrun.kernel_execution_time >= left[1]:
                    left = (l_val, l_ftrun.kernel_execution_time)

            if r_ftrun.kernel_execution_time is not None:
                if r_ftrun.kernel_execution_time > middle[1]:
                    right = (r_val, r_ftrun.kernel_execution_time)
                if r_ftrun.kernel_execution_time >= right[1]:
                    right = (r_val, r_ftrun.kernel_execution_time)

            step = r_val - l_val
            # Log the result
            l_ftrun.log_result(logger)
            r_ftrun.log_result(logger)

            # prevent infinite loop
            run_nb += 1
            if run_nb >= max_run_nb:
                break

    def _finetune_dynamic_param(
        self, options: FTOptions, init_param_instance: tuple[FTParamInstance, ...]
    ) -> None:
        dynamic_params = [p for p in options.parameters if p.dynamic]
        if len(dynamic_params) != 1:
            logger.error(
                "Only one dynamic parameter is supported for dynamic finetuning. Got %d",
                len(dynamic_params),
            )
            return

        if isinstance(dynamic_params[0], FTParameterMinimize):
            self._finetune_minimize(options, init_param_instance)
        elif isinstance(dynamic_params[0], FTParameterDynVol):
            self._finetune_dyntpz_vol(options, init_param_instance)
        else:
            logger.error(
                "Dynamic parameter type '%s' is not supported yet.",
                type(dynamic_params[0]),
            )
