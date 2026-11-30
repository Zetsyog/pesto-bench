"""Experiment parameters: declarations, concrete instances and expression parsing."""

import bisect
import logging
from typing import Generic, TypeVar

logger = logging.getLogger("finetune")

T = TypeVar("T")


class FixedSizeSortedList(Generic[T]):
    """A fixed-size sorted list that maintains the smallest elements."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.data: list[T] = []

    def insert(self, value: T):
        """Insert a value into the sorted list, maintaining the size limit."""
        # Insert the value in sorted order
        bisect.insort(self.data, value, key=lambda x: x[0])
        # Remove the largest value if the size limit is exceeded
        if len(self.data) > self.max_size:
            self.data.pop()  # Remove the last (largest) element

    def __repr__(self):
        return repr(self.data)


class FTParameter:
    """Base class for a benchmarking parameter."""

    def __init__(self, name: str):
        self.name = name
        self.dynamic: bool = False


class FTParameterRange(FTParameter):
    """Parameter that has a range of values to search for."""

    def __init__(
        self,
        name: str,
        min_value: int,
        max_value: int,
        pow2: bool = True,
        step: int = 10,
    ):
        super().__init__(name)
        self.min_value = min_value
        self.max_value = max_value
        self.pow2 = pow2
        self.step = step

    def __str__(self):
        if self.pow2:
            return f"{self.name}:\t[{self.min_value}, {self.max_value}]pow2"
        return f"{self.name}:\t[{self.min_value}, {self.max_value}, {self.step}]"


class FTParameterList(FTParameter):
    """Parameter that has a list of discrete values to search for."""

    def __init__(self, name: str, values: list[int]):
        super().__init__(name)
        self.values = values

    def __str__(self):
        return f"{self.name}:\t{{{', '.join(str(v) for v in self.values)}}}"


class FTParameterSet(FTParameter):
    """Parameter that has a set of discrete values to search for."""

    def __init__(self, name: str, values: list[int]):
        super().__init__(name)
        self.values = values

    def __str__(self):
        return f"{self.name}:\t{{={', '.join(str(v) for v in self.values)}=}}"


class FTParameterMinimize(FTParameter):
    """Parameter that the experiment will try to minimize."""

    def __init__(self, name: str, min_value: int):
        super().__init__(name)
        self.dynamic = True
        self.init_value = min_value
        self.step = self.init_value // 10
        if self.step < 1:
            self.step = 1

    def __str__(self):
        return f"{self.name}:\t<{self.init_value}"


class FTParameterDynVol(FTParameter):
    """Parameter for tile volume"""

    def __init__(self, name: str, init_value: int = 1, max_value: int = 1000000):
        super().__init__(name)
        self.dynamic = True
        self.init_value = init_value
        self.max_value = max_value

    def __str__(self):
        return f"{self.name}:\tdyn[tpz_vol, {self.init_value}]"


class FTParamInstance:
    """Instance of a parameter with a specific value.
    This is used to represent a specific configuration of parameters for a run.
    For example, it can represent an explicit parameter value for a FTParameterRange
    """

    def __init__(self, name: str, value: int):
        self.name = name
        self.value = value

    def __repr__(self):
        return f"{self.name}={self.value}"


def parse_param_expr(name: str, expr: str) -> FTParameter | None:
    """Parse a `--param NAME EXPR` expression. Returns None if it is invalid."""

    # check if string contains exactly one [ and one ]
    if expr.startswith("[") and expr.endswith("]"):
        if not (expr.count("[") == 1 and expr.count("]") == 1):
            return None

        range_part = expr[1:-1].strip()
        # check if the range part contains a comma
        if "," not in range_part:
            return None
        range_parts = range_part.split(",")
        if len(range_parts) < 2 or len(range_parts) > 3:
            return None

        # strip whitespaces
        range_parts = [part.strip() for part in range_parts]
        pow2 = False

        try:
            min_value = int(range_parts[0])
            max_value = int(range_parts[1])
            if min_value > max_value:
                raise ValueError("min_value must be less than max_value")
            step = 10
            if len(range_parts) == 3:
                if range_parts[2] == "pow2":
                    step = -1
                    pow2 = True
                else:
                    step = int(range_parts[2])
                    if step <= 0:
                        raise ValueError("step must be greater than 0")
        except ValueError as e:
            logger.error("Invalid parameter range: %s", e)
            return None

        return FTParameterRange(name, min_value, max_value, pow2, step)
    if expr.startswith("{=") and expr.endswith("=}"):
        if not (expr.count("{=") == 1 and expr.count("=}") == 1):
            return None
        list_part = expr[2:-2].strip()
        list_parts = list_part.split(",")
        # check if the list part contains a comma
        if len(list_parts) < 1:
            return None
        # strip whitespaces and convert to int
        try:
            values = [int(part.strip()) for part in list_parts]
        except ValueError as e:
            logger.error("Invalid parameter set: %s", e)
            return None
        return FTParameterSet(name, values)

    if expr.startswith("{") and expr.endswith("}"):
        if not (expr.count("{") == 1 and expr.count("}") == 1):
            return None

        list_part = expr[1:-1].strip()
        # check if the list part contains a comma
        list_parts = list_part.split(",")
        if len(list_parts) < 1:
            return None

        # strip whitespaces and convert to int
        try:
            values = [int(part.strip()) for part in list_parts]
        except ValueError as e:
            logger.error("Invalid parameter list: %s", e)
            return None

        return FTParameterList(name, values)
    if expr.startswith("dyn"):
        if not (expr.count("[") == 1 and expr.count("]") == 1):
            return None
        range_part = expr[4:-1].strip()
        range_parts = range_part.split(",")
        if len(range_parts) < 1:
            logger.error("Dynamic parameter requires at least one argument")
            return None
        dyn_type = range_parts[0]
        if dyn_type.strip() == "min" and len(range_parts) == 2:
            try:
                min_value = int(range_parts[1].strip())
                if min_value <= 0:
                    raise ValueError("min_value must be greater than 0")
            except ValueError as e:
                logger.error("Invalid dynamic parameter: %s", e)
                return None
            return FTParameterMinimize(name, min_value)
        if dyn_type.strip() == "tpz_vol" and len(range_parts) <= 3:
            param = FTParameterDynVol(name)
            try:
                if len(range_parts) >= 2:
                    param.init_value = int(range_parts[1].strip())
                    if param.init_value <= 0:
                        raise ValueError("init_value must be greater than 0")
                if len(range_parts) >= 3:
                    param.max_value = int(range_parts[2].strip())
                    if param.max_value <= param.init_value:
                        raise ValueError(
                            "max_value must be greater than init_value"
                        )
            except ValueError as e:
                logger.error("Invalid dynamic parameter: %s", e)
                return None
            return param
    return None
