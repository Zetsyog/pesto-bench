"""Builder chaining the source transformations that produce an FTRun."""

import logging
import re
import shutil

from pathlib import Path
from typing import Optional

from .params import FTParamInstance
from .run import FTRun
from .transforms import (
    FTBuildContext,
    FTRunBuilderStepCompile,
    FTRunBuilderStepPluto,
    FTRunBuilderTransform,
    FTTransformSourceBundle,
)
from .workdir import create_workdir, remove_workdir

logger = logging.getLogger("finetune")

_TILE_PARAM = re.compile(r"^T(\d+)$")


def tile_sizes_from_params(params: tuple[FTParamInstance, ...]) -> list[int]:
    """Pluto tile sizes from the T<n> parameters, ordered by n.

    The n only gives the order: T0,T1,T2 and T1,T2,T3 both give 3 sizes.
    """
    tiles = sorted(
        (int(m.group(1)), p.value)
        for p in params
        if (m := _TILE_PARAM.match(p.name))
    )
    return [value for _, value in tiles]


class FTRunBuilder:
    """Builder for FTRun instances.
    This is used to build FTRun instances with a fluent interface.
    """

    def __init__(self, work_root: Optional[Path] = None):
        self._work_root = work_root
        self._sources: list[Path] = []

        self._transforms: list[FTRunBuilderTransform] = []

        self._generated_files: list[Path] = []

        self._params: tuple[FTParamInstance, ...] = ()

    def with_params(self, params: tuple[FTParamInstance, ...]) -> "FTRunBuilder":
        """Set the parameters for the run."""
        self._params = params
        return self

    def from_sources(self, sources: list[Path]) -> "FTRunBuilder":
        """Set the sources for the run."""
        if not sources:
            logger.error("No sources provided for the run.")
            raise ValueError("Sources cannot be empty.")
        self._sources = [src.absolute() for src in sources]
        return self

    def pluto(
        self, pluto_bin: Path, pluto_flags: list[str], custom_vec_pragma: Optional[str]
    ) -> "FTRunBuilder":
        """Apply pluto scheduler on the sources."""
        self._transforms.append(
            FTRunBuilderStepPluto(
                pluto_bin=pluto_bin,
                pluto_flags=pluto_flags,
                tile_sizes=tile_sizes_from_params(self._params),
                custom_vec_pragma=custom_vec_pragma,
            )
        )

        return self

    def compile(
        self,
        compiler_bin: Path,
        cflags: Optional[list[str]],
        extra_flags: Optional[list[str]],
        set_parameters_macro: bool = True,
    ) -> "FTRunBuilder":
        """Indicate that the binary should be compiled from the given sources"""
        _extra_flags: list[str] = []
        if extra_flags:
            _extra_flags.extend(extra_flags)
        if set_parameters_macro:
            # Add a macro to the extra flags to set the parameters
            _extra_flags.extend(
                [f"-D{param.name}={param.value}" for param in self._params]
            )

        self._transforms.append(
            FTRunBuilderStepCompile(
                compiler_bin=compiler_bin,
                cflags=cflags if cflags else [],
                extra_flags=_extra_flags,
            )
        )
        return self

    def add_transform(self, transform: FTRunBuilderTransform) -> "FTRunBuilder":
        """Add a custom transformation step to the builder."""
        self._transforms.append(transform)
        return self

    def build(self) -> FTRun:
        """Build the FTRun instance.

        The sources are copied into a fresh work directory where every step
        writes its files. If a step fails, the returned run has `build_error`
        set: executing it does nothing and reports an error, so one bad
        configuration does not stop the whole experiment.
        """
        if not self._sources:
            logger.error("No sources provided for the run.")
            raise ValueError("Sources cannot be empty.")

        workdir = create_workdir(self._work_root)
        try:
            return self._build_in(workdir)
        except BaseException:
            remove_workdir(workdir)
            raise

    def _build_in(self, workdir: Path) -> FTRun:
        cleanup_files: list[Path] = []

        names = [src.name for src in self._sources]
        if len(set(names)) != len(names):
            logger.error("Two sources have the same file name: %s", self._sources)
            return self._failed_run(workdir, "duplicate source file names")
        try:
            sources = [Path(shutil.copy2(src, workdir)) for src in self._sources]
        except OSError as e:
            logger.error("Failed to copy the sources to '%s': %s", workdir, e)
            return self._failed_run(workdir, "cannot copy sources")

        source_dirs = list(dict.fromkeys(src.parent for src in self._sources))
        ctx = FTBuildContext(workdir=workdir, source_dirs=source_dirs, commands=[])

        for transform in self._transforms:
            output_bundle = transform.apply(
                FTTransformSourceBundle(
                    sources=sources,
                    generated_files=self._generated_files,
                    cleanup_files=cleanup_files,
                ),
                self._params,
                ctx,
            )
            if output_bundle is None:
                logger.error(
                    "Transformation step '%s' failed.", transform.__class__.__name__
                )
                return self._failed_run(
                    workdir, f"{transform.__class__.__name__} failed", ctx
                )
            sources = output_bundle.sources
            cleanup_files.extend(output_bundle.cleanup_files)
            self._generated_files.extend(output_bundle.generated_files)

        if len(sources) != 1:
            logger.error(
                "FTRunBuilder requires exactly one output file after transformations. "
                "Got %d sources: %s",
                len(sources),
                sources,
            )
            return self._failed_run(workdir, "no single binary", ctx)

        ftrun = FTRun(
            params=self._params,
            command=[str(sources[0].absolute())],
        )
        ftrun.workdir = workdir
        ftrun.build_commands = ctx.commands
        return ftrun

    def _failed_run(
        self, workdir: Path, reason: str, ctx: Optional[FTBuildContext] = None
    ) -> FTRun:
        ftrun = FTRun(params=self._params, command=[])
        ftrun.workdir = workdir
        ftrun.build_error = f"Build failed: {reason}"
        if ctx is not None:
            ftrun.build_commands = ctx.commands
        return ftrun
