"""Source transformation steps chained by FTRunBuilder.

Each step takes the current sources and returns the new ones, or None on failure.
"""

import ast
import logging
import operator
import re
import shlex
import subprocess

from pathlib import Path
from typing import NamedTuple, Optional

from .params import FTParamInstance

logger = logging.getLogger("finetune")


class FTBuildContext(NamedTuple):
    """Where a run is built."""

    workdir: Path  # every step writes its files here
    source_dirs: list[Path]  # directories of the original sources, for quoted includes


_OMP_LOOP_PRAGMA = re.compile(r"^\s*#\s*pragma\s+omp\b.*\bfor\b")


def add_omp_schedule(line: str, schedule: str) -> str:
    """Add schedule(<schedule>) to an OpenMP loop pragma line.

    Only `#pragma omp ... for ...` lines without a schedule clause are changed
    (schedule is invalid on parallel, simd, atomic, barrier, ...). The clause is
    appended at the end of the pragma, before a trailing line continuation.
    """
    if not _OMP_LOOP_PRAGMA.match(line) or "schedule(" in line:
        return line
    newline = "\n" if line.endswith("\n") else ""
    body = line[: len(line) - len(newline)].rstrip()
    continuation = body.endswith("\\")
    if continuation:
        body = body[:-1].rstrip()
    body += f" schedule({schedule})"
    if continuation:
        body += " \\"
    return body + newline


_ARITH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,  # shell arithmetic is integer
    ast.Mod: operator.mod,
}


def eval_shell_arith(expr: str, values: dict[str, int]) -> int:
    """Evaluate a shell $(( )) integer expression over parameter values."""

    def ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            name = node.id
            if name not in values:
                raise KeyError(name)
            return values[name]
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_OPS:
            return _ARITH_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        raise ValueError(f"unsupported expression: {expr}")

    # shell variables may be written $NAME inside $(( ))
    try:
        tree = ast.parse(expr.replace("$", ""), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression: {expr}") from e
    return ev(tree)


def substitute_shell_vars(text: str, values: dict[str, int]) -> str:
    """Replace $((expr)), ${NAME} and $NAME by their value.

    Raises KeyError with the name of a parameter that has no value.
    """
    text = re.sub(
        r"\$\(\((.*?)\)\)", lambda m: str(eval_shell_arith(m.group(1), values)), text
    )

    def var(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        if name not in values:
            raise KeyError(name)
        return str(values[name])

    return re.sub(r"\$\{(\w+)\}|\$(\w+)", var, text)


def extract_maxcut_command(
    text: str, values: dict[str, int], script: Path, out: Path
) -> Optional[list[str]]:
    """Build the gen_maxcut.py command documented in a Pesto-generated source.

    Pesto (TpzTiling) writes a comment block starting with
    `python3 gen_maxcut.py \\` and ending at the next line starting with `*`.
    Shell variables and $(( )) expressions are replaced with parameter values,
    `gen_maxcut.py` with `script`, and the `--out` argument with `out`.
    Returns None if the text has no such command. Raises KeyError if a
    referenced parameter has no value.
    """
    lines = text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if "python3 gen_maxcut.py " in line), None
    )
    if start is None:
        return None
    cmd_str = ""
    for line in lines[start:]:
        if cmd_str and line.strip().startswith("*"):
            break
        cmd_str += line

    cmd = shlex.split(substitute_shell_vars(cmd_str, values))
    # remove empty strings and line-continuation backslashes
    cmd = [c for c in cmd if c.strip() and c != "\\"]

    for i, c in enumerate(cmd):
        if c == "gen_maxcut.py":
            cmd[i] = str(script.absolute())
        if c == "--out" and i + 1 < len(cmd):
            cmd[i + 1] = str(out)
    return cmd


class FTTransformSourceBundle(NamedTuple):
    """Bundle of sources and generated files for transformations."""

    sources: list[Path]
    generated_files: list[Path]
    cleanup_files: list[Path]


class FTRunBuilderTransform:
    """Base class for FTRunBuilder steps.
    This is used to define the steps in the builder pattern for FTRun.
    """

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        """Apply a transformation on the sources. Returns None on failure."""
        raise NotImplementedError("Subclasses must implement this method.")


class FTRunBuilderStepCompile(FTRunBuilderTransform):
    """Step for compiling the sources in the FTRunBuilder."""

    def __init__(self, compiler_bin: Path, cflags: list[str], extra_flags: list[str]):
        super().__init__()
        self.compiler_bin = compiler_bin
        self.cflags = cflags
        self.extra_flags = extra_flags

    def _build_compile_cmd(
        self, sources: list[Path], output: Path, quote_dirs: list[Path]
    ) -> list[str]:
        """Build the compile command for the sources."""
        cmd = [str(self.compiler_bin.absolute())]
        cmd.extend(self.cflags)
        # sources are copied in the work dir: let their quoted includes
        # (e.g. "gemm.h") still resolve next to the original files
        for d in quote_dirs:
            cmd.extend(["-iquote", str(d)])
        cmd.extend([str(s.absolute()) for s in sources])
        cmd.append("-o")
        cmd.append(str(output.absolute()))
        cmd.extend(self.extra_flags)
        return cmd

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        """Compile the sources with the given compiler and flags."""

        sources = input_bundle.sources
        if not sources:
            logger.error("Compilation failed: no source to compile.")
            return None

        output_bundle = FTTransformSourceBundle([], [], [])

        output = sources[-1].parent / (sources[-1].stem + ".bin")
        cmd = self._build_compile_cmd(sources, output, ctx.source_dirs)
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                restore_signals=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.error("Failed to compile binary: %s", e)
            logger.error("Compile command: %s", " ".join(cmd))
            return None
        if result.returncode != 0:
            logger.error("Compilation failed:\n%s\n%s", result.stdout, result.stderr)
            logger.error("Compile command: %s", " ".join(cmd))
            return None
        if not output.exists():
            logger.error("Compilation failed: Binary does not exist.")
            logger.error("Compile command: %s", " ".join(cmd))
            return None

        logger.debug("Compilation succeeded:\n%s", result.stdout)

        output_bundle.sources.append(output)
        output_bundle.generated_files.append(output)
        output_bundle.cleanup_files.append(output)

        return output_bundle


class FTRunBuilderStepPluto(FTRunBuilderTransform):
    """Step for applying Pluto transformations on the sources in the FTRunBuilder."""

    def __init__(
        self,
        pluto_bin: Path,
        pluto_flags: list[str],
        tile_sizes: Optional[list[int]] = None,
        custom_vec_pragma: Optional[str] = None,
    ):
        super().__init__()
        self._pluto_bin = pluto_bin
        self._pluto_flags = pluto_flags
        self._pluto_tile_sizes: list[int] = tile_sizes if tile_sizes else []
        self._custom_vec_pragma: Optional[str] = custom_vec_pragma

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        output_bundle = FTTransformSourceBundle([], [], [])

        sources = input_bundle.sources
        for src in sources:
            if not src.is_file():
                output_bundle.sources.append(src)
                continue

            # Check if the file contains at least one #pragma scop directive
            has_scop = False
            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    if "#pragma scop" in line:
                        has_scop = True
                        break
            if not has_scop:
                # no scop found, no transformation is done
                # keep the source file as is
                output_bundle.sources.append(src)
                continue

            output_file = src.with_suffix(".pluto.c")
            # pluto reads tile.sizes from its working directory
            tile_size_file = ctx.workdir / "tile.sizes"

            if tile_size_file.exists():
                tile_size_file.unlink()

            # Apply pluto on this source file
            pluto_cmd: list[str] = [
                str(self._pluto_bin),
                str(src.absolute()),
                "-o",
                str(output_file.absolute()),
            ]

            pluto_cmd.extend(self._pluto_flags)

            if len(self._pluto_tile_sizes) > 0:
                with open(tile_size_file, "w", encoding="utf-8") as f:
                    for size in self._pluto_tile_sizes:
                        f.write(f"{size}\n")

            # call pluto
            res = subprocess.run(
                pluto_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                cwd=ctx.workdir,
            )

            if tile_size_file.exists():
                tile_size_file.unlink()

            if res.returncode != 0:
                logger.error(
                    "Failed to call pluto '%s': %s",
                    " ".join(pluto_cmd),
                    res.stdout.strip() + "\n" + res.stderr.strip(),
                )
                return None

            if not output_file.exists():
                logger.error(
                    "Pluto did not generate output file '%s' for source '%s'.",
                    output_file,
                    src,
                )
                return None

            if self._custom_vec_pragma:
                # find the #pragma ivdep and #pragma vector always lines in generated file
                # and replace them with the custom pragma
                with open(output_file, "r+", encoding="utf-8") as f:
                    content = f.read()
                    content = content.replace("#pragma ivdep", "")
                    content = content.replace(
                        "#pragma vector always", self._custom_vec_pragma
                    )
                    f.seek(0)
                    f.write(content)
                    f.truncate()

            output_bundle.generated_files.append(output_file)
            output_bundle.sources.append(output_file)
            output_bundle.cleanup_files.append(output_file)

            logger.debug(
                "Generated pluto source file '%s' from '%s'.",
                output_file.absolute(),
                src,
            )
        return output_bundle


class FTRunBuilderStepOmpSchedule(FTRunBuilderTransform):
    """Step for applying OpenMP schedule on the sources in the FTRunBuilder."""

    def __init__(self, omp_schedule: str):
        super().__init__()
        self._omp_schedule = omp_schedule

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        """Apply OpenMP schedule to the sources."""
        output_bundle = FTTransformSourceBundle([], [], [])

        for src in input_bundle.sources:
            if not src.is_file():
                output_bundle.sources.append(src)
                continue

            # Check if the file contains at least one #pragma omp directive
            has_omp = False
            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    if "#pragma omp" in line:
                        has_omp = True
                        break
            if not has_omp:
                # no OpenMP found, no transformation is done
                # keep the source file as is
                output_bundle.sources.append(src)
                continue

            # update all omp clauses in the source file
            output_file = src.with_suffix(".omp.c")
            with open(src, "r", encoding="utf-8") as fin, open(
                output_file, "w", encoding="utf-8"
            ) as fout:
                for line in fin:
                    fout.write(add_omp_schedule(line, self._omp_schedule))
            output_bundle.generated_files.append(output_file)
            output_bundle.sources.append(output_file)
            output_bundle.cleanup_files.append(output_file)

        return output_bundle


class FTRunBuilderInsertIncludes(FTRunBuilderTransform):
    """Step for inserting include directives into the sources in the FTRunBuilder."""

    def __init__(self, includes: list[str]):
        super().__init__()
        self._includes = includes

        self._regex = re.compile(
            r"^\s*\#include\s+[\"<]([^\">]+)[\">]", flags=re.MULTILINE | re.UNICODE
        )

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        """Apply include directives to the sources."""
        output_bundle = FTTransformSourceBundle([], [], [])

        for src in input_bundle.sources:
            if not src.is_file():
                output_bundle.sources.append(src)
                continue

            # Insert include directives at the beginning of the source file
            output_file = src.with_suffix(".included.c")

            # prevent include duplicates: names of the headers already included
            existing_includes: set[str] = set()

            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    match = self._regex.match(line)
                    if match:
                        existing_includes.add(match.group(1))

            with open(src, "r", encoding="utf-8") as fin, open(
                output_file, "w", encoding="utf-8"
            ) as fout:
                for include in self._includes:
                    if include not in existing_includes:
                        fout.write(f"#include <{include}>\n")
                fout.write(fin.read())

            output_bundle.generated_files.append(output_file)
            output_bundle.sources.append(output_file)
            output_bundle.cleanup_files.append(output_file)

        return output_bundle


class FTRunBuilderStepGenMaxcut(FTRunBuilderTransform):
    """Step generating maxcut.h with the gen_maxcut.py command found in the sources."""

    def __init__(
        self,
        gen_maxcut_script: Path,
    ):
        super().__init__()
        self._gen_maxcut_script = gen_maxcut_script

    def apply(
        self,
        input_bundle: FTTransformSourceBundle,
        params: tuple[FTParamInstance, ...],
        ctx: FTBuildContext,
    ) -> FTTransformSourceBundle | None:
        output_bundle = FTTransformSourceBundle([], [], [])
        values = {p.name: p.value for p in params}
        out = ctx.workdir / "maxcut.h"

        for src in input_bundle.sources:
            # we keep the sources as is
            # this step only generates maxcut.h from the command in the source
            output_bundle.sources.append(src)
            if not src.is_file():
                continue

            with open(src, "r", encoding="utf-8") as f:
                text = f.read()
            try:
                cmd = extract_maxcut_command(text, values, self._gen_maxcut_script, out)
            except KeyError as e:
                logger.error(
                    "gen_maxcut command in '%s' uses parameter %s, which has no value.",
                    src,
                    e,
                )
                return None
            except ValueError as e:
                logger.error("Invalid gen_maxcut command in '%s': %s", src, e)
                return None
            if cmd is None:
                continue

            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
                cwd=ctx.workdir,
            )
            if proc.returncode != 0:
                logger.error(
                    "Failed to call gen_maxcut '%s': %s",
                    " ".join(cmd),
                    proc.stdout.strip() + "\n" + proc.stderr.strip(),
                )
                return None

            output_bundle.generated_files.append(out)
            logger.debug("Generated maxcut header file '%s' from '%s'.", out, src)
        return output_bundle
