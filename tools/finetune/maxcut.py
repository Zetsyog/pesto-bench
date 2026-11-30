"""gen_maxcut support: the command Pesto writes in its generated sources.

Pesto's trapezoidal tiling (TpzTiling) documents, in a comment of the generated
source, the gen_maxcut.py command that generates maxcut.h. This module extracts
that command, substitutes the finetune parameters in it, and can instantiate its
parametric isl domain with the problem size (--maxcut-param, --maxcut-instantiate).

The instantiation follows Pesto's test harness (pesto/test/harness/run_bench.py,
Maxcut.instantiate and param_values).
"""

import ast
import logging
import operator
import re
import shlex
import subprocess

from pathlib import Path
from typing import Optional

logger = logging.getLogger("finetune")


class MaxcutDomainError(Exception):
    """The domain cannot be instantiated (missing value, violated constraint, ...)."""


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


# --- domain instantiation ----------------------------------------------------

_DOMAIN = re.compile(r"\s*\[([^\]]*)\]\s*->\s*\{\s*\[([^\]]*)\]\s*:(.*)\}\s*", re.S)
_PARAMS = re.compile(r"^\s*\[([^\]]*)\]\s*->")

_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_ARITH = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def domain_params(domain: str) -> list[str]:
    """Parameters of an isl domain '[p1, p2] -> { ... }' ([] if none)."""
    match = _PARAMS.match(domain)
    if not match:
        return []
    return [p.strip() for p in match.group(1).split(",") if p.strip()]


def _split_top_level(text: str, keyword: str) -> list[str]:
    """Split text on ' keyword ' outside parentheses."""
    parts: list[str] = []
    depth, start = 0, 0
    for match in re.finditer(rf"[()]|\s{keyword}\s", text):
        token = match.group()
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0:
            parts.append(text[start : match.start()].strip())
            start = match.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _holds(constraint: str) -> bool:
    """Evaluate a variable-free isl constraint such as '100 >= 10' or
    '0 <= 2*3 - 1 < 9'. One it cannot read is assumed to hold (isl will)."""
    python = re.sub(r"(?<![<>=!])=(?!=)", "==", constraint)
    try:
        tree = ast.parse(python, mode="eval").body
    except SyntaxError:
        return True

    def value(node: ast.expr) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
            return _ARITH[type(node.op)](value(node.left), value(node.right))
        raise TypeError(ast.dump(node))

    if not isinstance(tree, ast.Compare):
        return True
    try:
        left = value(tree.left)
        for op, right_node in zip(tree.ops, tree.comparators):
            if type(op) not in _COMPARE:
                return True
            right = value(right_node)
            if not _COMPARE[type(op)](left, right):
                return False
            left = right
    except TypeError:
        return True
    return True


def instantiate_domain(domain: str, values: dict[str, int]) -> str:
    """The domain with its parameters replaced by values: '[] -> { [vars] : body }'.

    Constraints left without any variable (Pesto's parameter context, e.g.
    '_PB_N >= 10') are checked, then dropped. Raises MaxcutDomainError when one
    does not hold or when a parameter has no value.
    """
    params = domain_params(domain)
    if not params:
        return domain
    missing = [p for p in params if p not in values]
    if missing:
        raise MaxcutDomainError(f"no value for domain parameter(s) {', '.join(missing)}")
    match = _DOMAIN.fullmatch(domain)
    if not match:
        raise MaxcutDomainError(f"unexpected domain syntax: {domain}")
    variables, body = match.group(2).strip(), match.group(3)
    for param in params:
        # isl writes products as '4_PB_N': keep the coefficient
        body = re.sub(
            rf"(?<!\w)(\d+)?{re.escape(param)}(?!\w)",
            lambda m, v=str(values[param]): f"{m.group(1)}*{v}" if m.group(1) else v,
            body,
        )
    kept: list[str] = []
    conjuncts = _split_top_level(body, "and")
    if len(_split_top_level(body, "or")) > 1:
        conjuncts = [body.strip()]  # a disjunction: substitute only
    for conjunct in conjuncts:
        if re.search(r"[A-Za-z_]", conjunct):
            kept.append(conjunct)
        elif not _holds(conjunct):
            raise MaxcutDomainError(
                f"the values violate the domain context: {conjunct}"
            )
    return f"[] -> {{ [{variables}] : {' and '.join(kept)} }}"


# --- automatic parameter values ----------------------------------------------


def macro_for(param: str) -> str:
    """C macro holding a domain parameter's value.

    PolyBench's _PB_X is the runtime variable x by default
    (POLYBENCH_LOOP_BOUND), so its value is the dataset macro X.
    """
    return param[len("_PB_") :] if param.startswith("_PB_") else param


_INCLUDE = re.compile(r"^\s*#\s*include\b.*$", re.M)
_probe_cache: dict[tuple, dict[str, int]] = {}


def probe_macro_values(
    params: list[str], source_text: str, compile_cmd: list[str], workdir: Path
) -> dict[str, int]:
    """Values of the macros of params (see macro_for), read by compiling and
    running a probe with the source's #include lines (except maxcut.h).

    compile_cmd is the compiler command without input and output files: the
    probe source and '-o probe' are inserted after its first element. Params
    whose macro is not defined are absent from the result. Raises
    MaxcutDomainError if the probe does not build or run.
    """
    # maxcut.h is what gen_maxcut is about to generate: it does not exist yet
    includes = "\n".join(
        line for line in _INCLUDE.findall(source_text) if "maxcut.h" not in line
    )
    key = (tuple(compile_cmd), includes, tuple(params))
    if key in _probe_cache:
        return dict(_probe_cache[key])

    prints = "".join(
        f"#ifdef {macro_for(p)}\n"
        f'  printf("{p}=%ld\\n", (long)({macro_for(p)}));\n'
        f"#endif\n"
        for p in params
    )
    src = workdir / "maxcut_probe.c"
    binary = workdir / "maxcut_probe"
    src.write_text(
        f"#include <stdio.h>\n{includes}\nint main(void)\n{{\n{prints}  return 0;\n}}\n",
        encoding="utf-8",
    )
    cmd = [compile_cmd[0], str(src), "-o", str(binary), *compile_cmd[1:]]
    try:
        built = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if built.returncode != 0:
            raise MaxcutDomainError(
                "the probe reading the domain parameters does not build:\n"
                + built.stderr.strip()
            )
        ran = subprocess.run(
            [str(binary)], capture_output=True, text=True, check=False, cwd=workdir
        )
        if ran.returncode != 0:
            raise MaxcutDomainError("the probe reading the domain parameters failed")
    finally:
        src.unlink(missing_ok=True)
        binary.unlink(missing_ok=True)

    found: dict[str, int] = {}
    for line in ran.stdout.splitlines():
        name, _, value = line.partition("=")
        if name in params:
            found[name] = int(value)
    _probe_cache[key] = found
    return dict(found)


_logged: set[tuple] = set()


def resolve_domain(
    cmd: list[str],
    explicit: dict[str, int],
    probe: Optional[tuple[str, list[str], Path]],
) -> list[str]:
    """Replace the --domain argument of a gen_maxcut command by its instance.

    explicit values win; the other parameters are read with
    probe_macro_values when probe = (source text, compile command, work dir)
    is given. Raises MaxcutDomainError.
    """
    if "--domain" not in cmd:
        return cmd
    i = cmd.index("--domain") + 1
    if i >= len(cmd):
        return cmd
    domain = cmd[i]
    params = domain_params(domain)
    values = {p: explicit[p] for p in params if p in explicit}
    sources = {p: "--maxcut-param" for p in values}
    missing = [p for p in params if p not in values]
    if missing and probe is not None:
        found = probe_macro_values(missing, *probe)
        values.update(found)
        sources.update({p: f"macro {macro_for(p)}" for p in found})
    missing = [p for p in params if p not in values]
    if missing:
        raise MaxcutDomainError(
            f"no value for domain parameter(s) {', '.join(missing)}: not a macro of "
            f"the benchmark; give it with --maxcut-param NAME=VALUE"
        )
    key = tuple(sorted(values.items()))
    if params and key not in _logged:
        _logged.add(key)
        logger.info(
            "gen_maxcut domain parameters: %s",
            ", ".join(f"{p}={values[p]} ({sources[p]})" for p in params),
        )
    out = list(cmd)
    out[i] = instantiate_domain(domain, values)
    return out
