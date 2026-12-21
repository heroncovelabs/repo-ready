"""Statically flag unsafe ``subprocess`` invocations in Python source.

``check_subprocess_safety(source)`` parses one module with :mod:`ast` -- it
never imports, executes or reads anything from disk -- and reports every
``subprocess`` call that matches one of three rules:

:data:`SHELL_TRUE`
    The call passes ``shell=True`` (or a ``shell=`` value that is not a
    literal ``False``/``None``), or it is ``subprocess.getoutput`` /
    ``subprocess.getstatusoutput``, which always run through the shell.
:data:`MISSING_TIMEOUT`
    ``run``, ``call``, ``check_call`` or ``check_output`` is called without a
    ``timeout=`` keyword, or with ``timeout=None``.  A call that forwards
    ``**kwargs`` may carry a timeout and is not reported.
:data:`COMMAND_INTERPOLATION`
    The command is a string built inline with an f-string, ``%`` formatting,
    ``str.format`` or ``+`` concatenation, and at least one interpolated value
    is not wrapped in ``shlex.quote``.  Argument lists such as
    ``["git", "log", ref]`` are not reported: no shell parses them.

Calls are resolved through the module's imports, so ``import subprocess as
sp`` followed by ``sp.run(...)`` and ``from subprocess import run`` followed
by ``run(...)`` are both recognised; a local function that merely shares a
name is not.  Findings are ordered by line, column and rule, so the same
source always yields the same findings.  The checker behaves the same on a
public repo or a private repo checkout, and :func:`render_report` turns the
findings into a Markdown summary suitable for a Graded review.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "COMMAND_INTERPOLATION",
    "MISSING_TIMEOUT",
    "RULES",
    "SHELL_TRUE",
    "SubprocessFinding",
    "check_subprocess_safety",
    "check_subprocess_sources",
    "render_report",
]

SHELL_TRUE = "shell-true"
MISSING_TIMEOUT = "missing-timeout"
COMMAND_INTERPOLATION = "command-interpolation"

RULES = (SHELL_TRUE, MISSING_TIMEOUT, COMMAND_INTERPOLATION)

_SEVERITY = {
    SHELL_TRUE: "high",
    MISSING_TIMEOUT: "medium",
    COMMAND_INTERPOLATION: "high",
}
_SUGGESTED_FIX = {
    SHELL_TRUE: "pass an argument list and drop shell=True",
    MISSING_TIMEOUT: "pass an explicit timeout= so a hung child cannot block forever",
    COMMAND_INTERPOLATION: "build an argument list or wrap every value in shlex.quote()",
}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_SPAWN_FUNCTIONS = frozenset({"run", "call", "check_call", "check_output", "Popen"})
_SHELL_FUNCTIONS = frozenset({"getoutput", "getstatusoutput"})
_TIMEOUT_FUNCTIONS = frozenset({"run", "call", "check_call", "check_output"})
_ALL_FUNCTIONS = _SPAWN_FUNCTIONS | _SHELL_FUNCTIONS

_VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
_SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class SubprocessFinding:
    """One unsafe ``subprocess`` call.

    ``rule`` is one of :data:`RULES`; ``call`` is the resolved dotted name
    such as ``"subprocess.run"``; ``line`` and ``column`` locate the call
    (1-based line, 0-based column); ``path`` echoes the caller's path, if any.
    ``suggested_fix`` is repeated at the end of ``message``.
    """

    rule: str
    severity: str
    call: str
    line: int
    column: int
    message: str
    suggested_fix: str
    path: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "rule": self.rule,
            "severity": self.severity,
            "call": self.call,
            "line": self.line,
            "column": self.column,
            "message": self.message,
            "suggested_fix": self.suggested_fix,
            "path": self.path,
        }


def check_subprocess_safety(
    source: str | bytes, *, path: str | None = None
) -> list[SubprocessFinding]:
    """Return the unsafe ``subprocess`` calls found in ``source``.

    ``bytes`` are decoded as UTF-8.  ``path`` is only echoed on findings and
    in error messages.

    Raises:
        TypeError: ``source`` is not ``str``/``bytes`` or ``path`` is not a
            string.
        ValueError: ``path`` is blank, ``source`` is not valid UTF-8, or it
            is not valid Python.
    """
    label = _normalize_path(path)
    text = _decode(source)
    try:
        tree = ast.parse(text, filename=label or "<source>")
    except SyntaxError as exc:
        where = f"{label}:" if label else "line "
        raise ValueError(f"cannot parse {where}{exc.lineno}: {exc.msg}") from None

    resolver = _ImportResolver(tree)
    findings: list[SubprocessFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = resolver.resolve(node.func)
            if name is not None:
                findings.extend(_check_call(node, name, resolver, label))
    findings.sort(key=lambda f: (f.line, f.column, _RULE_ORDER[f.rule]))
    return findings


def check_subprocess_sources(sources: Mapping[str, str | bytes]) -> list[SubprocessFinding]:
    """Check several modules keyed by path; findings are ordered by path.

    Raises:
        TypeError: ``sources`` is not a mapping, or a key or value has the
            wrong type.
        ValueError: as for :func:`check_subprocess_safety`.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping, got " + type(sources).__name__)
    for key in sources:
        if not isinstance(key, str):
            raise TypeError("source paths must be strings")
    findings: list[SubprocessFinding] = []
    for key in sorted(sources):
        findings.extend(check_subprocess_safety(sources[key], path=key))
    return findings


def render_report(
    findings: Iterable[SubprocessFinding], *, visibility: str = "public", graded: bool = False
) -> str:
    """Render ``findings`` as a Markdown report signed by the Ormas team.

    ``visibility`` is ``"public"`` or ``"private"``; ``graded`` marks the
    report as part of a Graded review.

    Raises:
        TypeError: ``findings`` is not an iterable of
            :class:`SubprocessFinding` or ``graded`` is not a bool.
        ValueError: ``visibility`` is not ``"public"`` or ``"private"``.
    """
    if visibility not in _VISIBILITY_LABELS:
        raise ValueError('visibility must be "public" or "private"')
    if not isinstance(graded, bool):
        raise TypeError("graded must be a bool")
    if isinstance(findings, (str, bytes)) or not isinstance(findings, Iterable):
        raise TypeError("findings must be an iterable of SubprocessFinding")
    items = list(findings)
    if not all(isinstance(item, SubprocessFinding) for item in items):
        raise TypeError("findings must be an iterable of SubprocessFinding")

    mode = "Graded" if graded else "Not Graded"
    lines = [
        "# Subprocess safety report",
        "",
        f"Scope: {_VISIBILITY_LABELS[visibility]} ({mode})",
        "",
    ]
    if items:
        lines.append(f"{len(items)} finding(s):")
        lines.append("")
        for item in items:
            where = f"{item.path}:{item.line}" if item.path else f"line {item.line}"
            lines.append(f"- [{item.severity}] {item.rule} at {where}: {item.message}")
    else:
        lines.append("No unsafe subprocess calls found.")
    lines += ["", f"-- {_SIGNATURE}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# input normalization


def _normalize_path(path: object) -> str | None:
    if path is None:
        return None
    if not isinstance(path, str):
        raise TypeError("path must be a string or None")
    if not path.strip():
        raise ValueError("path must be a non-blank string")
    return path.strip()


def _decode(source: object) -> str:
    if isinstance(source, bytes):
        try:
            return source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"source is not valid UTF-8: {exc.reason}") from None
    if not isinstance(source, str):
        raise TypeError("source must be str or bytes, got " + type(source).__name__)
    return source


# ---------------------------------------------------------------------------
# import resolution


class _ImportResolver:
    """Map local names bound by imports to ``subprocess``/``shlex`` names."""

    def __init__(self, tree: ast.AST) -> None:
        self._modules: dict[str, str] = {}
        self._names: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("subprocess", "shlex"):
                        self._modules[alias.asname or alias.name] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module in ("subprocess", "shlex"):
                for alias in node.names:
                    self._names[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def dotted(self, func: ast.expr) -> str | None:
        """Return the fully-qualified name ``func`` refers to, if imported."""
        if isinstance(func, ast.Name):
            return self._names.get(func.id)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            module = self._modules.get(func.value.id)
            if module is not None:
                return f"{module}.{func.attr}"
        return None

    def resolve(self, func: ast.expr) -> str | None:
        """Return the ``subprocess`` function ``func`` refers to, if any."""
        name = self.dotted(func)
        if name is None:
            return None
        module, _, leaf = name.partition(".")
        if module == "subprocess" and leaf in _ALL_FUNCTIONS:
            return name
        return None

    def is_quote(self, node: ast.expr) -> bool:
        """Whether ``node`` is a call to ``shlex.quote``."""
        return isinstance(node, ast.Call) and self.dotted(node.func) == "shlex.quote"


# ---------------------------------------------------------------------------
# rules


def _check_call(
    node: ast.Call, name: str, resolver: _ImportResolver, path: str | None
) -> list[SubprocessFinding]:
    leaf = name.rsplit(".", 1)[-1]
    keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
    forwards_kwargs = any(kw.arg is None for kw in node.keywords)
    findings: list[SubprocessFinding] = []

    shell_detail: str | None = None
    if leaf in _SHELL_FUNCTIONS:
        shell_detail = "always runs the command through a shell"
    elif "shell" in keywords:
        shell = keywords["shell"]
        if not isinstance(shell, ast.Constant):
            shell_detail = "passes a non-literal shell= value"
        elif shell.value:
            shell_detail = "passes shell=True"
    if shell_detail is not None:
        findings.append(_finding(SHELL_TRUE, node, name, path, shell_detail))

    if leaf in _TIMEOUT_FUNCTIONS and not forwards_kwargs:
        timeout = keywords.get("timeout")
        if timeout is None:
            findings.append(_finding(MISSING_TIMEOUT, node, name, path, "has no timeout="))
        elif isinstance(timeout, ast.Constant) and timeout.value is None:
            findings.append(_finding(MISSING_TIMEOUT, node, name, path, "passes timeout=None"))

    command = node.args[0] if node.args else keywords.get("args")
    if command is not None:
        kind = _unsanitized_interpolation(command, resolver)
        if kind is not None:
            detail = f"builds the command string with {kind} of an unquoted value"
            findings.append(_finding(COMMAND_INTERPOLATION, node, name, path, detail))
    return findings


def _unsanitized_interpolation(node: ast.expr, resolver: _ImportResolver) -> str | None:
    """Describe how ``node`` interpolates an unquoted value, or ``None``."""
    if isinstance(node, ast.JoinedStr):
        values = [part.value for part in node.values if isinstance(part, ast.FormattedValue)]
        return "an f-string" if _any_unquoted(values, resolver) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and _is_str(node.left):
        right = node.right
        values = list(right.elts) if isinstance(right, ast.Tuple) else [right]
        return "%-formatting" if _any_unquoted(values, resolver) else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
        and _is_str(node.func.value)
    ):
        values = list(node.args) + [kw.value for kw in node.keywords]
        return "str.format" if _any_unquoted(values, resolver) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        operands = _flatten_add(node)
        if any(_is_str(operand) for operand in operands) and _any_unquoted(operands, resolver):
            return "concatenation"
    return None


def _flatten_add(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add(node.left) + _flatten_add(node.right)
    return [node]


def _any_unquoted(values: Iterable[ast.expr], resolver: _ImportResolver) -> bool:
    for value in values:
        if isinstance(value, ast.Constant) or resolver.is_quote(value):
            continue
        if isinstance(value, ast.JoinedStr) and _unsanitized_interpolation(value, resolver) is None:
            continue
        return True
    return False


def _is_str(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _finding(
    rule: str, node: ast.Call, name: str, path: str | None, detail: str
) -> SubprocessFinding:
    fix = _SUGGESTED_FIX[rule]
    return SubprocessFinding(
        rule=rule,
        severity=_SEVERITY[rule],
        call=name,
        line=node.lineno,
        column=node.col_offset,
        message=f"`{name}` {detail}. Suggested fix: {fix}.",
        suggested_fix=fix,
        path=path,
    )
