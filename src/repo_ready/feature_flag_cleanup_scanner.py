"""Scan Python source text for feature-flag guards and stale flag references.

``scan_feature_flags`` is a pure, offline, standard-library analysis.  It takes
a mapping of ``path -> Python source text`` and the flag names that are still
``active_flags``, and returns a :class:`FeatureFlagScan` with one
:class:`FlagUsage` per guard site so a cleanup review can see which flags are
stale (their guards are dead code) and how many dead branches they leave
behind.

Recognised guards
-----------------
A feature-flag guard is a boolean context built from a call or environment
lookup that names a flag with a non-empty string literal:

- a direct predicate call -- ``flag("x")``, ``is_enabled("x")``,
  ``feature_enabled("x")``, ``flag_enabled("x")``, ``is_flag_enabled("x")``,
  ``is_feature_enabled("x")``, ``feature_flag("x")``, ``get_flag("x")`` or
  ``feature("x")``; the literal is the first positional argument or a keyword
  named ``flag``, ``name`` or ``key``;
- a dotted predicate call -- ``flags.is_enabled("x")``,
  ``settings.feature_flag("x")``, ``flags.enabled("x")`` -- matched by the
  attribute name on any receiver;
- an environment lookup keyed by the flag name -- ``os.environ["x"]``,
  ``os.environ.get("x")`` or ``os.getenv("x")``.  ``import os as operating``,
  ``from os import environ as env`` and ``from os import getenv as ge`` are
  followed, and relative imports are never matched against ``os``.

A computed value such as ``flag(some_name)`` is not a guard, and neither is a
literal of length zero.

Polarity
--------
A guard is *positive* (``polarity == "on"``) when truthiness of the flag turns
the branch on, and *negative* (``polarity == "off"``) when the branch runs
while the flag is off:

- ``not flag("x")`` is negative;
- a comparison against a boolean literal reads the flag as enabled when the
  comparison holds for a truthy predicate: ``flag("x") == True``,
  ``flag("x") is True``, ``flag("x") is not False``, ``flag("x") != False``
  and the mirrored ``True == flag("x")`` stay positive, while
  ``flag("x") == False``, ``flag("x") is False``, ``flag("x") is not True``,
  ``flag("x") != True`` and ``False == flag("x")`` are negative;
- a comparison against anything else (``flag("x") is None``, a string, a
  number) is not treated as a guard, and neither is a chained comparison;
- an ``and``/``or`` expression is not a single guard: each operand that is
  itself a guard is reported at its own polarity, so
  ``if not on and flag("x")`` has one negative guard for ``on`` and one
  positive guard for ``x``.  A ``not`` that wraps a compound expression flips
  the polarity of every guard inside it without De Morgan rewriting, so
  ``not (flag("a") and flag("b"))`` reports both ``a`` and ``b`` as negative.

Recognised boolean contexts
---------------------------
Guards are reported wherever a boolean test decides control flow:

- the test of an ``if`` (``kind == "if"``);
- each branch of an ``elif`` chain (``kind == "elif"``; the parser nests the
  ``elif`` as the ``If`` in the parent's ``orelse``);
- the test of a ``while`` (``kind == "while"``);
- the test of a conditional expression ``a if flag("x") else b``
  (``kind == "ifexp"``);
- an ``assert`` test (``kind == "assert"``).

A guard inside a larger expression (a call argument, a return value, a
comprehension filter) is still visited as a child node, but it is not a guard
site unless it sits in one of the boolean contexts above.

Branches and dead code
----------------------
For each guard the scanner records the half-open line range
``branch_start_line <= line < branch_end_line`` of the branch that runs only
while the flag allows it and so is deleted or skipped when the flag is
removed:

- an ``if``/``elif`` guards its ``then`` body; if a following ``elif``/``else``
  exists the range stops at that clause's line;
- a ``while`` guards its ``else`` clause (the skipped loop's ``else`` runs
  once the flag is gone), giving ``(0, 0)`` when there is none;
- a conditional expression guards its ``orelse`` expression;
- an ``assert`` guards its message expression, giving ``(0, 0)`` when there is
  none.

A flag listed in ``active_flags`` is *live*: its guard still reads a real
flag and is not dead.  Any other flag is *stale*: its guard reads a name that
is no longer active, so the branch it opens is dead.  ``dead`` is ``True`` for
a guard on a stale flag, and ``dead_branches`` is ``1`` when that guard also
carries a non-empty branch range (else ``0``), so a bare ``assert flag("x")``
on a stale flag counts as a dead guard but opens no dead *branch*.

Report
------
The returned :class:`FeatureFlagScan` holds:

- ``usages`` -- tuple of :class:`FlagUsage`, sorted by path, then line, then
  column, then flag name;
- ``stale_flags`` -- sorted tuple of every referenced flag not in
  ``active_flags``;
- ``unused_active_flags`` -- sorted tuple of ``active_flags`` never referenced
  by a guard;
- ``dead_branches`` -- total dead branch sites across all guards;
- ``flag_totals`` -- dict mapping each referenced flag to its guard count,
  keys sorted;
- ``parse_errors`` -- tuple of :class:`ParseError`, one per unparsable
  source, in path order; an unparsable source contributes no usages.

Everything is deterministic: output depends only on the supplied mapping and
flag list, never on mapping iteration order, and contains no timestamps or
random identifiers.  ``active_flags`` is any iterable of flag names (a bare
string is rejected as ambiguous); a non-string flag name raises ``TypeError``
and so does a source that is neither ``str`` nor ``bytes``.  Sources are
parsed with :mod:`ast` and are never imported or executed.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "FLAG_CALL_NAMES",
    "KEYWORD_FLAG_NAMES",
    "FlagUsage",
    "FeatureFlagScan",
    "ParseError",
    "scan_feature_flags",
]

#: Bare function names treated as feature-flag predicates.
FLAG_CALL_NAMES: frozenset[str] = frozenset(
    {
        "feature",
        "feature_enabled",
        "feature_flag",
        "flag",
        "flag_enabled",
        "get_flag",
        "is_enabled",
        "is_feature_enabled",
        "is_flag_enabled",
    }
)

#: Attribute names on any receiver treated as flag predicates.
FLAG_ATTRIBUTE_NAMES: frozenset[str] = FLAG_CALL_NAMES | frozenset({"enabled"})

#: Keyword names that carry the flag name when it is not the first positional.
KEYWORD_FLAG_NAMES: tuple[str, ...] = ("flag", "name", "key")


@dataclass(frozen=True)
class ParseError:
    """A source that could not be parsed, at the interpreter-reported position.

    ``line`` and ``column`` are 1-based and fall back to ``1`` when the
    interpreter reports no position (for example a null byte in the source).
    """

    path: str
    line: int
    column: int
    message: str


@dataclass(frozen=True)
class FlagUsage:
    """One feature-flag guard site at an exact source span.

    ``line``/``column`` are the 1-based character start of the guard expression
    and ``end_line``/``end_column`` its exclusive end (``ast``'s byte offsets
    are converted to character columns).  ``polarity`` is ``"on"`` when the
    branch runs while the flag is enabled and ``"off"`` when it runs while the
    flag is disabled.  ``kind`` is the boolean context: ``"if"``, ``"elif"``,
    ``"while"``, ``"ifexp"`` or ``"assert"``.

    ``branch_start_line <= line < branch_end_line`` is the branch deleted when
    the flag is removed, or ``(0, 0)`` when the guard opens no separate branch.
    ``dead`` is ``True`` when the flag is absent from ``active_flags``;
    ``dead_branches`` is ``1`` for a dead guard that carries a branch.
    """

    path: str
    line: int
    column: int
    end_line: int
    end_column: int
    flag: str
    polarity: str
    kind: str
    branch_start_line: int
    branch_end_line: int
    dead: bool
    dead_branches: int

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "end_line": self.end_line,
            "end_column": self.end_column,
            "flag": self.flag,
            "polarity": self.polarity,
            "kind": self.kind,
            "branch_start_line": self.branch_start_line,
            "branch_end_line": self.branch_end_line,
            "dead": self.dead,
            "dead_branches": self.dead_branches,
        }


@dataclass(frozen=True)
class FeatureFlagScan:
    """Aggregate result of :func:`scan_feature_flags` over all sources."""

    usages: tuple[FlagUsage, ...]
    stale_flags: tuple[str, ...]
    unused_active_flags: tuple[str, ...]
    dead_branches: int
    flag_totals: dict[str, int]
    parse_errors: tuple[ParseError, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no stale flag and no parse error was found."""
        return not self.stale_flags and not self.parse_errors

    def to_dict(self) -> dict[str, object]:
        return {
            "usages": [usage.to_dict() for usage in self.usages],
            "stale_flags": list(self.stale_flags),
            "unused_active_flags": list(self.unused_active_flags),
            "dead_branches": self.dead_branches,
            "flag_totals": dict(self.flag_totals),
            "parse_errors": [
                {
                    "path": error.path,
                    "line": error.line,
                    "column": error.column,
                    "message": error.message,
                }
                for error in self.parse_errors
            ],
        }


def _normalize_active_flags(active_flags: Iterable[str]) -> frozenset[str]:
    """Return the active flag names as a frozenset, rejecting non-strings."""
    if isinstance(active_flags, (str, bytes, bytearray)):
        raise TypeError("active_flags must be an iterable of flag names, not a string")
    try:
        names_iter = iter(active_flags)
    except TypeError as exc:
        raise TypeError(
            f"active_flags must be an iterable of flag names, got {type(active_flags).__name__}"
        ) from exc
    names: set[str] = set()
    for name in names_iter:
        if not isinstance(name, str):
            raise TypeError(
                f"active_flags entries must be strings, got {type(name).__name__}"
            )
        names.add(name)
    return frozenset(names)


def scan_feature_flags(
    sources: Mapping[str, str],
    *,
    active_flags: Iterable[str],
) -> FeatureFlagScan:
    """Scan ``sources`` for feature-flag guards and report stale flags.

    Args:
        sources: Mapping of path to Python source text (``str`` or ``bytes``,
            as accepted by :func:`ast.parse`).  Iteration order is irrelevant.
        active_flags: Flag names still in service; any iterable of strings.
            Duplicates are collapsed and order is ignored.

    Returns:
        A :class:`FeatureFlagScan` with every guard site and the stale-flag
        summary described in the module docstring.

    Raises:
        TypeError: ``sources`` is not a mapping, a path is not a string, a
            source value is neither ``str`` nor ``bytes``, ``active_flags``
            is a bare string or holds a non-string.
    """
    if not isinstance(sources, Mapping):
        raise TypeError(f"sources must be a mapping, got {type(sources).__name__}")
    active = _normalize_active_flags(active_flags)

    usages: list[FlagUsage] = []
    parse_errors: list[ParseError] = []
    for path in sorted(sources):
        if not isinstance(path, str):
            raise TypeError(f"source paths must be strings, got {type(path).__name__}")
        source = sources[path]
        if not isinstance(source, (str, bytes)):
            raise TypeError(
                f"source for {path!r} must be str or bytes, got {type(source).__name__}"
            )
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError) as exc:
            parse_errors.append(_parse_error(path, exc))
            continue
        usages.extend(_scan_tree(path, tree, active, _source_lines(source)))

    usages.sort(key=_usage_sort_key)
    referenced = {usage.flag for usage in usages}
    totals = {flag: 0 for flag in sorted(referenced)}
    for usage in usages:
        totals[usage.flag] += 1
    stale = tuple(sorted(referenced - active))
    unused = tuple(sorted(active - referenced))
    return FeatureFlagScan(
        usages=tuple(usages),
        stale_flags=stale,
        unused_active_flags=unused,
        dead_branches=sum(usage.dead_branches for usage in usages),
        flag_totals=totals,
        parse_errors=tuple(parse_errors),
    )


def _usage_sort_key(usage: FlagUsage) -> tuple:
    return (usage.path, usage.line, usage.column, usage.flag, usage.kind, usage.polarity)


def _parse_error(path: str, exc: BaseException) -> ParseError:
    line = getattr(exc, "lineno", None) or 1
    column = getattr(exc, "offset", None) or 1
    message = getattr(exc, "msg", None) or str(exc)
    return ParseError(
        path=path,
        line=max(int(line), 1),
        column=max(int(column), 1),
        message=str(message),
    )


# ---------------------------------------------------------------------------
# Per-file import aliases


@dataclass(frozen=True)
class _OsAliases:
    """Local names bound to ``os``, ``os.environ`` and ``os.getenv``."""

    os_names: frozenset[str] = frozenset()
    environ_names: frozenset[str] = frozenset()
    getenv_names: frozenset[str] = frozenset()


def _collect_os_aliases(tree: ast.AST) -> _OsAliases:
    """Collect ``os``/``environ``/``getenv`` aliases from one module's imports."""
    os_names: set[str] = set()
    environ_names: set[str] = set()
    getenv_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
            for alias in node.names:
                if alias.name == "environ":
                    environ_names.add(alias.asname or alias.name)
                elif alias.name == "getenv":
                    getenv_names.add(alias.asname or alias.name)
    return _OsAliases(
        os_names=frozenset(os_names),
        environ_names=frozenset(environ_names),
        getenv_names=frozenset(getenv_names),
    )


def _elif_nodes(tree: ast.AST) -> set[int]:
    """Return the ``id()`` of every ``If`` node that the parser built as ``elif``.

    An ``elif`` is an ``If`` that is the sole statement in the ``orelse`` of a
    parent ``If`` *and* starts at the same column as that parent (the ``elif``
    keyword lines up with the ``if`` keyword).  A nested ``if`` inside an
    ``else:`` block is indented further and so stays a plain ``if``.
    """
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and len(node.orelse) == 1:
            child = node.orelse[0]
            if isinstance(child, ast.If) and child.col_offset == node.col_offset:
                found.add(id(child))
    return found


def _source_lines(source: str | bytes) -> list[str]:
    """Return the decoded source lines in the form ``ast`` counts them."""
    if isinstance(source, bytes):
        source = source.decode("utf-8", errors="replace")
    return source.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _char_column(lines: list[str], line: int, byte_offset: int) -> int:
    """Convert an ``ast`` UTF-8 byte offset into a 1-based character column."""
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    prefix = text.encode("utf-8")[:byte_offset]
    return len(prefix.decode("utf-8", errors="ignore")) + 1


def _scan_tree(
    path: str, tree: ast.AST, active: frozenset[str], lines: list[str]
) -> list[FlagUsage]:
    aliases = _collect_os_aliases(tree)
    scanner = _Scanner(path, active, aliases, _elif_nodes(tree), lines)
    scanner.visit(tree)
    return scanner.usages


# ---------------------------------------------------------------------------
# AST scanning


class _Scanner(ast.NodeVisitor):
    """Walk one parsed module and collect every feature-flag guard site."""

    def __init__(
        self,
        path: str,
        active: frozenset[str],
        aliases: _OsAliases,
        elif_nodes: set[int],
        lines: list[str],
    ) -> None:
        self.path = path
        self.active = active
        self.aliases = aliases
        self.elif_nodes = elif_nodes
        self.lines = lines
        self.usages: list[FlagUsage] = []

    def visit_If(self, node: ast.If) -> None:
        terms = _guard_terms(node.test, self.aliases)
        if terms:
            kind = "elif" if id(node) in self.elif_nodes else "if"
            branch = _if_branch(node)
            for flag, polarity, test_node in terms:
                self._record(flag, polarity, kind, test_node, branch)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        terms = _guard_terms(node.test, self.aliases)
        if terms:
            branch = _statement_span(node.orelse)
            for flag, polarity, test_node in terms:
                self._record(flag, polarity, "while", test_node, branch)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        terms = _guard_terms(node.test, self.aliases)
        if terms:
            branch = (
                node.orelse.lineno,
                (node.orelse.end_lineno or node.orelse.lineno) + 1,
            )
            for flag, polarity, test_node in terms:
                self._record(flag, polarity, "ifexp", test_node, branch)
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        terms = _guard_terms(node.test, self.aliases)
        if terms:
            branch = (
                (node.msg.lineno, (node.msg.end_lineno or node.msg.lineno) + 1)
                if node.msg is not None
                else (0, 0)
            )
            for flag, polarity, test_node in terms:
                self._record(flag, polarity, "assert", test_node, branch)
        self.generic_visit(node)

    def _record(
        self,
        flag: str,
        polarity: str,
        kind: str,
        test_node: ast.expr,
        branch: tuple[int, int],
    ) -> None:
        dead = flag not in self.active
        has_branch = branch != (0, 0)
        branch_start, branch_end = branch if has_branch else (0, 0)
        end_line = test_node.end_lineno or test_node.lineno
        end_offset = (
            test_node.end_col_offset
            if test_node.end_col_offset is not None
            else test_node.col_offset
        )
        self.usages.append(
            FlagUsage(
                path=self.path,
                line=test_node.lineno,
                column=_char_column(self.lines, test_node.lineno, test_node.col_offset),
                end_line=end_line,
                end_column=_char_column(self.lines, end_line, end_offset),
                flag=flag,
                polarity=polarity,
                kind=kind,
                branch_start_line=branch_start,
                branch_end_line=branch_end,
                dead=dead,
                dead_branches=1 if dead and has_branch else 0,
            )
        )


# ---------------------------------------------------------------------------
# Guard recognition


def _guard_terms(
    node: ast.expr, aliases: _OsAliases
) -> list[tuple[str, str, ast.expr]]:
    """Return ``(flag, polarity, guard-node)`` for each guard inside ``node``."""
    found: list[tuple[str, str, ast.expr]] = []
    _collect_terms(node, positive=True, aliases=aliases, found=found)
    return found


def _collect_terms(
    node: ast.expr,
    *,
    positive: bool,
    aliases: _OsAliases,
    found: list[tuple[str, str, ast.expr]],
) -> None:
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            _collect_terms(value, positive=positive, aliases=aliases, found=found)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _collect_terms(node.operand, positive=not positive, aliases=aliases, found=found)
        return
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left, right = node.left, node.comparators[0]
        op = node.ops[0]
        # ``flag("x") == True`` / ``flag("x") is False`` and the mirrored
        # ``False == flag("x")`` compare the predicate against a boolean
        # literal.  The comparison reads the flag as enabled when it is true
        # for a truthy predicate and as disabled when it is true for a falsy
        # one; any other comparison is left alone.
        constant, candidate = _comparison_operands(op, left, right)
        if candidate is not None and constant is not None:
            truth = _comparison_polarity(op, constant)
            if truth is not None:
                _collect_terms(
                    candidate,
                    positive=positive if truth else not positive,
                    aliases=aliases,
                    found=found,
                )
                return
        return
    flag = _guard_flag_name(node, aliases)
    if flag is not None:
        found.append((flag, "on" if positive else "off", node))


def _comparison_operands(
    op: ast.cmpop, left: ast.expr, right: ast.expr
) -> tuple[bool | None, ast.expr | None]:
    """Return ``(constant, candidate)`` for a boolean-literal comparison.

    ``constant`` is the boolean literal's value (``True``/``False``) and
    ``candidate`` the other operand; both are ``None`` when the comparison does
    not involve a boolean literal or the operator is not equality-like.
    """
    if not isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
        return None, None
    if isinstance(right, ast.Constant) and isinstance(right.value, bool):
        return right.value, left
    if isinstance(left, ast.Constant) and isinstance(left.value, bool):
        return left.value, right
    return None, None


def _comparison_polarity(op: ast.cmpop, constant: bool) -> bool | None:
    """Return whether the comparison holds for a truthy predicate.

    ``True`` means "the comparison is true when the flag is on", ``False``
    when it is true while the flag is off, and ``None`` for an operator the
    truth table does not cover.
    """
    if isinstance(op, (ast.Eq, ast.Is)):
        return constant
    if isinstance(op, (ast.NotEq, ast.IsNot)):
        return not constant
    return None


def _guard_flag_name(node: ast.expr, aliases: _OsAliases) -> str | None:
    """Return the literal flag name when ``node`` is a recognised guard."""
    if isinstance(node, ast.Call):
        return _call_flag_name(node, aliases)
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        if _is_environ(node.value, aliases):
            return _literal_flag(node.slice)
    return None


def _call_flag_name(call: ast.Call, aliases: _OsAliases) -> str | None:
    """Return the literal flag ``call`` passes when its callee is a predicate."""
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "get"
        and _is_environ(func.value, aliases)
    ):
        return _literal_flag(_first_argument(call, "key"))
    if isinstance(func, ast.Attribute) and func.attr == "getenv":
        if isinstance(func.value, ast.Name) and func.value.id in aliases.os_names:
            return _literal_flag(_first_argument(call, "key"))
    if isinstance(func, ast.Name) and func.id in aliases.getenv_names:
        return _literal_flag(_first_argument(call, "key"))
    if isinstance(func, ast.Name) and func.id in FLAG_CALL_NAMES:
        return _literal_flag(_first_argument(call, None))
    if isinstance(func, ast.Attribute) and func.attr in FLAG_ATTRIBUTE_NAMES:
        return _literal_flag(_first_argument(call, None))
    return None


def _is_environ(node: ast.expr, aliases: _OsAliases) -> bool:
    """Return ``True`` when ``node`` names ``os.environ`` or one of its aliases."""
    if isinstance(node, ast.Name):
        return node.id in aliases.environ_names
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id in aliases.os_names
    )


def _first_argument(call: ast.Call, keyword: str | None) -> ast.expr | None:
    """Return the expression that carries the flag name for ``call``."""
    if call.args:
        return call.args[0]
    preferred: ast.expr | None = None
    fallback: ast.expr | None = None
    for kw in call.keywords:
        if kw.arg is None:
            continue
        if keyword is not None and kw.arg == keyword:
            preferred = kw.value
        elif kw.arg in KEYWORD_FLAG_NAMES and fallback is None:
            fallback = kw.value
    if preferred is not None:
        return preferred
    return fallback


def _literal_flag(node: ast.expr | None) -> str | None:
    """Return a non-empty string literal from ``node``, else ``None``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value:
        return node.value
    return None


# ---------------------------------------------------------------------------
# Branch range helpers


def _if_branch(node: ast.If) -> tuple[int, int]:
    """Return the half-open line range of the ``if``/``elif`` branch body.

    The guarded branch is the ``then`` body.  When a following ``elif`` or
    ``else`` clause exists the range stops at that clause's first line.
    """
    span = _statement_span(node.body)
    if span == (0, 0):
        return (0, 0)
    start, end = span
    if node.orelse:
        end = min(end, node.orelse[0].lineno)
    if end <= start:
        return (0, 0)
    return (start, end)


def _statement_span(body: list[ast.stmt]) -> tuple[int, int]:
    """Return the half-open line span of ``body``, or ``(0, 0)`` when empty."""
    if not body:
        return (0, 0)
    start = body[0].lineno
    end = max((stmt.end_lineno or stmt.lineno for stmt in body), default=start) + 1
    return (start, end)
