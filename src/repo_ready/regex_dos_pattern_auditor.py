"""Flag regex literals whose nested quantifiers invite catastrophic backtracking.

``audit_source`` is a pure, offline, standard-library analysis of Python source
text, suitable for both public repo and private repo audits.  It finds calls
to the ``re`` module whose pattern is a string or bytes literal and checks
each pattern with :func:`analyze_pattern`.

Recognised calls
----------------
``compile``, ``match``, ``search``, ``fullmatch``, ``findall``, ``finditer``,
``split``, ``sub`` and ``subn``, called as ``re.compile(...)`` (also through
``import re as rx``) or as a bare name imported with ``from re import compile``
(also ``as`` aliases).  The pattern is the first positional argument or the
``pattern=`` keyword.  Computed patterns (names, f-strings, concatenations)
are skipped.  A ``flags`` argument that mentions ``re.VERBOSE``/``re.X`` (or
an imported ``VERBOSE``/``X``) makes the pattern parse in verbose mode, as
does a leading inline ``(?x)``.

Rules
-----
- ``nested_quantifier`` (severity ``high``): an unbounded repeat (``*``,
  ``+``, ``{m,}``) whose body contains another unbounded repeat, such as
  ``(a+)+`` or ``(?:\\w+\\s*)*``.
- ``nested_quantifier`` (severity ``medium``): an unbounded repeat whose body
  contains a variable bounded repeat that can match more than one item, such
  as ``(a{1,5})*``.  An optional item (``?``) alone is not flagged.
- ``invalid_pattern`` (severity ``error``): the literal does not compile.

Possessive quantifiers (``a++``), atomic groups (``(?>...)``) and lookaround
bodies never backtrack once matched, so they neither trigger a finding as the
outer repeat nor count as a dangerous inner repeat.  Only the outermost
dangerous repeat of a nest is reported.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "PatternFinding",
    "RegexAuditReport",
    "RegexFinding",
    "analyze_pattern",
    "audit_source",
    "audit_sources",
    "render_markdown",
]

RULE_NESTED = "nested_quantifier"
RULE_INVALID = "invalid_pattern"

# Positional index of the ``flags`` argument for each audited ``re`` function.
_FLAGS_POSITION: dict[str, int] = {
    "compile": 1,
    "match": 2,
    "search": 2,
    "fullmatch": 2,
    "findall": 2,
    "finditer": 2,
    "split": 3,
    "sub": 4,
    "subn": 4,
}
_VERBOSE_NAMES = frozenset({"VERBOSE", "X"})
_QUANTIFIER_BRACE = re.compile(r"\{(\d*)(,(\d*))?\}")
_INLINE_FLAGS = re.compile(r"\(\?([aiLmsux]+)\)")
_ESCAPE_WIDTH = {"x": 2, "u": 4, "U": 8}


@dataclass(frozen=True)
class PatternFinding:
    """One problem inside a single regex pattern."""

    rule: str
    severity: str
    offset: int
    outer: str
    inner: str
    message: str


@dataclass(frozen=True)
class RegexFinding:
    """A :class:`PatternFinding` located at a call site in Python source."""

    path: str
    line: int
    column: int
    function: str
    pattern: str
    rule: str
    severity: str
    offset: int
    message: str


@dataclass(frozen=True)
class RegexAuditReport:
    """Findings for one or more sources, sorted by location."""

    findings: tuple[RegexFinding, ...] = ()
    patterns_checked: int = 0
    files_scanned: int = 0

    @property
    def passed(self) -> bool:
        return not self.findings


@dataclass
class _Node:
    kind: str  # "seq", "alt", "group", "repeat" or "atom"
    start: int
    end: int = 0
    children: list[_Node] = field(default_factory=list)
    min: int = 1
    max: int | None = 1
    possessive: bool = False
    opaque: bool = False  # atomic group or lookaround: never backtracked into


class _Parser:
    """Recursive-descent parser for patterns already accepted by ``re``."""

    def __init__(self, pattern: str, verbose: bool) -> None:
        self.text = pattern
        self.pos = 0
        self.verbose = verbose

    def parse(self) -> _Node:
        node = self._alternation()
        if self.pos != len(self.text):
            raise ValueError(f"unbalanced ')' at offset {self.pos}")
        return node

    def _peek(self, ahead: int = 0) -> str:
        index = self.pos + ahead
        return self.text[index] if index < len(self.text) else ""

    def _skip_verbose_space(self) -> None:
        while self.verbose and self.pos < len(self.text):
            char = self.text[self.pos]
            if char.isspace():
                self.pos += 1
            elif char == "#":
                newline = self.text.find("\n", self.pos)
                self.pos = len(self.text) if newline < 0 else newline + 1
            else:
                return

    def _alternation(self) -> _Node:
        start = self.pos
        branches = [self._sequence()]
        while self._peek() == "|":
            self.pos += 1
            branches.append(self._sequence())
        if len(branches) == 1:
            return branches[0]
        return _Node("alt", start, self.pos, branches)

    def _sequence(self) -> _Node:
        node = _Node("seq", self.pos)
        while True:
            self._skip_verbose_space()
            if self._peek() in ("", "|", ")"):
                break
            item = self._atom()
            if item is not None:
                node.children.append(self._quantified(item))
        node.end = self.pos
        return node

    def _quantified(self, item: _Node) -> _Node:
        while True:
            self._skip_verbose_space()
            bounds = self._quantifier()
            if bounds is None:
                return item
            possessive = False
            if self._peek() == "?":
                self.pos += 1
            elif self._peek() == "+":
                self.pos += 1
                possessive = True
            low, high = bounds
            item = _Node(
                "repeat",
                item.start,
                self.pos,
                [item],
                min=low,
                max=high,
                possessive=possessive,
            )

    def _quantifier(self) -> tuple[int, int | None] | None:
        char = self._peek()
        if char in ("*", "+", "?"):
            self.pos += 1
            return {"*": (0, None), "+": (1, None), "?": (0, 1)}[char]
        if char != "{":
            return None
        match = _QUANTIFIER_BRACE.match(self.text, self.pos)
        if match is None or (match.group(2) is None and not match.group(1)):
            return None
        self.pos = match.end()
        low = int(match.group(1) or 0)
        if match.group(2) is None:
            return low, low
        return low, int(match.group(3)) if match.group(3) else None

    def _atom(self) -> _Node | None:
        start = self.pos
        char = self._peek()
        if char == "(":
            return self._group()
        if char == "[":
            self._skip_class()
        elif char == "\\":
            self._skip_escape()
        else:
            self.pos += 1
        return _Node("atom", start, self.pos)

    def _group(self) -> _Node | None:
        start = self.pos
        self.pos += 1
        opaque = False
        if self._peek() == "?":
            self.pos += 1
            marker = self._peek()
            if marker == "#":
                self.pos = self.text.index(")", self.pos) + 1
                return None
            if marker == "P" and self._peek(1) == "=":
                self.pos = self.text.index(")", self.pos) + 1
                return _Node("atom", start, self.pos)
            if marker == "P":
                self.pos = self.text.index(">", self.pos) + 1
            elif marker == "<" and self._peek(1) not in ("=", "!"):
                self.pos = self.text.index(">", self.pos) + 1
            elif marker == "<":
                self.pos += 2
                opaque = True
            elif marker in ("=", "!", ">"):
                self.pos += 1
                opaque = True
            elif marker == ":":
                self.pos += 1
            elif marker == "(":
                self.pos = self.text.index(")", self.pos) + 1
            else:
                close = min(
                    index
                    for index in (self.text.find(":", self.pos), self.text.find(")", self.pos))
                    if index >= 0
                )
                is_global = self.text[close] == ")"
                self.pos = close + 1
                if is_global:
                    return None
        body = self._alternation()
        self.pos += 1  # closing ")"
        return _Node("group", start, self.pos, [body], opaque=opaque)

    def _skip_class(self) -> None:
        self.pos += 1
        if self._peek() == "^":
            self.pos += 1
        if self._peek() == "]":
            self.pos += 1
        while self._peek() != "]":
            if self._peek() == "\\":
                self._skip_escape()
            else:
                self.pos += 1
        self.pos += 1

    def _skip_escape(self) -> None:
        self.pos += 1
        char = self._peek()
        self.pos += 1
        if char in _ESCAPE_WIDTH:
            self.pos += _ESCAPE_WIDTH[char]
        elif char == "N" and self._peek() == "{":
            self.pos = self.text.index("}", self.pos) + 1
        elif char.isdigit():
            # Backreference or octal escape: at most three digits in total.
            for _ in range(2):
                if self._peek().isdigit():
                    self.pos += 1


def _is_unbounded(node: _Node) -> bool:
    return node.kind == "repeat" and node.max is None and not node.possessive


def _inner_repeats(node: _Node) -> list[_Node]:
    """Return backtracking repeats that can vary in length, below ``node``."""
    found: list[_Node] = []
    for child in node.children:
        if child.opaque or (child.kind == "repeat" and child.possessive):
            continue
        if child.kind == "repeat" and (
            child.max is None or (child.max > 1 and child.max > child.min)
        ):
            found.append(child)
        found.extend(_inner_repeats(child))
    return found


def _find_nested(node: _Node, text: str, findings: list[PatternFinding]) -> None:
    for child in node.children:
        if child.opaque or (child.kind == "repeat" and child.possessive):
            continue
        inner = _inner_repeats(child) if _is_unbounded(child) else []
        if not inner:
            _find_nested(child, text, findings)
            continue
        unbounded = [repeat for repeat in inner if repeat.max is None]
        worst = (unbounded or inner)[0]
        outer_text = text[child.start : child.end]
        inner_text = text[worst.start : worst.end]
        findings.append(
            PatternFinding(
                rule=RULE_NESTED,
                severity="high" if unbounded else "medium",
                offset=child.start,
                outer=outer_text,
                inner=inner_text,
                message=(
                    f"nested quantifier: {inner_text!r} repeats inside unbounded "
                    f"{outer_text!r}; untrusted input can trigger catastrophic "
                    "backtracking"
                ),
            )
        )


def _has_inline_verbose(pattern: str) -> bool:
    match = _INLINE_FLAGS.match(pattern)
    return match is not None and "x" in match.group(1)


def analyze_pattern(
    pattern: str | bytes, *, verbose: bool = False
) -> tuple[PatternFinding, ...]:
    """Return the findings for one regex ``pattern``, ordered by offset.

    ``verbose`` mirrors ``re.VERBOSE``.  A pattern that does not compile yields
    a single ``invalid_pattern`` finding.  Raises :class:`TypeError` when
    ``pattern`` is not ``str`` or ``bytes``.
    """
    if not isinstance(pattern, (str, bytes)):
        raise TypeError(f"pattern must be str or bytes, not {type(pattern).__name__}")
    try:
        re.compile(pattern, re.VERBOSE if verbose else 0)
    except re.error as exc:
        offset = exc.pos if exc.pos is not None else 0
        return (
            PatternFinding(
                rule=RULE_INVALID,
                severity="error",
                offset=offset,
                outer="",
                inner="",
                message=f"pattern does not compile: {exc.msg}",
            ),
        )
    text = pattern.decode("latin-1") if isinstance(pattern, bytes) else pattern
    tree = _Parser(text, verbose or _has_inline_verbose(text)).parse()
    findings: list[PatternFinding] = []
    _find_nested(_Node("seq", 0, len(text), [tree]), text, findings)
    return tuple(sorted(findings, key=lambda finding: finding.offset))


@dataclass
class _ReBindings:
    modules: set[str] = field(default_factory=set)
    functions: dict[str, str] = field(default_factory=dict)
    verbose: set[str] = field(default_factory=set)

    @classmethod
    def collect(cls, tree: ast.AST) -> _ReBindings:
        bindings = cls()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "re":
                        bindings.modules.add(alias.asname or "re")
            elif isinstance(node, ast.ImportFrom) and node.module == "re" and not node.level:
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name in _FLAGS_POSITION:
                        bindings.functions[local] = alias.name
                    elif alias.name in _VERBOSE_NAMES:
                        bindings.verbose.add(local)
        return bindings

    def function_of(self, call: ast.Call) -> str | None:
        func = call.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in self.modules
            and func.attr in _FLAGS_POSITION
        ):
            return func.attr
        if isinstance(func, ast.Name):
            return self.functions.get(func.id)
        return None

    def mentions_verbose(self, expr: ast.AST) -> bool:
        for node in ast.walk(expr):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in _VERBOSE_NAMES
                and isinstance(node.value, ast.Name)
                and node.value.id in self.modules
            ):
                return True
            if isinstance(node, ast.Name) and node.id in self.verbose:
                return True
        return False


def _argument(call: ast.Call, position: int, keyword: str) -> ast.expr | None:
    for item in call.keywords:
        if item.arg == keyword:
            return item.value
    if len(call.args) > position and not any(
        isinstance(arg, ast.Starred) for arg in call.args[: position + 1]
    ):
        return call.args[position]
    return None


def _scan(source: str, path: str) -> tuple[list[RegexFinding], int]:
    if not isinstance(source, str):
        raise TypeError(f"{path}: source must be str, not {type(source).__name__}")
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        detail = exc.msg if isinstance(exc, SyntaxError) else str(exc)
        raise ValueError(f"{path}: cannot parse Python source: {detail}") from exc
    bindings = _ReBindings.collect(tree)
    findings: list[RegexFinding] = []
    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = bindings.function_of(node)
        if function is None:
            continue
        literal = _argument(node, 0, "pattern")
        if not isinstance(literal, ast.Constant) or not isinstance(
            literal.value, (str, bytes)
        ):
            continue
        flags = _argument(node, _FLAGS_POSITION[function], "flags")
        verbose = flags is not None and bindings.mentions_verbose(flags)
        checked += 1
        pattern = literal.value
        shown = pattern.decode("latin-1") if isinstance(pattern, bytes) else pattern
        for item in analyze_pattern(pattern, verbose=verbose):
            findings.append(
                RegexFinding(
                    path=path,
                    line=node.lineno,
                    column=node.col_offset,
                    function=function,
                    pattern=shown,
                    rule=item.rule,
                    severity=item.severity,
                    offset=item.offset,
                    message=item.message,
                )
            )
    return findings, checked


def _sort_key(finding: RegexFinding) -> tuple[str, int, int, int, str]:
    return (finding.path, finding.line, finding.column, finding.offset, finding.rule)


def audit_source(source: str, path: str = "<string>") -> RegexAuditReport:
    """Audit the regex literals in one Python ``source`` text.

    Raises :class:`TypeError` for non-``str`` source and :class:`ValueError`
    when the source is not valid Python.
    """
    findings, checked = _scan(source, path)
    return RegexAuditReport(tuple(sorted(findings, key=_sort_key)), checked, 1)


def audit_sources(sources: Mapping[str, str]) -> RegexAuditReport:
    """Audit a ``path -> Python source`` mapping, in sorted path order."""
    findings: list[RegexFinding] = []
    checked = 0
    for path in sorted(sources):
        file_findings, file_checked = _scan(sources[path], path)
        findings.extend(file_findings)
        checked += file_checked
    return RegexAuditReport(tuple(sorted(findings, key=_sort_key)), checked, len(sources))


def render_markdown(report: RegexAuditReport) -> str:
    """Render ``report`` as a deterministic Markdown summary."""
    status = "pass" if report.passed else "fail"
    lines = [
        "# Regex backtracking audit",
        "",
        f"Graded status: **{status}** -- {len(report.findings)} finding(s) in "
        f"{report.patterns_checked} pattern(s) across {report.files_scanned} file(s).",
        "",
    ]
    if report.findings:
        lines += ["| Location | Call | Rule | Severity | Detail |", "| --- | --- | --- | --- | --- |"]
        for item in report.findings:
            detail = item.message.replace("|", "\\|")
            lines.append(
                f"| `{item.path}:{item.line}` | `re.{item.function}` | {item.rule} "
                f"| {item.severity} | {detail} |"
            )
        lines.append("")
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"
