"""Evaluate SPDX license expressions and gate a dependency inventory on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an AST with a recursive-descent parser following the SPDX
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators are case-sensitive upper-case words.  Anything that does not fit
the grammar -- unbalanced parentheses, a dangling operator, two adjacent
licenses, an unknown operator such as ``XOR`` or ``&`` -- raises
:class:`LicenseExpressionError`; the parser never guesses.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list of license ids (matched case-insensitively).  An entry may also name a
license with its exception (``"GPL-2.0-only WITH Classpath-exception-2.0"``),
which takes precedence over the bare license id.  Each license term is ruled:

- ``deny`` when denylisted (the denylist wins over the other lists),
- ``review`` when on the copyleft-review list,
- ``allow`` when allowlisted,
- ``deny`` otherwise, because an unlisted license is never assumed safe.

``OR`` lets the consumer pick the best ruling of its operands and ``AND``
imposes the worst, ordered ``allow < review < deny``.

:func:`evaluate_inventory` applies a policy to component records (mappings
with ``name``, optional ``version`` and a ``license`` expression) and returns
a :class:`GateReport` with one :class:`ComponentDecision` per component.  A
component with a missing or malformed expression is denied (fail-closed).
The report status is ``fail`` if any component is denied, ``review`` if any
needs copyleft review, and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
VERDICT_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """``left AND right``: every operand applies."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Disjunction:
    """``left OR right``: the consumer may choose either operand."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = LicenseTerm | Conjunction | Disjunction


def tokenize(expression: str) -> list[str]:
    """Split ``expression`` into parentheses and words, rejecting stray symbols."""
    tokens: list[str] = []
    position = 0
    text = expression.rstrip()
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        assert match is not None  # the ``bad`` branch matches any non-space text
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unknown operator or symbol {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')' in expression")
            if token in OPERATORS or token == "(":
                raise LicenseExpressionError(f"unexpected {token!r}, expected AND or OR")
            raise LicenseExpressionError(f"unknown operator {token!r}, expected AND, OR or WITH")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            node = Disjunction(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._index += 1
            node = Conjunction(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        grouped = self._peek() == "("
        node = self._primary()
        if self._peek() == "WITH":
            self._index += 1
            if grouped:
                raise LicenseExpressionError("WITH must follow a single license id, not a group")
            node = LicenseTerm(node.license_id, self._identifier("exception id"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            self._index += 1
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')' to close group")
            return node
        return LicenseTerm(self._identifier("license id"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(tokenize(expression)).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License ids to allow, deny or route to copyleft review (case-insensitive)."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def rule(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the ``(verdict, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY, f"{term}: denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term}: copyleft, needs review"
            if key in self.allowlist:
                return ALLOW, f"{term}: allowlisted"
        return DENY, f"{term}: not on the allowlist"


def evaluate(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the verdict for a parsed expression and the reasons behind it."""
    if isinstance(node, LicenseTerm):
        verdict, reason = policy.rule(node)
        return verdict, (reason,)
    left = evaluate(node.left, policy)
    right = evaluate(node.right, policy)
    if isinstance(node, Disjunction):
        return min(left, right, key=lambda outcome: VERDICT_RANK[outcome[0]])
    verdict = max(left[0], right[0], key=VERDICT_RANK.__getitem__)
    return verdict, left[1] + right[1]


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Parse and evaluate ``expression`` against ``policy``, returning the verdict."""
    return evaluate(parse_expression(expression), policy)[0]


@dataclass(frozen=True)
class ComponentDecision:
    """The policy verdict for one inventory component and the reasons behind it."""

    name: str
    version: str
    expression: str
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory and the overall gate status."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        verdicts = {decision.verdict for decision in self.decisions}
        if DENY in verdicts:
            return "fail"
        if REVIEW in verdicts:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.verdict == verdict)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide a single component record, denying missing or malformed expressions."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, ("missing license expression",))
    try:
        verdict, reasons = evaluate(parse_expression(expression), policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, (f"invalid license expression: {error}",))
    return ComponentDecision(name, version, expression, verdict, reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory, sorted by name and version."""
    decisions = sorted(
        (evaluate_component(component, policy) for component in components),
        key=lambda decision: (decision.name, decision.version),
    )
    return GateReport(tuple(decisions))
