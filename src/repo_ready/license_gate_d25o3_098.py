"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expression ")" | license_id

Operators are case-sensitive, as the SPDX specification requires; anything
else in operator position (``and``, ``XOR``, ``&``, ``/`` ...) is rejected.
Malformed input always raises :class:`LicenseExpressionError` (fail-closed).

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  Each license term resolves to one of :data:`DECISIONS`:

- ``deny``: the license (or the exact ``id WITH exception`` term) is on the
  denylist, or it is on no list at all (unknown licenses fail closed);
- ``review``: the license is copyleft and needs human review, unless it is
  used with an exception listed in ``LicensePolicy.permitted_exceptions``;
- ``allow``: the license (or the exact ``WITH`` term) is on the allowlist.

``AND`` takes the most restrictive operand decision and ``OR`` the least
restrictive one.  Identifiers match case-insensitively; a trailing ``+`` is
part of the identifier, so ``GPL-2.0+`` must be listed as such.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_GATE_STATUS: dict[str, str] = {"allow": "pass", "review": "review", "deny": "fail"}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])"
    r"|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)"
    r"|(?P<bad>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand license applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand, And) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand license may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_render(operand, Or) for operand in self.operands)


Node = Union[License, And, Or]


def _render(node: Node, parent: type) -> str:
    # Only an OR nested inside an AND needs parentheses to keep its meaning.
    if isinstance(node, Or) and parent is And:
        return f"({node})"
    return str(node)


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "id"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    stripped_end = len(expression.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(expression, position)
        assert match is not None  # the pattern always matches a non-space char
        start = match.start(match.lastgroup)
        text = match.group(match.lastgroup)
        if match.lastgroup == "bad":
            raise LicenseExpressionError(f"unexpected character {text!r}", expression, start)
        if match.lastgroup == "paren":
            tokens.append(_Token(text, text, start))
        elif text in _OPERATORS:
            tokens.append(_Token("operator", text, start))
        else:
            tokens.append(_Token("id", text, start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise self._error("empty expression", 0)
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise self._error(f"unknown operator {token.value!r}", token.position)
            raise self._error(f"unexpected {token.value!r}", token.position)
        return node

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_with()]
        while self._accept_operator("AND"):
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._accept_operator("WITH"):
            if not isinstance(node, License):
                raise self._error("WITH must follow a single license identifier", self._previous_position())
            exception = self._expect_id("exception identifier")
            node = License(node.identifier, exception)
        return node

    def _parse_primary(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise self._error("expected ')'", self._current_position())
            self._index += 1
            return node
        return License(self._expect_id("license identifier"))

    def _expect_id(self, what: str) -> str:
        token = self._peek()
        if token is None or token.kind != "id":
            found = "end of expression" if token is None else repr(token.value)
            raise self._error(f"expected {what}, found {found}", self._current_position())
        self._index += 1
        return token.value

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _current_position(self) -> int:
        token = self._peek()
        return len(self._expression) if token is None else token.position

    def _previous_position(self) -> int:
        return self._tokens[self._index - 1].position

    def _error(self, message: str, position: int) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, position)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a :data:`Node` tree."""
    return _Parser(expression).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries may be identifiers or exact ``id WITH exc`` terms."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    permitted_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "permitted_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the reasons that led to it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate_license(node: License, policy: LicensePolicy) -> Evaluation:
    term = str(node).casefold()
    identifier = node.identifier.casefold()
    if term in policy.deny or identifier in policy.deny:
        return Evaluation("deny", (f"{node}: denylisted",))
    if term in policy.allow:
        return Evaluation("allow", (f"{node}: allowlisted",))
    if identifier in policy.copyleft_review:
        if node.exception is not None and node.exception.casefold() in policy.permitted_exceptions:
            return Evaluation("allow", (f"{node}: copyleft with permitted exception",))
        return Evaluation("review", (f"{node}: copyleft, requires review",))
    if identifier in policy.allow:
        return Evaluation("allow", (f"{node}: allowlisted",))
    return Evaluation("deny", (f"{node}: not on any policy list",))


def evaluate_expression(node: Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate a parsed expression: ``AND`` is the worst, ``OR`` the best operand."""
    if isinstance(node, License):
        return _evaluate_license(node, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        # min() keeps the first of equally good options, so the order is stable.
        return min(results, key=lambda result: _RANK[result.decision])
    worst = max(results, key=lambda result: _RANK[result.decision])
    reasons = tuple(reason for result in results for reason in result.reasons)
    return Evaluation(worst.decision, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if anything is denied, ``review`` if anything needs review, else ``pass``."""
        worst = max((item.decision for item in self.decisions), key=_RANK.__getitem__, default="allow")
        return _GATE_STATUS[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    if not expression.strip():
        return ComponentDecision(name, expression, "deny", ("missing license expression",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", (f"invalid SPDX expression: {error}",))
    result = evaluate_expression(node, policy)
    return ComponentDecision(name, expression, result.decision, result.reasons)


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Evaluate ``{"name": ..., "license": ...}`` components against ``policy``.

    Missing or malformed license expressions are denied rather than raised so
    that one bad entry still yields a complete report.
    """
    decisions = tuple(
        _decide_component(str(component.get("name", "")), str(component.get("license") or ""), policy)
        for component in components
    )
    return GateReport(decisions)
