"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

Operators are accepted in upper or lower case; license identifiers match
case-insensitively.  Anything else (an empty expression, unbalanced
parentheses, stray characters or an unknown operator such as ``XOR``) raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Every license term gets a decision: ``deny`` if denylisted, ``review`` if it
needs copyleft review, ``allow`` if allowlisted, and ``deny`` otherwise, so
unknown licenses fail closed.  A term with an exception
(``GPL-2.0-only WITH Classpath-exception-2.0``) is first looked up in full,
then by its base license.  ``AND`` takes the strictest decision of its
operands and ``OR`` the most lenient one.  A component whose expression does
not parse is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)
"""Decisions ordered from most lenient to strictest."""

_OPERATORS = {"AND", "OR", "WITH"}
_OPERATORS_LOWER = {"and", "or", "with"}
_TOKEN_RE = re.compile(
    r"(?P<space>\s+)|(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<other>.)"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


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
    """Conjunction: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(
            f"({operand})" if isinstance(operand, Or) else str(operand) for operand in self.operands
        )


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Expression = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        kind, token = match.lastgroup, match.group()
        if kind == "space":
            continue
        if kind == "other":
            raise LicenseExpressionError(
                f"unexpected character {token!r} at position {match.start()}"
            )
        if token in _OPERATORS_LOWER:
            token = token.upper()
        tokens.append(token)
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception"), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _casefold_all(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX ids or ``"<id> WITH <exception>"`` terms."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, _casefold_all(getattr(self, name)))

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(license_)]
        if license_.exception is not None:
            keys.append(license_.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.deny:
                return DENY, f"{license_} is denylisted"
            if folded in self.copyleft_review:
                return REVIEW, f"{license_} requires copyleft review"
            if folded in self.allow:
                return ALLOW, f"{license_} is allowlisted"
        return DENY, f"{license_} is not allowlisted"


def _rank(result: tuple[str, tuple[str, ...]]) -> int:
    return DECISIONS.index(result[0])


def evaluate(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons behind it."""
    if isinstance(expression, License):
        decision, reason = policy.decide(expression)
        return decision, (reason,)
    results = [evaluate(operand, policy) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(results, key=_rank)
    decision = max(results, key=_rank)[0]
    reasons = tuple(reason for result in results for reason in result[1])
    return decision, reasons


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component and the license terms behind it."""

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory, in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The strictest component decision; ``allow`` for an empty inventory."""
        return max(
            (item.decision for item in self.decisions),
            key=DECISIONS.index,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied."""
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(
            component.name, component.license, DENY, (f"invalid license expression: {error}",)
        )
    decision, reasons = evaluate(expression, policy)
    return ComponentDecision(component.name, component.license, decision, reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component against ``policy`` in inventory order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
