"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser for this
grammar, where ``WITH`` binds tighter than ``AND``, which binds tighter than
``OR``::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license_id ("WITH" exception_id)? | "(" expression ")"

Operators must be upper case, as in the SPDX specification.  Malformed input,
including unknown or lower-case operators, raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each :class:`Component` against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` if it is on the denylist;
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist;
- ``deny`` otherwise, so unknown licenses fail closed.

A term ``X WITH Y`` is looked up as the whole term first and then as ``X``, so
a policy can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while plain
``GPL-2.0-only`` still needs review.  ``OR`` takes the most favourable
decision of its operands and ``AND`` the least favourable one.  A component
whose expression is malformed is denied.  Identifiers match
case-insensitively.  The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+\+?)|(?P<bad>\S)")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier with an optional ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply (conjunctive licensing)."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen (disjunctive licensing)."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start()}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced closing parenthesis")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._parse_or()
            if self._next() != ")":
                raise LicenseExpressionError("expected closing parenthesis")
            return expression
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._index += 1
        exception = self._identifier(self._next(), "exception identifier")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(name.strip().casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; the denylist wins over the review list and the allowlist."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.license_id]
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.deny:
                return "deny", f"{candidate} is on the denylist"
            if key in self.copyleft_review:
                return "review", f"{candidate} requires copyleft review"
            if key in self.allow:
                return "allow", f"{candidate} is on the allowlist"
        return "deny", f"{term} is not on the allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return min(results, key=lambda result: _RANK[result[0]])
    return max(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory, in input order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component; malformed expressions are denied (fail closed)."""
    decisions = []
    for component in components:
        try:
            decision, reason = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            decision, reason = "deny", f"malformed license expression: {error}"
        decisions.append(ComponentDecision(component.name, component.license, decision, reason))
    return GateReport(tuple(decisions))
