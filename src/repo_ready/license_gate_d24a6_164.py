"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser for the
grammar::

    or_expr    := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := license_id | "(" or_expr ")"

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are matched case-sensitively in either all upper or all lower case,
as SPDX recommends; anything else that is not a valid expression (unbalanced
parentheses, dangling or unknown operators, stray characters) raises
:class:`LicenseExpressionError`.

:class:`LicensePolicy` classifies each license term as ``allow``, ``review``
(copyleft needing legal review) or ``deny``.  The denylist wins over every
other list, and a term in none of the lists is denied, so the gate fails
closed.  A term with an exception is looked up as ``"<id> WITH <exception>"``
first and falls back to the bare license id.  ``OR`` lets the consumer pick
the best option and ``AND`` imposes the worst one.

:func:`evaluate_inventory` applies a policy to a component inventory and
returns one :class:`ComponentDecision` per component; a missing or malformed
license expression is recorded as ``deny`` instead of being skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Union

__all__ = [
    "And",
    "ComponentDecision",
    "Decision",
    "GateResult",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


class Decision(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _RANK[self]


_RANK = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


@dataclass(frozen=True)
class License:
    """A single license term, optionally carrying a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: Expression
    right: Expression


@dataclass(frozen=True)
class Or:
    left: Expression
    right: Expression


Expression = Union[License, And, Or]

_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-+:]+)|(?P<bad>\S))")


def _tokenize(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        token = match.group("paren") or match.group("word")
        if token is not None:
            tokens.append(token.upper() if token in ("and", "or", "with") else token)
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _identifier(self, kind: str) -> str:
        token = self._next(kind)
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _or_expr(self) -> Expression:
        expression = self._and_expr()
        while self._peek() == "OR":
            self._pos += 1
            expression = Or(expression, self._and_expr())
        return expression

    def _and_expr(self) -> Expression:
        expression = self._with_expr()
        while self._peek() == "AND":
            self._pos += 1
            expression = And(expression, self._with_expr())
        return expression

    def _with_expr(self) -> Expression:
        if self._peek() == "(":
            self._pos += 1
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a license identifier")
            return expression
        identifier = self._identifier("license identifier")
        if self._peek() == "WITH":
            self._pos += 1
            return License(identifier, self._identifier("exception identifier"))
        return License(identifier)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets, matched case-insensitively."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def _lookup(self, key: str) -> Decision | None:
        if key in self.denylist:
            return Decision.DENY
        if key in self.copyleft_review:
            return Decision.REVIEW
        if key in self.allowlist:
            return Decision.ALLOW
        return None

    def classify(self, term: License) -> Decision:
        decision = self._lookup(str(term).casefold())
        if decision is None and term.exception is not None:
            decision = self._lookup(term.identifier.casefold())
        return Decision.DENY if decision is None else decision


def _evaluate(expression: Expression, policy: LicensePolicy) -> tuple[Decision, tuple[License, ...]]:
    """Return the decision and the license terms that determined it."""
    if isinstance(expression, License):
        return policy.classify(expression), (expression,)
    left = _evaluate(expression.left, policy)
    right = _evaluate(expression.right, policy)
    if isinstance(expression, Or):
        return min(left, right, key=lambda result: result[0].rank)
    worst = max(left[0], right[0], key=lambda decision: decision.rank)
    terms = tuple(term for decision, part in (left, right) if decision is worst for term in part)
    return worst, terms


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> Decision:
    """Evaluate an SPDX expression (text or parsed) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    return _evaluate(expression, policy)[0]


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: Decision
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed without review."""
        return all(item.decision is Decision.ALLOW for item in self.decisions)

    def by_decision(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision is decision)


_REASONS = {
    Decision.ALLOW: "allowed: {}",
    Decision.REVIEW: "copyleft review required: {}",
    Decision.DENY: "denied or not allowlisted: {}",
}


def _decide(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, "", Decision.DENY, "missing license expression")
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, Decision.DENY, f"malformed expression: {error}")
    decision, terms = _evaluate(parsed, policy)
    reason = _REASONS[decision].format(", ".join(str(term) for term in terms))
    return ComponentDecision(name, expression, decision, reason)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateResult:
    """Evaluate each ``{"name": ..., "license": ...}`` component against ``policy``."""
    return GateResult(tuple(_decide(component, policy) for component in components))
