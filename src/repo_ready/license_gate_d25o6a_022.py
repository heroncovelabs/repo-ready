"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | LICENSE ["WITH" EXCEPTION]

Operators are case-sensitive upper-case keywords.  Anything else that does
not fit the grammar (unknown operators such as ``XOR`` or ``/``, unbalanced
parentheses, dangling operators, empty input) raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` each.
A single license is decided as follows (identifiers match case-insensitively,
and a ``LICENSE WITH EXCEPTION`` pair listed verbatim in a policy list takes
precedence over its base license):

- ``deny`` if it is on the denylist;
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist;
- ``deny`` otherwise (unknown licenses fail closed).

``OR`` takes the most permissive decision among its options, ``AND`` the most
restrictive one.  A component whose expression is missing or malformed is
denied.  The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "Component",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most permissive to most restrictive.
_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.+:-]*)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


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
class Conjunction:
    """All operands apply (``AND``)."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Disjunction:
    """Any one operand may be chosen (``OR``)."""

    operands: tuple[Expression, ...]


Expression = Union[License, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._text!r}")
        self._pos += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')' in {self._text!r}")
            return expression
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license but found {token!r} in {self._text!r}")
        if self._peek() != "WITH":
            return License(token)
        self._pos += 1
        exception = self._next("an exception after WITH")
        if exception in ("(", ")") or exception in _OPERATORS:
            raise LicenseExpressionError(f"expected an exception but found {exception!r} in {self._text!r}")
        return License(token, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def _lookup(self, key: str) -> tuple[str, str] | None:
        normalized = key.casefold()
        if normalized in self.denylist:
            return DENY, f"{key} is denylisted"
        if normalized in self.copyleft_review:
            return REVIEW, f"{key} requires copyleft review"
        if normalized in self.allowlist:
            return ALLOW, f"{key} is allowlisted"
        return None

    def decide(self, license_: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license."""
        if license_.exception is not None:
            verdict = self._lookup(str(license_))
            if verdict is not None:
                return verdict
        verdict = self._lookup(license_.identifier)
        if verdict is not None:
            return verdict
        return DENY, f"{license_.identifier} is not covered by the policy"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return the ``(decision, reason)`` of a parsed expression under ``policy``."""
    if isinstance(expression, License):
        return policy.decide(expression)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Disjunction):
        return min(verdicts, key=lambda verdict: _DECISION_RANK[verdict[0]])
    return max(verdicts, key=lambda verdict: _DECISION_RANK[verdict[0]])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    license_expression: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    expression_text = component.license_expression
    if expression_text is None or not expression_text.strip():
        decision, reason = DENY, "no license declared"
    else:
        try:
            decision, reason = evaluate_expression(parse_expression(expression_text), policy)
        except LicenseExpressionError as error:
            decision, reason = DENY, f"malformed license expression: {error}"
    return ComponentDecision(component.name, expression_text, decision, reason)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
