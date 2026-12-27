"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``, parentheses group)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]

Operators are the upper-case keywords ``AND``, ``OR`` and ``WITH``.  Anything
else in operator position (``XOR``, ``and``, ``&``, ``/`` ...), unbalanced
parentheses, dangling operators or an empty expression raise
:class:`LicenseExpressionError`; the parser never guesses.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Each license term gets one :data:`DECISIONS` value:

- ``deny`` when the term (with or without its exception) is denylisted, or
  when it is on no list at all (fail-closed);
- ``allow`` when the exact ``license WITH exception`` form is allowlisted;
- ``review`` when the base license is on the copyleft-review list;
- ``allow`` when the base license is allowlisted.

Expressions follow SPDX semantics: ``OR`` lets the consumer pick the best
option and ``AND`` imposes the worst one, ordered ``allow < review < deny``.
:func:`evaluate_inventory` applies the policy to every component and returns
a :class:`GateReport`; a component whose expression is missing or malformed
is denied rather than skipped.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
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
DECISIONS = (ALLOW, REVIEW, DENY)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.:\-]*\+?)")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally carrying a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """``AND`` of two or more operands: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """``OR`` of two or more operands: the consumer picks one."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = Union[License, Conjunction, Disjunction]


def _render_operand(operand: Expression) -> str:
    return str(operand) if isinstance(operand, License) else f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        token = match.group("paren") or match.group("word")
        if token:
            tokens.append(token)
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

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        token = self._peek()
        if token is None:
            return expression
        if token == ")":
            raise LicenseExpressionError("unbalanced ')' in license expression")
        if token in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {token!r}")
        raise LicenseExpressionError(f"unknown operator {token!r}")

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')' to close '('")
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception after WITH"), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in "()" or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected a {kind} identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers.

    Entries may be bare licenses (``MIT``) or exact exception pairings
    (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        full = str(term).casefold()
        base = term.identifier.casefold()
        if full in self.deny or base in self.deny:
            return DENY, f"{term}: denylisted"
        if term.exception is not None and full in self.allow:
            return ALLOW, f"{term}: allowlisted"
        if base in self.copyleft_review:
            return REVIEW, f"{term}: copyleft, needs review"
        if base in self.allow:
            return ALLOW, f"{term}: allowlisted"
        return DENY, f"{term}: not on allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return the ``(decision, reason)`` of an expression under ``policy``."""
    if isinstance(expression, License):
        return policy.decide(expression)
    results = [evaluate_expression(op, policy) for op in expression.operands]
    rank = DECISIONS.index
    if isinstance(expression, Disjunction):
        return min(results, key=lambda result: rank(result[0]))
    worst = max(rank(decision) for decision, _ in results)
    reasons = [reason for decision, reason in results if rank(decision) == worst]
    return DECISIONS[worst], "; ".join(reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        if not self.decisions:
            return ALLOW
        return max((item.decision for item in self.decisions), key=DECISIONS.index)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return self.status == ALLOW


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) under ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        raw = component.get("license")
        expression = raw if isinstance(raw, str) else ""
        try:
            decision, reason = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reason = DENY, f"invalid license expression: {error}"
        decisions.append(ComponentDecision(name, version, expression, decision, reason))
    return GateReport(tuple(decisions))
