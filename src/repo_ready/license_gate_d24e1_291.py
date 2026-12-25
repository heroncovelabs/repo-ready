"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Operators are case-sensitive, as in the SPDX specification.  Any malformed
input -- an empty expression, an unbalanced parenthesis, a dangling operator,
an invalid character or an unknown operator such as ``XOR`` or ``and`` --
raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` each.
Decisions are ordered as in :data:`DECISIONS`.  A single license is:

- ``deny`` when it is on the denylist or on no list at all (fail-closed);
- ``review`` when it is on the copyleft-review list, unless its ``WITH``
  exception is an allowed exception, which makes it ``allow``;
- ``allow`` when it is on the allowlist, unless it carries a ``WITH``
  exception that is not allowed, which needs ``review``.

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one.  A component whose expression cannot be parsed is
denied.  License and exception identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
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

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.:\-]*\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """Both operands apply."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrExpression:
    """Either operand may be chosen."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    end = len(text.rstrip())
    while position < end:
        # Always matches: some non-whitespace character remains before ``end``.
        match = _TOKEN_RE.match(text, position)
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"invalid character {match.group('bad')!r} at offset {match.start('bad')}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(self._unexpected(token))
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    @staticmethod
    def _unexpected(token: str) -> str:
        if token in _OPERATORS or token in "()":
            return f"unexpected {token!r}"
        return f"unknown operator {token!r}"

    def _expression(self) -> Expression:
        expression = self._and_expression()
        while self._peek() == "OR":
            self._advance()
            expression = OrExpression(expression, self._and_expression())
        return expression

    def _and_expression(self) -> Expression:
        expression = self._term()
        while self._peek() == "AND":
            self._advance()
            expression = AndExpression(expression, self._term())
        return expression

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self._advance()
            return expression
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        return LicenseTerm(license_id, self._identifier(self._advance(), "exception identifier"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in "()":
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers grouped by how the gate treats them."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
        allowed_exceptions: Iterable[str] = (),
    ) -> LicensePolicy:
        """Build a policy, normalising identifiers for case-insensitive matching."""
        return cls(
            allowed=frozenset(item.casefold() for item in allowed),
            denied=frozenset(item.casefold() for item in denied),
            copyleft_review=frozenset(item.casefold() for item in copyleft_review),
            allowed_exceptions=frozenset(item.casefold() for item in allowed_exceptions),
        )


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> str:
    license_id = term.license_id.casefold()
    exception_allowed = term.exception is not None and term.exception.casefold() in policy.allowed_exceptions
    if license_id in policy.denied:
        return "deny"
    if license_id in policy.copyleft_review:
        return "allow" if exception_allowed else "review"
    if license_id in policy.allowed:
        return "allow" if term.exception is None or exception_allowed else "review"
    return "deny"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> str:
    """Return the policy decision (one of :data:`DECISIONS`) for *expression*."""
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    pick = max if isinstance(expression, AndExpression) else min
    return pick(left, right, key=_DECISION_RANK.__getitem__)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict on one component."""

    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The most restrictive component decision, ``allow`` when empty."""
        return max((item.decision for item in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.decision == "allow"


_REASONS: dict[str, str] = {
    "allow": "license expression satisfies the allowlist",
    "review": "license expression requires copyleft review",
    "deny": "license expression is denied or not on the allowlist",
}


def _decide(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        decision, reason = "deny", f"malformed license expression: {error}"
    else:
        decision = evaluate_expression(expression, policy)
        reason = _REASONS[decision]
    return ComponentDecision(component.name, component.version, component.license, decision, reason)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component against *policy*, preserving input order."""
    return GateReport(tuple(_decide(component, policy) for component in components))
