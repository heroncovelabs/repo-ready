"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser for this grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override the
precedence.  Operators must be written in upper case.  Anything else --
lower-case or unknown operators, stray symbols, unbalanced parentheses, missing
operands -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license in an expression gets one of the :data:`DECISIONS`:

- ``deny`` if it is on the denylist, or is on no list at all (fail-closed);
- ``review`` if it is on the copyleft-review list, unless its ``WITH``
  exception is one of the policy's accepted exceptions, which makes it
  ``allow``;
- ``allow`` if it is on the allowlist.

``AND`` takes the strictest decision of its operands, ``OR`` the most lenient.
A component whose expression cannot be parsed is denied.  The gate passes only
when every component is allowed.  License and exception identifiers match
case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class And:
    left: Node
    right: Node


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node


Node = Union[License, And, Or]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        assert match is not None  # the pattern matches any non-space character
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"expected operator, got {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._peek() == "AND":
            self._index += 1
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            closing = self._next("')'")
            if closing != ")":
                raise LicenseExpressionError(f"expected ')', got {closing!r}")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception"), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators must be upper case")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(expression)).parse()


def _fold(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license identifiers."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    accepted_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review", "accepted_exceptions"):
            object.__setattr__(self, name, _fold(getattr(self, name)))


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _evaluate_license(node: License, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    key = node.identifier.casefold()
    if key in policy.deny:
        return "deny", (f"{node.identifier} is on the denylist",)
    if key in policy.copyleft_review:
        if node.exception is not None and node.exception.casefold() in policy.accepted_exceptions:
            return "allow", (f"{node.identifier} is allowed with {node.exception}",)
        return "review", (f"{node.identifier} requires copyleft review",)
    if key in policy.allow:
        return "allow", (f"{node.identifier} is on the allowlist",)
    return "deny", (f"{node.identifier} is not on the allowlist",)


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for a parsed expression and the reasons behind it."""
    if isinstance(node, License):
        return _evaluate_license(node, policy)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    if isinstance(node, And):
        decision = max(left[0], right[0], key=_RANK.__getitem__)
        return decision, tuple(
            reason for side in (left, right) if side[0] == decision for reason in side[1]
        )
    return min(left, right, key=lambda side: _RANK[side[0]])


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; an unparseable expression is denied (fail-closed)."""
    try:
        decision, reasons = evaluate_expression(parse_expression(component.license), policy)
    except LicenseExpressionError as error:
        decision, reasons = "deny", (f"invalid license expression: {error}",)
    return ComponentDecision(component.name, component.version, component.license, decision, reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
