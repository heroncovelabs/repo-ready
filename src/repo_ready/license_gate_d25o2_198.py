"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license ["WITH" exception] | "(" expression ")"

``AND`` binds tighter than ``OR``, parentheses group and ``WITH`` attaches an
exception to a single license identifier.  Operators are accepted in all upper
or all lower case; identifiers match case-insensitively.  Anything else -- an
unknown operator such as ``XOR``, a dangling operator, unbalanced parentheses,
an illegal character -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory.  Each license term is decided on its own:

- a license on the denylist is ``deny``;
- an exception not on the policy's ``allowed_exceptions`` is ``deny``;
- a copyleft license is ``review``, unless it carries an allowed exception;
- a license on the allowlist is ``allow``;
- anything else is ``deny`` (fail closed).

``OR`` lets the consumer pick the least restrictive operand and ``AND``
imposes the most restrictive one, ordered ``allow < review < deny``.  A
component whose license is missing or malformed is denied, never skipped.
The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "decide_expression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-+:]+)")
_IDENT_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_OPERATOR_LIKE_RE = re.compile(r"[A-Za-z]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier with an optional ``WITH`` exception."""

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

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(f"illegal character {text[pos]!r} at position {pos}")
        token = match.group("paren") or match.group("word")
        if token.upper() in _OPERATORS and token not in (token.upper(), token.lower()):
            raise LicenseExpressionError(f"operator {token!r} must be all upper or all lower case")
        tokens.append(token.upper() if token.upper() in _OPERATORS else token)
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expr = self._expression()
        trailing = self._peek()
        if trailing is not None:
            raise self._unexpected(trailing)
        return expr

    @staticmethod
    def _unexpected(token: str) -> LicenseExpressionError:
        if _OPERATOR_LIKE_RE.fullmatch(token) and token.isupper():
            return LicenseExpressionError(f"unknown operator {token!r}")
        return LicenseExpressionError(f"unexpected token {token!r}")

    def _expression(self) -> Expression:
        expr = self._and_expr()
        while self._peek() == "OR":
            self._advance()
            expr = Or(expr, self._and_expr())
        return expr

    def _and_expr(self) -> Expression:
        expr = self._with_expr()
        while self._peek() == "AND":
            self._advance()
            expr = And(expr, self._with_expr())
        return expr

    def _with_expr(self) -> Expression:
        if self._peek() == "(":
            self._advance()
            expr = self._expression()
            closing = self._peek()
            if closing is None:
                raise LicenseExpressionError("missing ')'")
            if closing != ")":
                raise self._unexpected(closing)
            self._advance()
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a license identifier")
            return expr
        identifier = self._identifier("license identifier")
        if self._peek() == "WITH":
            self._advance()
            return License(identifier, self._identifier("exception identifier"))
        return License(identifier)

    def _identifier(self, what: str) -> str:
        token = self._advance()
        if token in _OPERATORS or not _IDENT_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(expr: Expression | str, accept: Callable[[License], bool]) -> bool:
    """Return whether ``expr`` is satisfiable given which licenses ``accept`` allows."""
    if isinstance(expr, str):
        expr = parse_expression(expr)
    if isinstance(expr, License):
        return accept(expr)
    if isinstance(expr, And):
        return evaluate_expression(expr.left, accept) and evaluate_expression(expr.right, accept)
    return evaluate_expression(expr.left, accept) or evaluate_expression(expr.right, accept)


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets; matching ignores case."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft", "allowed_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide_license(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        key = term.identifier.casefold()
        if key in self.deny:
            return DENY, f"{term.identifier} is on the denylist"
        if term.exception is not None and term.exception.casefold() not in self.allowed_exceptions:
            return DENY, f"exception {term.exception} is not allowed"
        if key in self.copyleft:
            if term.exception is not None:
                return ALLOW, f"{term} is copyleft with an allowed exception"
            return REVIEW, f"{term.identifier} is copyleft and needs review"
        if key in self.allow:
            return ALLOW, f"{term} is on the allowlist"
        return DENY, f"{term.identifier} is not on the allowlist"


def decide_expression(expr: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Combine term decisions: ``OR`` takes the least, ``AND`` the most restrictive."""
    if isinstance(expr, License):
        return policy.decide_license(expr)
    left = decide_expression(expr.left, policy)
    right = decide_expression(expr.right, policy)
    pick = min if isinstance(expr, Or) else max
    return pick(left, right, key=lambda decision: _RANK[decision[0]])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component (``name``, optional ``version``, ``license``)."""
    decisions = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        version = component.get("version")
        version = None if version is None else str(version)
        raw = component.get("license")
        expression = raw if isinstance(raw, str) else ""
        try:
            decision, reason = decide_expression(parse_expression(raw), policy)
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        decisions.append(ComponentDecision(name, version, expression, decision, reason))
    return GateReport(tuple(decisions))
