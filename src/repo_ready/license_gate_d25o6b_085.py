"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser with the
SPDX precedence ``WITH`` > ``AND`` > ``OR``; parentheses may be nested freely::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception_id)?   # only after a license id
    primary   := license_id | "(" or_expr ")"

Operators are case-sensitive.  Anything the grammar does not accept (stray
characters, unbalanced parentheses, a dangling operator, an unknown operator
such as ``XOR`` or a lowercase ``and``) raises :class:`LicenseExpressionError`
so callers fail closed.  License and exception identifiers match
case-insensitively.

:func:`satisfies` tells whether an expression can be honoured using only a set
of accepted licenses.  :func:`evaluate_inventory` runs every component of an
inventory through a :class:`LicensePolicy` and returns a :class:`GateReport`
with one :class:`ComponentDecision` per component.  Each license term is
decided as follows, the first matching rule winning:

1. on the denylist: ``deny``;
2. on the copyleft-review list: ``review``;
3. on the allowlist: ``allow``;
4. otherwise: ``deny`` (not on the allowlist).

A ``X WITH Y`` term is first looked up as a whole, so policies can single out
an exception; if no list names it, the base license ``X`` is decided instead.
``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient.  A component with a missing or malformed expression is denied.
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
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "OrExpression",
    "WithException",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"[()]|[A-Za-z0-9.+:\-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


@dataclass(frozen=True)
class License:
    identifier: str

    def __str__(self) -> str:
        return self.identifier


@dataclass(frozen=True)
class WithException:
    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrExpression:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[License, WithException, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(f"invalid character {text[position]!r} at position {position}")
        tokens.append(match.group(0))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._peek() is not None:
            self._unexpected()
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _unexpected(self) -> None:
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        raise LicenseExpressionError(f"unknown operator {token!r}")

    def _parse_or(self) -> Expression:
        node = self._parse_and()
        while self._peek() == "OR":
            self._advance()
            node = OrExpression(node, self._parse_and())
        return node

    def _parse_and(self) -> Expression:
        node = self._parse_with()
        while self._peek() == "AND":
            self._advance()
            node = AndExpression(node, self._parse_with())
        return node

    def _parse_with(self) -> Expression:
        parenthesized = self._peek() == "("
        node = self._parse_primary()
        if self._peek() != "WITH":
            return node
        self._advance()
        if parenthesized or not isinstance(node, License):
            raise LicenseExpressionError("WITH must follow a license identifier")
        return WithException(node, self._expect_identifier("exception identifier"))

    def _parse_primary(self) -> Expression:
        if self._peek() == "(":
            self._advance()
            node = self._parse_or()
            if self._peek() is None:
                raise LicenseExpressionError("missing ')'")
            if self._peek() != ")":
                self._unexpected()
            self._advance()
            return node
        return License(self._expect_identifier("license identifier"))

    def _expect_identifier(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, got end of expression")
        if token in _OPERATORS or token in "()":
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return self._advance()


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


def _as_expression(expression: str | Expression) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def _key(term: str | License | WithException) -> str:
    return str(term).casefold()


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be honoured using only ``accepted`` licenses.

    A ``X WITH Y`` term is accepted when either the whole term or ``X`` is.
    """
    accepted_keys = {_key(item) for item in accepted}

    def check(node: Expression) -> bool:
        if isinstance(node, License):
            return _key(node) in accepted_keys
        if isinstance(node, WithException):
            return _key(node) in accepted_keys or _key(node.license) in accepted_keys
        if isinstance(node, AndExpression):
            return check(node.left) and check(node.right)
        return check(node.left) or check(node.right)

    return check(_as_expression(expression))


@dataclass(frozen=True)
class LicensePolicy:
    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_key(item) for item in getattr(self, name)))

    def _lookup(self, term: License | WithException) -> tuple[str, str] | None:
        key = _key(term)
        if key in self.deny:
            return DENY, f"{term} is on the denylist"
        if key in self.copyleft_review:
            return REVIEW, f"{term} requires copyleft review"
        if key in self.allow:
            return ALLOW, f"{term} is on the allowlist"
        return None

    def decide_term(self, term: License | WithException) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        found = self._lookup(term)
        if found is None and isinstance(term, WithException):
            found = self._lookup(term.license)
        return found or (DENY, f"{term} is not on the allowlist")

    def decide(self, expression: str | Expression) -> tuple[str, tuple[str, ...]]:
        """Return ``(decision, reasons)`` for a whole expression."""
        node = _as_expression(expression)
        if isinstance(node, (License, WithException)):
            decision, reason = self.decide_term(node)
            return decision, (reason,)
        left, right = self.decide(node.left), self.decide(node.right)
        rank_left, rank_right = _DECISION_RANK[left[0]], _DECISION_RANK[right[0]]
        if isinstance(node, AndExpression):
            if rank_left == rank_right:
                return left[0], left[1] + right[1]
            return left if rank_left > rank_right else right
        return left if rank_left <= rank_right else right


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The strictest component decision, or ``allow`` for an empty inventory."""
        return max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component against ``policy``."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name", ""))
        expression = str(component.get("license") or "").strip()
        if not expression:
            decisions.append(ComponentDecision(name, expression, DENY, ("no license declared",)))
            continue
        try:
            decision, reasons = policy.decide(expression)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))
