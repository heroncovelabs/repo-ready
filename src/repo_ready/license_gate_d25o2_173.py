"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Expressions are parsed by a small recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter than
``OR``). Anything the parser does not understand raises
:class:`LicenseExpressionError`; the policy gate treats such components as
denied, so the gate fails closed.

Only the Python standard library is used and no network access is performed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Callable, Iterable

__all__ = [
    "And",
    "Component",
    "ComponentDecision",
    "Decision",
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

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64
MAX_ALTERNATIVES = 256

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+))")
_OPERATORS = frozenset({"AND", "OR", "WITH"})


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class And:
    """Conjunction: every operand must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    stripped_end = len(expression.rstrip())
    while pos < stripped_end:
        match = _TOKEN_RE.match(expression, pos)
        if match is None or match.end() == pos:
            offending = expression[pos:].lstrip()[:1]
            raise LicenseExpressionError(f"unexpected character {offending!r} at offset {pos}")
        tokens.append(match.group("paren") or match.group("word"))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" exception_id)?
        primary   := "(" or_expr ")" | license_id
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced closing parenthesis")
            raise LicenseExpressionError(f"unknown operator {token!r} (expected AND, OR or WITH)")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() != "WITH":
            return node
        self._pos += 1
        if not isinstance(node, License) or node.exception is not None:
            raise LicenseExpressionError("WITH must follow a single license identifier")
        exception = self._identifier(self._next("an exception identifier"))
        return License(node.identifier, exception)

    def _primary(self) -> Node:
        token = self._next("a license identifier or '('")
        if token != "(":
            return License(self._identifier(token))
        self._depth += 1
        if self._depth > MAX_NESTING_DEPTH:
            raise LicenseExpressionError("parentheses nested too deeply")
        node = self._or_expr()
        if self._next("')'") != ")":
            raise LicenseExpressionError("missing closing parenthesis")
        self._depth -= 1
        return node

    @staticmethod
    def _identifier(token: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected an identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operators must be upper-case, got {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST of License/And/Or nodes."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError("license expression is too long")
    return _Parser(_tokenize(expression)).parse()


def evaluate_expression(expression: str | Node, accepted: Callable[[License], bool]) -> bool:
    """Return True if the expression can be satisfied using only accepted licenses."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return accepted(node)
    if isinstance(node, And):
        return all(evaluate_expression(child, accepted) for child in node.operands)
    return any(evaluate_expression(child, accepted) for child in node.operands)


def _alternatives(node: Node) -> list[tuple[License, ...]]:
    """Expand the AST into the license combinations a consumer may choose from."""
    if isinstance(node, License):
        return [(node,)]
    if isinstance(node, Or):
        options = [option for child in node.operands for option in _alternatives(child)]
        _check_alternatives(len(options))
        return options
    options = [()]
    for child in node.operands:
        child_options = _alternatives(child)
        _check_alternatives(len(options) * len(child_options))
        options = [left + right for left, right in product(options, child_options)]
    return options


def _check_alternatives(count: int) -> None:
    if count > MAX_ALTERNATIVES:
        raise LicenseExpressionError("license expression has too many alternatives")


class Decision(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"


_DECISION_RANK = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; identifiers are compared case-insensitively.

    Licenses on none of the lists are denied, as are exceptions not listed in
    ``allowed_exceptions``.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def classify(self, term: License) -> tuple[Decision, str]:
        """Return the decision for one license term and a human-readable reason."""
        key = term.identifier.lower()
        if key in _lowered(self.denylist):
            return Decision.DENY, f"{term.identifier} is denylisted"
        if term.exception is not None and term.exception.lower() not in _lowered(self.allowed_exceptions):
            return Decision.DENY, f"exception {term.exception} is not allowed"
        if key in _lowered(self.copyleft_review):
            return Decision.REVIEW, f"{term.identifier} is copyleft and needs review"
        if key in _lowered(self.allowlist):
            return Decision.ALLOW, f"{term.identifier} is allowlisted"
        return Decision.DENY, f"{term.identifier} is not on the allowlist"


def _lowered(values: frozenset[str]) -> frozenset[str]:
    return frozenset(value.lower() for value in values)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: Decision
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return all(item.decision is Decision.ALLOW for item in self.decisions)

    def by_decision(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision is decision)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Pick the most permissive license choice the expression offers under policy."""
    try:
        options = _alternatives(parse_expression(component.license_expression))
    except LicenseExpressionError as exc:
        return ComponentDecision(component, Decision.DENY, (f"invalid license expression: {exc}",))

    outcomes: list[tuple[Decision, tuple[str, ...]]] = []
    for option in options:
        verdicts = [policy.classify(term) for term in option]
        decision = max((verdict for verdict, _ in verdicts), key=_DECISION_RANK.__getitem__)
        outcomes.append((decision, tuple(reason for verdict, reason in verdicts if verdict is decision)))
    decision, reasons = min(outcomes, key=lambda outcome: _DECISION_RANK[outcome[0]])
    return ComponentDecision(component, decision, reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory and collect per-component decisions."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
