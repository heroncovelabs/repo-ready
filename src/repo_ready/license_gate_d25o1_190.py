"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``,
then ``OR``, and parentheses group.  Operators must be written in upper case
as the SPDX specification requires; anything else that looks like an
operator (``and``, ``XOR``, ``&``, ``|``, ``,`` ...), unbalanced parentheses,
dangling operators or empty input raise :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is decided on its own:

- ``deny`` when it is on the denylist,
- ``review`` when it is on the copyleft-review list,
- ``allow`` when it is on the allowlist,
- ``deny`` otherwise -- unknown licenses fail closed.

A term with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
looked up by its full form first and falls back to the bare license id, so a
policy can allow a specific exception without allowing the base license.
``OR`` lets the consumer pick the most permissive operand and ``AND`` imposes
the most restrictive one, in the order ``allow < review < deny``.

:func:`evaluate_inventory` runs the gate over a component inventory and
returns one :class:`ComponentDecision` per component; a component with a
missing or malformed license expression is denied rather than skipped.  The
gate passes only when no component is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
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

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<other>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrExpression:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = LicenseTerm | AndExpression | OrExpression


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression):
        if match.group("other") is not None:
            raise LicenseExpressionError(f"unknown operator {match.group('other')!r}")
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    """Recursive-descent parser over the SPDX expression grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" license_id)?
        primary   := "(" or_expr ")" | license_id
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._pos += 1
            node = OrExpression(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._pos += 1
            node = AndExpression(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._pos += 1
            if not isinstance(node, LicenseTerm):
                raise LicenseExpressionError("WITH must follow a single license id")
            node = LicenseTerm(node.license_id, self._identifier("exception id"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            self._pos += 1
            node = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        return LicenseTerm(self._identifier("license id"))

    def _identifier(self, what: str) -> str:
        token = self._next()
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators must be upper case")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(expression)).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; matching is case-insensitive and the denylist wins."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY, f"{term} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allowlist:
                return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not covered by the policy"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(node, LicenseTerm):
        return policy.decide_term(node)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    if isinstance(node, OrExpression):
        return min(left, right, key=lambda result: _SEVERITY[result[0]])
    return max(left, right, key=lambda result: _SEVERITY[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision != DENY for item in self.decisions)

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [item for item in self.decisions if item.decision == decision]


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, "missing license expression")
    try:
        decision, reason = evaluate_expression(parse_expression(expression), policy)
    except LicenseExpressionError as exc:
        decision, reason = DENY, f"malformed license expression: {exc}"
    return ComponentDecision(name, version, expression, decision, reason)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every ``{"name", "version", "license"}`` component under ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
