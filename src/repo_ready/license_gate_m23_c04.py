"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an AST with a recursive-descent parser following the SPDX
precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``; parentheses override both)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

Operators are case-sensitive and must be upper case.  Anything the grammar
does not accept -- unbalanced parentheses, dangling or unknown operators,
stray characters -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` scores an expression against a
:class:`LicensePolicy`.  Each license term decides ``allow``, ``review`` or
``deny``; ``AND`` keeps the strictest decision of its operands and ``OR`` the
most lenient one.  Licenses on no list are denied (fail closed).  For a
``WITH`` term an exact ``"<license> WITH <exception>"`` entry on any list wins;
otherwise the exception must be in ``allowed_exceptions`` and the base license
decides.

:func:`evaluate_components` applies the policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component whose expression is malformed is denied.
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
    "And",
    "Component",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*(?::[A-Za-z0-9.\-]+)?\+?")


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
class And:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = expression.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            offset = len(stripped) - len(stripped[position:].lstrip())
            raise LicenseExpressionError(
                f"unexpected character {stripped[offset]!r} at position {offset}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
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

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._next()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._next()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._next()
            if not isinstance(node, License) or node.exception is not None:
                raise LicenseExpressionError("WITH must follow a single license identifier")
            node = License(node.identifier, self._identifier("exception"))
        return node

    def _primary(self) -> Node:
        if self._peek() == "(":
            self._next()
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._next()
            return node
        return License(self._identifier("license"))

    def _identifier(self, kind: str) -> str:
        token = self._next()
        if token in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(expression)).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively.

    When a license is on several lists the denylist wins, then the
    copyleft-review list, then the allowlist.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def _lookup(self, key: str) -> str | None:
        key = key.casefold()
        if key in self.denylist:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allowlist:
            return ALLOW
        return None

    def decide(self, term: License) -> str:
        """Return the decision for a single license term."""
        if term.exception is not None:
            exact = self._lookup(str(term))
            if exact is not None:
                return exact
            if term.exception.casefold() not in self.allowed_exceptions:
                return DENY
        return self._lookup(term.identifier) or DENY


@dataclass(frozen=True)
class Evaluation:
    """Outcome of an expression: the decision and the terms that drove it."""

    decision: str
    terms: tuple[str, ...]


def _evaluate(node: Node, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, License):
        return Evaluation(policy.decide(node), (str(node),))
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    if left.decision == right.decision:
        return Evaluation(left.decision, left.terms + right.terms)
    pick = max if isinstance(node, And) else min
    return pick(left, right, key=lambda evaluation: _RANK[evaluation.decision])


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate an SPDX expression (string or parsed AST) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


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
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    def _with(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(REVIEW)

    @property
    def passed(self) -> bool:
        """True when every component is allowed outright."""
        return all(item.decision == ALLOW for item in self.decisions)


_REASONS: dict[str, str] = {
    ALLOW: "allowed by",
    REVIEW: "copyleft review required for",
    DENY: "denied or unapproved:",
}


def evaluate_components(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    decisions = []
    for component in components:
        try:
            result = evaluate_expression(component.license, policy)
        except LicenseExpressionError as error:
            decision, reason = DENY, f"malformed license expression: {error}"
        else:
            decision = result.decision
            reason = f"{_REASONS[decision]} {', '.join(result.terms)}"
        decisions.append(
            ComponentDecision(component.name, component.version, component.license, decision, reason)
        )
    return GateReport(tuple(decisions))
