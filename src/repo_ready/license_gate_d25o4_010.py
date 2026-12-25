"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

Operators are matched case-sensitively; license identifiers are compared
case-insensitively.  Malformed input, including an unknown operator such as
``MIT XOR Apache-2.0``, raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` scores an expression against a
:class:`LicensePolicy`.  Each license is ``deny`` when denylisted, ``review``
when listed as copyleft, ``allow`` when allowlisted and ``deny`` otherwise
(fail-closed).  A ``WITH`` term is first looked up as the whole
``"<license> WITH <exception>"`` string, then by its license alone, so a policy
can allow a specific exception.  ``OR`` takes the best option, ``AND`` the
worst.

:func:`evaluate_inventory` applies the policy to every component and returns
a :class:`GateReport` with one :class:`ComponentDecision` per component.  A
component with a missing or malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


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
    """Both operands apply."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        token = match.group("paren") or match.group("word")
        if token:
            tokens.append(token)
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _identifier(self, what: str) -> str:
        token = self._next()
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return token

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._next()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._peek() == "AND":
            self._next()
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        if self._peek() == "(":
            self._next()
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._next()
            return node
        identifier = self._identifier("license identifier")
        exception = None
        if self._peek() == "WITH":
            self._next()
            exception = self._identifier("exception identifier")
        return License(identifier, exception)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return _Parser(tokens).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries may be identifiers or ``"<license> WITH <exception>"``."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, key: str) -> str | None:
        """Return the decision for one policy key, or ``None`` when unlisted."""
        key = key.casefold()
        if key in self.deny:
            return "deny"
        if key in self.copyleft_review:
            return "review"
        if key in self.allow:
            return "allow"
        return None


@dataclass(frozen=True)
class Evaluation:
    """The decision for an expression and the reason behind it."""

    decision: str
    reason: str


def _evaluate_license(node: License, policy: LicensePolicy) -> Evaluation:
    keys = [str(node)] if node.exception is None else [str(node), node.identifier]
    for key in keys:
        decision = policy.classify(key)
        if decision == "deny":
            return Evaluation("deny", f"{key} is denylisted")
        if decision == "review":
            return Evaluation("review", f"{key} is copyleft and needs review")
        if decision == "allow":
            return Evaluation("allow", f"{key} is allowlisted")
    return Evaluation("deny", f"{node} is not in the allowlist")


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return _evaluate_license(node, policy)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    pick = max if isinstance(node, And) else min
    return pick(left, right, key=lambda evaluation: _DECISION_RANK[evaluation.decision])


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max(
            (decision.decision for decision in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def _decide_component(component: Mapping[str, str], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    expression = str(component.get("license") or "").strip()
    if not expression:
        return ComponentDecision(name, expression, "deny", "no license declared")
    try:
        evaluation = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", f"malformed expression: {error}")
    return ComponentDecision(name, expression, evaluation.decision, evaluation.reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
