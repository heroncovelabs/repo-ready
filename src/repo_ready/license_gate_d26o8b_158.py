"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser with the SPDX
precedence ``WITH`` > ``AND`` > ``OR``; parentheses may nest to any depth::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Operators are case-sensitive.  Anything else (an empty expression, an
unbalanced parenthesis, a dangling operator, an unknown operator such as
``XOR`` or an illegal character) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component of an inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport`.  Every license in an
expression gets one of the :data:`DECISIONS`:

- ``deny``: on the denylist, or on no list at all (fail-closed);
- ``review``: on the copyleft-review list;
- ``allow``: on the allowlist.

A ``X WITH Y`` term is first looked up in its full form, so a policy can allow
a specific exception (e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``)
while still denying the bare license; otherwise the base license decides.
``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one.  A component whose expression is missing or malformed
is denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NoReturn

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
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

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally qualified by a ``WITH`` exception."""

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


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression.rstrip()):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"illegal character {match.group('bad')!r} in {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token == ")":
                self._fail("unbalanced ')'")
            self._fail(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def _fail(self, message: str) -> NoReturn:
        raise LicenseExpressionError(f"{message} in {self._expression!r}")

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_term()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._parse_term())
        return node

    def _parse_term(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._parse_or()
            if self._advance() != ")":
                self._fail("missing ')'")
            return node
        identifier = self._expect_identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        exception = self._expect_identifier(self._advance(), "exception identifier after WITH")
        return License(identifier, exception)

    def _expect_identifier(self, token: str | None, what: str) -> str:
        if token is None or token in _OPERATORS or token in ("(", ")"):
            found = "end of expression" if token is None else repr(token)
            self._fail(f"expected {what}, found {found}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license *expression* into an AST.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    return _Parser(expression).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.strip().casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists a dependency inventory is checked against."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, reason)`` for a listed *key*, else ``None``.

        The denylist wins over the other lists, then copyleft review.
        """
        folded = key.casefold()
        if folded in self.denylist:
            return DENY, f"{key} is on the denylist"
        if folded in self.copyleft_review:
            return REVIEW, f"{key} requires copyleft review"
        if folded in self.allowlist:
            return ALLOW, f"{key} is on the allowlist"
        return None


@dataclass(frozen=True)
class _Evaluation:
    decision: str
    reasons: tuple[str, ...]


def _evaluate(node: Node, policy: LicensePolicy) -> _Evaluation:
    if isinstance(node, License):
        keys = [str(node), node.identifier] if node.exception else [node.identifier]
        for key in keys:
            verdict = policy.decide(key)
            if verdict is not None:
                return _Evaluation(verdict[0], (verdict[1],))
        return _Evaluation(DENY, (f"{node} is not on the allowlist",))
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    if isinstance(node, And):
        decision = max(left.decision, right.decision, key=_RANK.__getitem__)
        reasons = tuple(
            reason for side in (left, right) if side.decision == decision for reason in side.reasons
        )
        return _Evaluation(decision, reasons)
    return min(left, right, key=lambda side: _RANK[side.decision])


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the ``(decision, reasons)`` of *expression* under *policy*.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    evaluation = _evaluate(parse_expression(expression), policy)
    return evaluation.decision, evaluation.reasons


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    component: Component
    decision: str
    reasons: tuple[str, ...]


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide *component* under *policy*; missing or malformed licenses are denied."""
    if not component.license or not component.license.strip():
        return ComponentDecision(component, DENY, ("no license declared",))
    try:
        decision, reasons = evaluate_expression(component.license, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, (f"malformed license expression: {error}",))
    return ComponentDecision(component, decision, reasons)


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def decision(self) -> str:
        """The most restrictive component decision (``allow`` when empty)."""
        return max(
            (item.decision for item in self.decisions), key=_RANK.__getitem__, default=ALLOW
        )

    @property
    def passed(self) -> bool:
        """``True`` only when every component is allowed."""
        return self.decision == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        """Return the components that received *decision*."""
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory against *policy*."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
