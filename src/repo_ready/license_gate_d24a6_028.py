"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
case-sensitive; anything that does not fit the grammar -- unbalanced
parentheses, a dangling operator, a lowercase or unknown operator such as
``XOR`` or ``/`` -- raises :class:`LicenseExpressionError` instead of being
guessed at.

:func:`evaluate_component` and :func:`evaluate_inventory` apply a
:class:`LicensePolicy` to an expression.  Each license term is decided as
``deny`` (denylisted), ``allow`` (allowlisted), ``review`` (copyleft that
needs legal review) or ``deny`` when it is on no list at all, so unknown
licenses fail closed.  A ``WITH`` term is first looked up by its full form
(``"GPL-2.0-only WITH Classpath-exception-2.0"``) and then by its base
license.  ``OR`` lets the consumer pick the most permissive operand and
``AND`` imposes the most restrictive one, using ``allow < review < deny``.
A component with a missing or malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally carrying a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """All operands apply (``AND``)."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Disjunction:
    """Any one operand may be chosen (``OR``)."""

    operands: tuple[Node, ...]


Node = Union[License, Conjunction, Disjunction]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(expression.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            offending = expression[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} at offset {position}"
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
        if self._peek() is not None:
            raise LicenseExpressionError(
                f"unexpected token {self._peek()!r}; expected AND, OR or end of expression"
            )
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() == "WITH":
            self._next()
            return License(identifier, self._identifier(self._next(), "exception"))
        return License(identifier)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be uppercase")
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
    """Allowlist, denylist and copyleft-review sets of SPDX ids (case-insensitive)."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.identifier.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY, f"{term}: denylisted"
            if key in self.allowlist:
                return ALLOW, f"{term}: allowlisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term}: copyleft requires review"
        return DENY, f"{term}: not on allowlist"


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.decide_term(node)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    reasons = tuple(
        reason for result in results if result[0] == decision for reason in result[1]
    )
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        return max(
            (decision.decision for decision in self.decisions),
            key=_RANK.__getitem__,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    """Decide one component mapping with ``name``, ``version`` and ``license`` keys."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, ("no license declared",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed expression: {error}",)
        )
    decision, reasons = _decide(node, policy)
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component of an inventory against ``policy``."""
    return GateReport(
        tuple(evaluate_component(component, policy) for component in components)
    )
