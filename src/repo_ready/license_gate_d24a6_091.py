"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``; parentheses group)::

    expression := and-expr ( "OR" and-expr )*
    and-expr   := term ( "AND" term )*
    term       := license-id [ "WITH" exception-id ] | "(" expression ")"

Operators are the upper-case words ``AND``, ``OR`` and ``WITH``.  Anything
else in operator position (``XOR``, ``and``, ``&``, ``/``...), unbalanced
parentheses, dangling operators and empty input raise
:class:`LicenseExpressionError` -- the parser never guesses.

:class:`LicensePolicy` classifies each license of an expression:

- ``deny`` when it is on the denylist (the denylist always wins);
- ``allow`` when it is on the allowlist;
- ``review`` when it is on the copyleft-review list;
- ``deny`` otherwise, so unknown licenses fail closed.

A ``WITH`` term is first looked up by its full form (for example
``"GPL-2.0-only WITH Classpath-exception-2.0"``) and then by its bare license
id, so a policy can allow a copyleft license only together with a specific
exception.  Matching is case-insensitive.  ``OR`` lets the consumer pick the
best operand and ``AND`` imposes the worst one, ordered
``allow < review < deny``.

:func:`evaluate_components` applies a policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component with a missing or malformed expression is denied.
The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "And",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


class Decision(Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _DECISION_RANK[self]


_DECISION_RANK = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


@dataclass(frozen=True)
class License:
    """A single license id, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return "(" + " AND ".join(str(op) for op in self.operands) + ")"


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return "(" + " OR ".join(str(op) for op in self.operands) + ")"


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    end = len(text.rstrip())
    while pos < end:
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[pos:].lstrip()[0]!r} at offset {pos}"
            )
        tokens.append(match.group("paren") or match.group("word"))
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

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._term()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                raise LicenseExpressionError("missing ')'")
            return node
        license_id = self._identifier(token, "license id")
        if self._peek() != "WITH":
            return License(license_id)
        self._next()
        return License(license_id, self._identifier(self._next(), "exception id"))

    @staticmethod
    def _identifier(token: str | None, what: str) -> str:
        if token is None:
            raise LicenseExpressionError(f"expected {what}, got end of expression")
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, got {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into a syntax tree."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX ids or ``WITH`` terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, license: License) -> tuple[Decision, str]:
        """Return the decision and a reason for a single license term."""
        keys = [str(license).casefold()]
        if license.exception is not None:
            keys.append(license.id.casefold())
        for key in keys:
            if key in self.denylist:
                return Decision.DENY, f"{license}: denylisted"
            if key in self.allowlist:
                return Decision.ALLOW, f"{license}: allowlisted"
            if key in self.copyleft_review:
                return Decision.REVIEW, f"{license}: copyleft, needs review"
        return Decision.DENY, f"{license}: not covered by policy"


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[Decision, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    results = [_evaluate(op, policy) for op in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: result[0].rank)
    worst = max(results, key=lambda result: result[0].rank)[0]
    reasons = tuple(r for decision, rs in results if decision is worst for r in rs)
    return worst, reasons


def evaluate_expression(
    expression: str | Node, policy: LicensePolicy
) -> tuple[Decision, tuple[str, ...]]:
    """Evaluate an expression against a policy.

    Returns the decision and the reasons of the license terms that determined
    it.  Raises :class:`LicenseExpressionError` for malformed expressions.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one inventory component."""

    name: str
    expression: str | None
    decision: Decision
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> Decision:
        return max(
            (c.decision for c in self.components),
            key=lambda decision: decision.rank,
            default=Decision.ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.decision is Decision.ALLOW


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, None, Decision.DENY, ("missing license expression",))
    try:
        decision, reasons = evaluate_expression(expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, expression, Decision.DENY, (f"invalid expression: {exc}",))
    return ComponentDecision(name, expression, decision, reasons)


def evaluate_components(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate ``{"name": ..., "license": ...}`` records against ``policy``."""
    return GateReport(tuple(_decide_component(c, policy) for c in components))
