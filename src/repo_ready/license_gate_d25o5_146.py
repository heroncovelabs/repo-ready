"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license_id ["WITH" exception_id] | "(" expression ")"

Operators are case-sensitive and must be uppercase.  Anything the grammar
does not accept (unbalanced parentheses, a dangling or lowercase operator, an
unknown operator such as ``XOR`` or ``/``, stray characters) raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Every license term is ``allow``, ``review`` (copyleft that needs a human) or
``deny``.  A term written ``X WITH Y`` is first looked up as a whole, then as
its base license ``X``.  Within a lookup the denylist wins over the
allowlist, which wins over the copyleft-review list, and a license on no list
is denied.  ``AND`` takes the strictest decision of its operands, ``OR`` the
most lenient one.  Missing or malformed expressions are denied (fail-closed).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "Component",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "TermDecision",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
#: Decisions ordered from most lenient to strictest.
DECISIONS = (ALLOW, REVIEW, DENY)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for an SPDX expression that is empty, malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """``left AND right``: every operand must be honoured."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Disjunction:
    """``left OR right``: any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    for token in tokens:
        if token not in ("(", ")") and not _WORD_RE.fullmatch(token):
            raise LicenseExpressionError(f"unexpected token {token!r}")
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        license_id = self._identifier(token, "license")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._index += 1
        exception = self._identifier(self._next("an exception"), "exception")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be uppercase")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _fold(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list; entries match case-insensitively.

    An entry may be a bare license (``GPL-2.0-only``) or a term with an
    exception (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _fold(self.allow))
        object.__setattr__(self, "deny", _fold(self.deny))
        object.__setattr__(self, "copyleft_review", _fold(self.copyleft_review))

    def decide(self, term: LicenseTerm) -> TermDecision:
        """Decide a single license term."""
        keys = [str(term)] if term.exception is None else [str(term), term.license_id]
        for key in keys:
            folded = key.casefold()
            if folded in self.deny:
                return TermDecision(term, DENY, f"{key} is on the denylist")
            if folded in self.allow:
                return TermDecision(term, ALLOW, f"{key} is on the allowlist")
            if folded in self.copyleft_review:
                return TermDecision(term, REVIEW, f"{key} is copyleft and needs review")
        return TermDecision(term, DENY, f"{term} is not on the allowlist")


@dataclass(frozen=True)
class TermDecision:
    term: LicenseTerm
    decision: str
    reason: str


def _strictest(decisions: Iterable[str]) -> str:
    return max(decisions, key=DECISIONS.index, default=ALLOW)


def evaluate_expression(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[TermDecision, ...]]:
    """Return the decision for ``node`` and the term decisions that produced it.

    For ``OR`` only the chosen (most lenient, first on ties) operand's terms
    are returned; for ``AND`` the terms of every operand are returned.
    """
    if isinstance(node, LicenseTerm):
        term = policy.decide(node)
        return term.decision, (term,)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(results, key=lambda result: DECISIONS.index(result[0]))
    decision = _strictest(result[0] for result in results)
    return decision, tuple(term for result in results for term in result[1])


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str | None
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reason: str
    terms: tuple[TermDecision, ...] = ()


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a missing or malformed expression is denied."""
    if not component.license_expression or not component.license_expression.strip():
        return ComponentDecision(component, DENY, "no license expression declared")
    try:
        node = parse_expression(component.license_expression)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, f"invalid license expression: {error}")
    decision, terms = evaluate_expression(node, policy)
    reason = "; ".join(term.reason for term in terms if term.decision == decision)
    return ComponentDecision(component, decision, reason, terms)


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return _strictest(decision.decision for decision in self.decisions)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component in inventory order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
