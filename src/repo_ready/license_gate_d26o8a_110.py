"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser:

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override the
precedence.  Operators must be upper case.  Anything else (an unknown operator
such as ``XOR`` or ``and``, an unbalanced parenthesis, a dangling operator or
an invalid character) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Every license term resolves to ``allow``, ``review`` (copyleft that needs a
human look) or ``deny``; licenses on no list and malformed expressions are
denied, so the gate fails closed.  ``OR`` picks the most permissive option and
``AND`` the most restrictive one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least permissive.
_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+))")
_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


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
class AndExpression:
    """All operands apply at once."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _render_operand(operand: Expression) -> str:
    if isinstance(operand, LicenseTerm):
        return str(operand)
    return f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"invalid character {offending!r} at position {position}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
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
        expression = self._parse_or()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            return expression
        license_id = self._expect_identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        exception = self._expect_identifier(self._advance(), "exception identifier")
        return LicenseTerm(license_id, exception)

    def _expect_identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")") or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


def evaluate(expression: Expression, is_acceptable: Callable[[LicenseTerm], bool]) -> bool:
    """Return whether *expression* is satisfiable when terms pass *is_acceptable*."""
    if isinstance(expression, LicenseTerm):
        return is_acceptable(expression)
    results = (evaluate(operand, is_acceptable) for operand in expression.operands)
    if isinstance(expression, AndExpression):
        return all(results)
    return any(results)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are license ids or ``"<id> WITH <exception>"``.

    Matching is case-insensitive.  A term's full ``WITH`` form is looked up
    before its bare license id, so ``GPL-2.0-only WITH Classpath-exception-2.0``
    can be allowed while ``GPL-2.0-only`` needs review.  Within one form the
    denylist wins over the allowlist, which wins over the review list.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            entries = frozenset(_normalize(entry) for entry in getattr(self, name))
            object.__setattr__(self, name, entries)

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.license_id]
        for candidate in candidates:
            key = _normalize(candidate)
            if key in self.deny:
                return DENY, f"{candidate} is denylisted"
            if key in self.allow:
                return ALLOW, f"{candidate} is allowlisted"
            if key in self.copyleft_review:
                return REVIEW, f"{candidate} requires copyleft review"
        return DENY, f"{term} is not on any policy list"


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


def _decide(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(expression, LicenseTerm):
        return policy.decide_term(expression)
    outcomes = [_decide(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, AndExpression) else min
    return pick(outcomes, key=lambda outcome: _DECISION_RANK[outcome[0]])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    license_expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every one is ``allow``."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; malformed expressions are denied."""
    try:
        expression = parse_expression(component.license_expression)
    except LicenseExpressionError as error:
        decision, reason = DENY, f"malformed license expression: {error}"
    else:
        decision, reason = _decide(expression, policy)
    return ComponentDecision(component.name, component.license_expression, decision, reason)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory against *policy*."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
