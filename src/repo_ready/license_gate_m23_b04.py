"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser for::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := "(" or_expr ")" | license_id ["WITH" exception_id]

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive, as recommended by the SPDX specification.  Any
malformed input (unbalanced parentheses, a dangling or unknown operator, an
invalid identifier, ...) raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` classifies an expression against a
:class:`LicensePolicy` and :func:`evaluate_inventory` applies it to every
:class:`Component` of a dependency inventory.  Decisions are ordered as in
:data:`DECISIONS`: ``allow`` < ``review`` < ``deny``.  A single license term is

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (fail-closed for unknown licenses).

A ``X WITH Y`` term is looked up as the full ``X WITH Y`` string first, so a
policy can, for example, allow ``GPL-2.0-only WITH Classpath-exception-2.0``
while still reviewing plain ``GPL-2.0-only``; otherwise the base license
decides.  ``OR`` takes the most permissive operand (the consumer may choose)
and ``AND`` the most restrictive one (all terms apply).  Identifiers match
case-insensitively.  A component with a missing or malformed expression is
denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DECISIONS",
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
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most permissive to most restrictive.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """Both operands apply."""

    left: Expression
    right: Expression


@dataclass(frozen=True)
class OrExpression:
    """Either operand may be chosen."""

    left: Expression
    right: Expression


Expression = Union[LicenseTerm, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", an operator, "ID" or "END"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _TOKEN_RE.finditer(text):
        group = "paren" if match.group("paren") else "word"
        value = match.group(group)
        kind = "ID" if group == "word" and value not in _OPERATORS else value
        tokens.append(_Token(kind, value, match.start(group)))
    tokens.append(_Token("END", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if self._peek().kind == "END":
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token.kind == "ID":
            raise LicenseExpressionError(f"unknown operator {token.value!r} at position {token.position}")
        if token.kind == ")":
            raise LicenseExpressionError(f"unbalanced ')' at position {token.position}")
        if token.kind != "END":
            raise LicenseExpressionError(f"unexpected {token.value!r} at position {token.position}")
        return expression

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        if token.kind != "END":
            self._index += 1
        return token

    def _parse_or(self) -> Expression:
        left = self._parse_and()
        while self._peek().kind == "OR":
            self._advance()
            left = OrExpression(left, self._parse_and())
        return left

    def _parse_and(self) -> Expression:
        left = self._parse_with()
        while self._peek().kind == "AND":
            self._advance()
            left = AndExpression(left, self._parse_with())
        return left

    def _parse_with(self) -> Expression:
        token = self._advance()
        if token.kind == "(":
            expression = self._parse_or()
            closing = self._advance()
            if closing.kind == "END":
                raise LicenseExpressionError(f"missing ')' for '(' at position {token.position}")
            if closing.kind != ")":
                raise _unexpected(closing, "an operator or ')'")
            return expression
        license_id = self._identifier(token, _LICENSE_ID_RE, "a license identifier or '('")
        if self._peek().kind != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        exception = self._identifier(self._advance(), _EXCEPTION_ID_RE, "an exception identifier")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: _Token, pattern: re.Pattern[str], expected: str) -> str:
        if token.kind != "ID":
            raise _unexpected(token, expected)
        if not pattern.fullmatch(token.value):
            raise LicenseExpressionError(f"invalid identifier {token.value!r} at position {token.position}")
        return token.value


def _unexpected(token: _Token, expected: str) -> LicenseExpressionError:
    found = "end of expression" if token.kind == "END" else repr(token.value)
    return LicenseExpressionError(f"expected {expected} but found {found} at position {token.position}")


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``X WITH Y`` terms) per policy list.

    The denylist wins over the copyleft-review list, which wins over the
    allowlist; anything on none of them is denied.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def classify(self, term: LicenseTerm) -> Verdict:
        """Return the decision for a single license term."""
        candidates = [str(term), term.license_id] if term.exception else [term.license_id]
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.deny:
                return Verdict(DENY, (f"{candidate} is denylisted",))
            if key in self.copyleft_review:
                return Verdict(REVIEW, (f"{candidate} requires copyleft review",))
            if key in self.allow:
                return Verdict(ALLOW, (f"{candidate} is allowlisted",))
        return Verdict(DENY, (f"{term} is not on the allowlist",))


@dataclass(frozen=True)
class Verdict:
    """A decision with the reasons that led to it."""

    decision: str
    reasons: tuple[str, ...] = ()


def _evaluate(expression: Expression, policy: LicensePolicy) -> Verdict:
    if isinstance(expression, LicenseTerm):
        return policy.classify(expression)
    left = _evaluate(expression.left, policy)
    right = _evaluate(expression.right, policy)
    if isinstance(expression, OrExpression):
        return min(left, right, key=lambda verdict: _DECISION_RANK[verdict.decision])
    decision = max(left.decision, right.decision, key=_DECISION_RANK.__getitem__)
    return Verdict(decision, left.reasons + right.reasons)


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> Verdict:
    """Classify an SPDX expression (text or parsed) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    return _evaluate(expression, policy)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    license: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every component is allowed."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """The most restrictive decision, ``allow`` for an empty inventory."""
        return max((item.decision for item in self.decisions), key=_DECISION_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license or not component.license.strip():
        return ComponentDecision(component.name, component.license, DENY, ("no license declared",))
    try:
        verdict = evaluate_expression(component.license, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(component.name, component.license, DENY, (f"malformed license expression: {error}",))
    return ComponentDecision(component.name, component.license, verdict.decision, verdict.reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory, in input order."""
    return GateReport(tuple(_decide(component, policy) for component in components))
