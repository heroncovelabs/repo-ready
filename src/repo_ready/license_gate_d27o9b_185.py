"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser following
the SPDX grammar (lowest to highest precedence)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := "(" or_expr ")" | license_id ["WITH" exception_id]

Operators must be written in upper case.  Anything else -- an unbalanced
parenthesis, a dangling operator, an unknown operator such as ``XOR`` or ``&``
-- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects.  Each license term gets one of the
:data:`DECISIONS`:

- ``deny``: the term is on the denylist, or on no list at all (fail-closed);
- ``review``: the term is on the copyleft-review list;
- ``allow``: the term is on the allowlist.

A ``X WITH Y`` term is looked up in full first, so a policy can allow
``GPL-2.0-only WITH Classpath-exception-2.0`` while reviewing plain
``GPL-2.0-only``; otherwise the bare license decides.  ``OR`` picks the best
decision of its operands and ``AND`` the worst.  A component whose expression
does not parse is denied.  The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence, Union

DECISIONS = ("deny", "review", "allow")
"""Decisions ordered from worst to best."""

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally qualified by an exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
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

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._or_expr()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            return expression
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        return LicenseTerm(license_id, self._identifier(self._advance(), "exception identifier"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(_tokenize(text)).parse()


def _fold(text: str) -> str:
    return text.strip().casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are bare ids or ``X WITH Y`` terms, matched case-insensitively."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, frozenset(map(_fold, getattr(self, name))))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term), term.license_id] if term.exception else [term.license_id]
        for key in map(_fold, keys):
            if key in self.deny:
                return "deny", f"{term} is denylisted"
            if key in self.allow:
                return "allow", f"{term} is allowlisted"
            if key in self.copyleft_review:
                return "review", f"{term} requires copyleft review"
        return "deny", f"{term} is not on any policy list"


def evaluate(expression: Expression, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Return the decision for ``expression`` and the reasons that determined it."""
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide_term(expression)
        return decision, [reason]
    results = [evaluate(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, OrExpression) else min
    decision = pick(results, key=lambda result: _RANK[result[0]])[0]
    reasons = [
        reason
        for operand_decision, operand_reasons in results
        if operand_decision == decision
        for reason in operand_reasons
    ]
    return decision, reasons


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst component decision, or ``allow`` for an empty inventory."""
        return min((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied (fail-closed)."""
    try:
        expression = parse_expression(component.license_expression)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", (f"invalid license expression: {error}",))
    decision, reasons = evaluate(expression, policy)
    return ComponentDecision(component, decision, tuple(reasons))


def evaluate_inventory(components: Sequence[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, preserving inventory order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
