"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX expression
such as ``"(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"``
into a small tree using a recursive-descent parser for this grammar, listed
from loosest to tightest binding::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | term
    term      := license_id ["WITH" exception_id]

Operators must be upper case.  Anything else in operator position, stray
characters, unbalanced parentheses or a missing operand raise
:class:`LicenseExpressionError`; the parser never guesses.

:func:`evaluate_components` applies a :class:`LicensePolicy` to a component
inventory and returns one :class:`ComponentDecision` per component.  A single
license is denied when denylisted, sent to review when it is copyleft, allowed
when allowlisted and denied otherwise (fail-closed).  ``OR`` takes the best
choice among its operands and ``AND`` the worst.  A component whose expression
does not parse is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Compound",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_components",
    "is_satisfied",
    "parse_expression",
]

#: Per-component decisions, from worst to best.
DENY = "deny"
REVIEW = "review"
ALLOW = "allow"
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_AND = "AND"
_OR = "OR"
_WITH = "WITH"
_OPERATORS = frozenset({_AND, _OR, _WITH})
_RESERVED = _OPERATORS | {"(", ")"}
_TOKEN = re.compile(r"[()]|[A-Za-z0-9.\-:]+\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally modified by an exception (``X WITH Y``)."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} {_WITH} {self.exception}"


@dataclass(frozen=True)
class Compound:
    """``operands`` joined by ``operator`` (``"AND"`` or ``"OR"``)."""

    operator: str
    operands: tuple[LicenseExpression, ...]

    def __str__(self) -> str:
        parts = [f"({operand})" if isinstance(operand, Compound) else str(operand) for operand in self.operands]
        return f" {self.operator} ".join(parts)


LicenseExpression = Union[LicenseTerm, Compound]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while True:
        while position < len(expression) and expression[position].isspace():
            position += 1
        if position == len(expression):
            return tokens
        match = _TOKEN.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r} at position {position}"
            )
        tokens.append(match.group())
        position = match.end()


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> LicenseExpression:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _unexpected(self, token: str) -> LicenseExpressionError:
        """Error for ``token`` found where an operator or ``)`` was expected."""
        if token in _RESERVED:
            return LicenseExpressionError(f"unexpected {token!r} at token {self._index}")
        return LicenseExpressionError(f"unknown operator {token!r} at token {self._index}")

    def _or_expr(self) -> LicenseExpression:
        return self._binary(_OR, self._and_expr)

    def _and_expr(self) -> LicenseExpression:
        return self._binary(_AND, self._primary)

    def _binary(self, operator: str, operand: Callable[[], LicenseExpression]) -> LicenseExpression:
        operands = [operand()]
        while self._peek() == operator:
            self._advance()
            operands.append(operand())
        return operands[0] if len(operands) == 1 else Compound(operator, tuple(operands))

    def _primary(self) -> LicenseExpression:
        if self._peek() == "(":
            self._advance()
            node = self._or_expr()
            token = self._peek()
            if token != ")":
                raise self._unexpected(token) if token else LicenseExpressionError("missing closing ')'")
            self._advance()
            return node
        license_id = self._identifier("license id")
        if self._peek() != _WITH:
            return LicenseTerm(license_id)
        self._advance()
        return LicenseTerm(license_id, self._identifier("exception id"))

    def _identifier(self, kind: str) -> str:
        token = self._advance()
        if token in _RESERVED:
            raise LicenseExpressionError(f"expected {kind} but found {token!r} at token {self._index - 1}")
        return token


def parse_expression(expression: object) -> LicenseExpression:
    """Parse an SPDX license expression into a tree.

    Raises:
        LicenseExpressionError: When ``expression`` is not a non-empty string
            or is not a well-formed SPDX expression.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise LicenseExpressionError("license expression must be a non-empty string")
    return _Parser(_tokenize(expression)).parse()


def _normalize(identifier: str) -> str:
    # SPDX identifiers match case-insensitively; collapse spacing in "X WITH Y".
    return " ".join(identifier.split()).casefold()


def is_satisfied(expression: str | LicenseExpression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be met using only ``accepted`` licenses.

    A ``WITH`` term is accepted when either the full ``"X WITH Y"`` term or the
    bare license ``X`` is in ``accepted``.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    names = {_normalize(name) for name in accepted}

    def visit(current: LicenseExpression) -> bool:
        if isinstance(current, LicenseTerm):
            return _normalize(str(current)) in names or _normalize(current.license_id) in names
        results = [visit(operand) for operand in current.operands]
        return any(results) if current.operator == _OR else all(results)

    return visit(node)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers allowed, denied, or requiring copyleft review.

    Entries may be bare licenses (``"MIT"``) or full exception terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  Denial wins over every
    other list; an allowlisted exception term wins over review of its license.
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_normalize(entry) for entry in getattr(self, name)))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        full = _normalize(str(term))
        base = _normalize(term.license_id)
        if full in self.deny or base in self.deny:
            return DENY, f"{term} is denylisted"
        if term.exception is not None and full in self.allow:
            return ALLOW, f"{term} is allowlisted"
        if full in self.copyleft_review or base in self.copyleft_review:
            return REVIEW, f"{term} is copyleft and needs review"
        if base in self.allow:
            return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Decisions for every component, in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return all(item.decision == ALLOW for item in self.decisions)

    def with_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide(node: LicenseExpression, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, LicenseTerm):
        return policy.classify(node)
    outcomes = [_decide(operand, policy) for operand in node.operands]
    pick = max if node.operator == _OR else min
    decision = pick(outcomes, key=lambda outcome: _RANK[outcome[0]])[0]
    reasons = [reason for outcome, reason in outcomes if outcome == decision]
    if node.operator == _OR:
        # One acceptable choice is enough to explain an OR.
        reasons = reasons[:1]
    return decision, "; ".join(reasons)


def evaluate_components(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide each component's ``license`` expression against ``policy``.

    Each component is a mapping with a ``name`` and an SPDX ``license``
    expression.  Missing or malformed expressions are denied with the parse
    error as the reason.
    """
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name = str(component.get("name") or f"components[{index}]")
        expression = component.get("license")
        try:
            decision, reason = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reason = DENY, f"invalid license expression: {error}"
        decisions.append(ComponentDecision(name, str(expression), decision, reason))
    return GateReport(tuple(decisions))
