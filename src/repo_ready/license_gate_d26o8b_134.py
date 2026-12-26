"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression  := or_expr
    or_expr     := and_expr ("OR" and_expr)*
    and_expr    := with_expr ("AND" with_expr)*
    with_expr   := primary ("WITH" exception_id)?
    primary     := license_id | "(" expression ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are accepted in all-uppercase or all-lowercase form; anything else
that is not a well formed expression raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
components and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Every license term resolves to one
of the :data:`DECISIONS`:

- ``deny`` if it is on the denylist, or if it is on no list at all;
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist.

The gate fails closed: unknown licenses, unknown ``WITH`` exceptions and
malformed expressions are all denied.  ``OR`` takes the most permissive
decision of its operands and ``AND`` the most restrictive one.  A term
``L WITH E`` is first looked up as a whole (so ``GPL-2.0-only WITH
Classpath-exception-2.0`` can be allowlisted on its own); otherwise ``E`` must
be a known exception and the decision of ``L`` applies.  Identifiers match
case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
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

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")

_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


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
    """Conjunction: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may pick any operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _render_operand(operand: Expression) -> str:
    return str(operand) if isinstance(operand, License) else f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} in {text!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


def _operator(token: str | None) -> str | None:
    """Return the canonical operator for *token*, or ``None`` if it is not one."""
    if token is None:
        return None
    if token.upper() in _OPERATORS and token in (token.upper(), token.lower()):
        return token.upper()
    return None


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression in {self._text!r}")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while _operator(self._peek()) == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while _operator(self._peek()) == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        primary = self._primary()
        if _operator(self._peek()) != "WITH":
            return primary
        self._advance()
        if not isinstance(primary, License):
            raise LicenseExpressionError(
                f"WITH must follow a single license identifier in {self._text!r}"
            )
        exception = self._identifier("exception")
        return License(primary.identifier, exception)

    def _primary(self) -> Expression:
        if self._peek() == "(":
            self._advance()
            expression = self._or_expr()
            if self._advance() != ")":
                raise LicenseExpressionError(f"expected ')' in {self._text!r}")
            return expression
        return License(self._identifier("license"))

    def _identifier(self, kind: str) -> str:
        token = self._advance()
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise LicenseExpressionError(
                f"expected {kind} identifier, got {token!r} in {self._text!r}"
            )
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _folded(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; identifiers match case-insensitively.

    Entries of ``allowlist``, ``denylist`` and ``copyleft_review`` may be
    plain identifiers or ``"<license> WITH <exception>"`` terms.
    ``exceptions`` lists the ``WITH`` exceptions that are recognised.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "exceptions"):
            object.__setattr__(self, name, _folded(getattr(self, name)))

    def _lookup(self, term: str) -> str | None:
        key = term.casefold()
        if key in self.denylist:
            return "deny"
        if key in self.copyleft_review:
            return "review"
        if key in self.allowlist:
            return "allow"
        return None

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        if license_.exception is not None:
            combined = self._lookup(str(license_))
            if combined is not None:
                return combined, f"{license_} is {_LIST_NAMES[combined]}"
            if license_.exception.casefold() not in self.exceptions:
                return "deny", f"unknown license exception {license_.exception}"
        decision = self._lookup(license_.identifier)
        if decision is None:
            return "deny", f"{license_.identifier} is not on any policy list"
        return decision, f"{license_.identifier} is {_LIST_NAMES[decision]}"


_LIST_NAMES: dict[str, str] = {
    "allow": "allowlisted",
    "review": "copyleft and requires review",
    "deny": "denylisted",
}


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under *policy*."""
    if isinstance(expression, License):
        return policy.decide(expression)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(results, key=lambda result: _DECISION_RANK[result[0]])
    return max(results, key=lambda result: _DECISION_RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict on one component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every component is allowed."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    def _with(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with("deny")

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with("review")

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate ``{"name": ..., "license": ...}`` components against *policy*.

    A missing or malformed license expression denies the component.
    """
    decisions = []
    for component in components:
        name = component.get("name", "<unnamed>")
        text = component.get("license") or ""
        try:
            decision, reason = evaluate_expression(parse_expression(text), policy)
        except LicenseExpressionError as error:
            decision, reason = "deny", f"invalid license expression: {error}"
        decisions.append(ComponentDecision(name, text, decision, reason))
    return GateReport(tuple(decisions))
