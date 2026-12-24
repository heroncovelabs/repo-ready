"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar:

    expression := and-expr ( "OR" and-expr )*
    and-expr   := with-expr ( "AND" with-expr )*
    with-expr  := primary ( "WITH" exception-id )?
    primary    := "(" expression ")" | license-id

so ``AND`` binds tighter than ``OR``, parentheses group and ``WITH`` attaches
an exception to a single license.  Operators are case-sensitive; anything
else between two operands (``and``, ``XOR``, ``/`` ...) is an unknown
operator.  Every malformed expression raises :class:`LicenseExpressionError`.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Entries are license ids (``MIT``) or full ``WITH`` terms
(``GPL-2.0-only WITH Classpath-exception-2.0``) and match case-insensitively;
a full term entry takes precedence over the bare license id.  For each key the
denylist wins over review, and review over the allowlist.  A license on none
of the lists is denied, so the gate fails closed.

An expression evaluates to the best decision among ``OR`` operands (the
consumer may choose) and the worst among ``AND`` operands (all apply), with
``allow < review < deny``.  :func:`evaluate_inventory` applies a policy to a
component inventory and returns one :class:`ComponentDecision` per component;
a missing or malformed license expression is denied.  The gate passes when no
component is denied; components needing review are listed separately.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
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
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)|(?P<bad>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally ``+`` (or later) and ``WITH`` an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    @property
    def license_key(self) -> str:
        return self.license_id + ("+" if self.or_later else "")

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_key
        return f"{self.license_key} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op, AndExpression) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op, OrExpression) for op in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _render_operand(operand: Expression, parent: type) -> str:
    if isinstance(operand, OrExpression) and parent is AndExpression:
        return f"({operand})"
    return str(operand)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # pragma: no cover - the pattern matches any non-space
            raise LicenseExpressionError(f"cannot tokenize at offset {position}")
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

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return expression

    def _unexpected(self, token: str) -> LicenseExpressionError:
        if token == ")":
            return LicenseExpressionError("unbalanced ')'")
        if token in _OPERATORS:
            return LicenseExpressionError(f"misplaced operator {token!r}")
        return LicenseExpressionError(f"unknown operator {token!r}")

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        operand = self._parse_primary()
        if self._peek() != "WITH":
            return operand
        self._index += 1
        if not isinstance(operand, LicenseTerm) or operand.exception is not None:
            raise LicenseExpressionError("WITH must follow a single license id")
        exception = self._next("an exception id")
        if exception in _OPERATORS or exception in ("(", ")") or exception.endswith("+"):
            raise LicenseExpressionError(f"invalid exception id {exception!r}")
        return LicenseTerm(operand.license_id, operand.or_later, exception)

    def _parse_primary(self) -> Expression:
        token = self._next("a license id or '('")
        if token == "(":
            expression = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license id, got {token!r}")
        if token.endswith("+"):
            return LicenseTerm(token[:-1], or_later=True)
        return LicenseTerm(token)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license ids or WITH terms."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, term: LicenseTerm) -> Verdict:
        keys = [str(term), term.license_key, term.license_id]
        for key in dict.fromkeys(keys):
            folded = key.casefold()
            if folded in self.deny:
                return Verdict(DENY, (f"{term}: denylisted ({key})",))
            if folded in self.copyleft_review:
                return Verdict(REVIEW, (f"{term}: copyleft, needs review ({key})",))
            if folded in self.allow:
                return Verdict(ALLOW, (f"{term}: allowlisted ({key})",))
        return Verdict(DENY, (f"{term}: not on any policy list",))


@dataclass(frozen=True)
class Verdict:
    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Evaluate an expression: OR takes the best operand, AND the worst."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        return policy.classify(expression)
    verdicts = [evaluate_expression(op, policy) for op in expression.operands]
    if isinstance(expression, OrExpression):
        return min(verdicts, key=lambda verdict: _RANK[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _RANK[verdict.decision])
    reasons = tuple(reason for verdict in verdicts for reason in verdict.reasons)
    return Verdict(worst.decision, reasons)


@dataclass(frozen=True)
class Component:
    name: str
    version: str = ""
    license: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)

    @property
    def passed(self) -> bool:
        return not self.denied


def _decide(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license:
        verdict = Verdict(DENY, ("no license declared",))
    else:
        try:
            verdict = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            verdict = Verdict(DENY, (f"invalid license expression: {error}",))
    return ComponentDecision(
        component.name, component.version, component.license, verdict.decision, verdict.reasons
    )


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to every component, sorted by name and version."""
    ordered = sorted(components, key=lambda c: (c.name, c.version))
    return GateReport(tuple(_decide(component, policy) for component in ordered))
