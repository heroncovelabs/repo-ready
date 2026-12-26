"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

.. code-block:: text

    expression := and-expr ("OR" and-expr)*
    and-expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license-id ["WITH" exception-id]

``AND`` binds tighter than ``OR``, and parentheses may nest arbitrarily.
Operators are case-sensitive upper case, as in the SPDX specification.  Any
malformed input -- an unknown operator such as ``XOR`` or ``and``, an invalid
character, an unbalanced parenthesis, a dangling operator -- raises
:class:`LicenseExpressionError`; nothing is ever guessed.

:func:`evaluate_components` applies a :class:`LicensePolicy` to an inventory
of components and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Every license term (a license id,
optionally ``WITH`` an exception) is classified as:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (fail-closed: unlisted licenses are not accepted).

A policy entry may be a bare id (``GPL-2.0-only``) or a full term
(``GPL-2.0-only WITH Classpath-exception-2.0``); a full-term entry takes
precedence over the bare id, so an exception can be allowed on its own.
Within one kind of match, deny beats review beats allow.  Matching is
case-insensitive.

``AND`` requires every operand to be acceptable, so it takes the worst
decision of its operands; ``OR`` lets the consumer pick, so it takes the best.
Components with a missing or malformed expression are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+)|(?P<bad>\S))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX license expression."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_format_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_format_operand(operand) for operand in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _format_operand(operand: Expression) -> str:
    if isinstance(operand, LicenseTerm):
        return str(operand)
    return f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"invalid character {match.group('bad')!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over a token list."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._text!r}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._parse_or()
            token = self._next("')'")
            if token != ")":
                raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
            return expression
        license_id = self._check_id(token, _LICENSE_ID_RE, "license")
        exception = None
        if self._peek() == "WITH":
            self._index += 1
            exception = self._check_id(self._next("an exception"), _EXCEPTION_ID_RE, "exception")
        return LicenseTerm(license_id, exception)

    def _check_id(self, token: str, pattern: re.Pattern[str], kind: str) -> str:
        if token in _OPERATORS or not pattern.fullmatch(token):
            raise LicenseExpressionError(f"expected {kind} id, got {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {text!r}")
    return _Parser(text).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return "deny", f"{term} is denylisted"
            if key in self.copyleft_review:
                return "review", f"{term} is copyleft and requires review"
            if key in self.allowlist:
                return "allow", f"{term} is allowlisted"
        return "deny", f"{term} is not allowlisted"


def _evaluate(expression: Expression, policy: LicensePolicy) -> tuple[str, list[str]]:
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.classify(expression)
        return decision, [reason]
    results = [_evaluate(operand, policy) for operand in expression.operands]
    if isinstance(expression, AndExpression):
        worst = max(_DECISION_RANK[decision] for decision, _ in results)
        decision = DECISIONS[worst]
        reasons = [reason for d, rs in results if d == decision for reason in rs]
        return decision, reasons
    return min(results, key=lambda result: _DECISION_RANK[result[0]])


def evaluate_expression(text: str, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Return ``(decision, reasons)`` for an SPDX expression under *policy*.

    Raises :class:`LicenseExpressionError` if *text* is malformed.
    """
    return _evaluate(parse_expression(text), policy)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str | None
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component."""

    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if all are ``allow``."""

    decisions: tuple[ComponentDecision, ...]

    def __iter__(self) -> Iterator[ComponentDecision]:
        return iter(self.decisions)

    def with_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)


def evaluate_components(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component against *policy*, failing closed on bad input."""
    decisions = []
    for component in components:
        if not component.license or not component.license.strip():
            decision, reasons = "deny", ["no license declared"]
        else:
            try:
                decision, reasons = evaluate_expression(component.license, policy)
            except LicenseExpressionError as error:
                decision, reasons = "deny", [f"malformed license expression: {error}"]
        decisions.append(ComponentDecision(component, decision, tuple(reasons)))
    return GateReport(tuple(decisions))
