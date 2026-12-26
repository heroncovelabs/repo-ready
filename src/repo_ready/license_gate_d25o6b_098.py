"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``, ``WITH`` tighter than both)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception-id)?
    primary   := "(" or_expr ")" | license-id

As in the SPDX specification, ``WITH`` only applies to a single license
identifier and operators are upper case.  Anything else -- an unknown or
lower-case operator, a stray parenthesis, an invalid character, an empty
expression -- raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license term gets one of the :data:`VERDICTS`: ``deny`` if denylisted,
``review`` if it needs copyleft review, ``allow`` if allowlisted, and ``deny``
for anything not listed (fail-closed).  When an identifier appears in several
lists the strictest one wins.  A term with an exception such as
``GPL-2.0-only WITH Classpath-exception-2.0`` is first looked up as a whole,
then by its bare license identifier.  ``AND`` takes the strictest verdict of
its operands and ``OR`` the most lenient one.  A component whose expression
does not parse is denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "VERDICTS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

#: Verdicts ordered from most lenient to strictest.
VERDICTS: tuple[str, ...] = ("allow", "review", "deny")

_VERDICT_RANK: dict[str, int] = {verdict: rank for rank, verdict in enumerate(VERDICTS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*(?::[A-Za-z0-9.\-]+)?\+?")
_TOKEN = re.compile(r"[()]|[^\s()]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with an exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_operand_str(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_operand_str(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _operand_str(operand: Expression) -> str:
    return str(operand) if isinstance(operand, License) else f"({operand})"


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens: list[str] = _TOKEN.findall(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator or unexpected token {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        primary = self._primary()
        if self._peek() != "WITH":
            return primary
        if not isinstance(primary, License):
            raise LicenseExpressionError("WITH must follow a single license identifier")
        self._index += 1
        exception = self._identifier(self._next("an exception identifier"))
        return License(primary.identifier, exception)

    def _primary(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token == "(":
            expression = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        return License(self._identifier(token))

    def _identifier(self, token: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected an identifier, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operators must be upper case, got {token!r}")
        if _IDENTIFIER.fullmatch(token) is None:
            raise LicenseExpressionError(f"invalid identifier {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def evaluate(expression: Expression, is_acceptable: Callable[[License], bool]) -> bool:
    """Return whether ``expression`` is satisfied when ``is_acceptable`` judges each license."""
    if isinstance(expression, License):
        return is_acceptable(expression)
    if isinstance(expression, And):
        return all(evaluate(operand, is_acceptable) for operand in expression.operands)
    return any(evaluate(operand, is_acceptable) for operand in expression.operands)


def _fold(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _fold(self.allowed))
        object.__setattr__(self, "denied", _fold(self.denied))
        object.__setattr__(self, "copyleft_review", _fold(self.copyleft_review))

    def judge(self, term: License) -> tuple[str, str]:
        """Return ``(verdict, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.identifier.casefold())
        for key in keys:
            if key in self.denied:
                return "deny", f"{term} is denylisted"
            if key in self.copyleft_review:
                return "review", f"{term} requires copyleft review"
            if key in self.allowed:
                return "allow", f"{term} is allowlisted"
        return "deny", f"{term} is not on the allowlist"


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The policy verdict for one component and why it was reached."""

    component: Component
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The strictest verdict across all components (``allow`` when empty)."""
        return max((d.verdict for d in self.decisions), key=_VERDICT_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def _judge_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(expression, License):
        verdict, reason = policy.judge(expression)
        return verdict, (reason,)
    outcomes = [_judge_expression(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, And) else min
    verdict = pick((v for v, _ in outcomes), key=_VERDICT_RANK.__getitem__)
    if isinstance(expression, Or):
        return verdict, next(reasons for v, reasons in outcomes if v == verdict)
    return verdict, tuple(reason for v, reasons in outcomes if v == verdict for reason in reasons)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; malformed expressions are denied."""
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", (f"malformed license expression: {error}",))
    verdict, reasons = _judge_expression(expression, policy)
    return ComponentDecision(component, verdict, reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory against ``policy``."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
