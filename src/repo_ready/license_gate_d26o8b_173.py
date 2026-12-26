"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license_id [ "WITH" exception_id ]
                | "(" expression ")"

``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
are case-sensitive, as the SPDX specification recommends; anything else in
operator position (``XOR``, ``and``, a second identifier, ...) is rejected.
Every malformed input raises :class:`LicenseExpressionError` so callers fail
closed instead of guessing.

:func:`evaluate` answers whether an expression can be satisfied with a set of
accepted licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` to a component inventory and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.

Policy lookups are case-insensitive.  A ``license WITH exception`` term is
first looked up as the full term (so ``"GPL-2.0-only WITH
Classpath-exception-2.0"`` can be allowed on its own) and otherwise falls back
to its base license.  Each term is classified as ``deny`` (denylist),
``review`` (copyleft-review list), ``allow`` (allowlist) or, when it is on no
list, ``deny``.  ``OR`` picks the most favourable option and ``AND`` the least
favourable one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX license expression."""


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
    """All operands must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(
            f"({operand})" if isinstance(operand, Or) else str(operand) for operand in self.operands
        )


@dataclass(frozen=True)
class Or:
    """At least one operand must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Expression = Union[License, And, Or]


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _TOKEN_RE.findall(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license identifier")
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception identifier"), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


def _lookup_keys(term: License) -> tuple[str, ...]:
    if term.exception is None:
        return (term.identifier.casefold(),)
    return (str(term).casefold(), term.identifier.casefold())


def evaluate(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfied using only ``accepted`` licenses.

    An accepted entry is a license identifier or a full ``license WITH
    exception`` term; a bare identifier also accepts it with any exception.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {entry.casefold() for entry in accepted}

    def satisfied(current: Expression) -> bool:
        if isinstance(current, License):
            return any(key in accepted_keys for key in _lookup_keys(current))
        if isinstance(current, And):
            return all(satisfied(operand) for operand in current.operands)
        return any(satisfied(operand) for operand in current.operands)

    return satisfied(node)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists applied by :func:`evaluate_inventory`."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            values = frozenset(entry.casefold() for entry in getattr(self, name))
            object.__setattr__(self, name, values)

    def classify(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        for key in _lookup_keys(term):
            if key in self.deny:
                return DENY, f"{term} is on the denylist"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allow:
                return ALLOW, f"{term} is on the allowlist"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The least favourable component decision (``allow`` when empty)."""
        return max(
            (component.decision for component in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(component for component in self.decisions if component.decision == decision)


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    outcomes = [_decide(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(outcomes, key=lambda outcome: _DECISION_RANK[outcome[0]])
    worst = max((decision for decision, _ in outcomes), key=_DECISION_RANK.__getitem__)
    reasons = tuple(reason for decision, found in outcomes if decision == worst for reason in found)
    return worst, reasons


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Apply ``policy`` to components given as ``name``/``version``/``license`` mappings.

    A missing or malformed license expression denies the component.
    """
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license") or ""
        try:
            decision, reasons = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, version, str(expression), decision, reasons))
    return GateReport(tuple(decisions))
