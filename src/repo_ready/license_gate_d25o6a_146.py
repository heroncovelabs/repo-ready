"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

Operators must be written in upper case.  Anything else that does not fit the
grammar -- unbalanced parentheses, dangling or unknown operators, stray
characters -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component of a dependency inventory
against a :class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Every license in an expression is
decided as follows, matching identifiers case-insensitively and trying the
full ``license WITH exception`` form before the bare license:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (fail closed).

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient one.  A component whose expression does not parse is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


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
class Conjunction:
    """``left AND right``."""

    left: Expression
    right: Expression


@dataclass(frozen=True)
class Disjunction:
    """``left OR right``."""

    left: Expression
    right: Expression


Expression = Union[License, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[:1]
            raise LicenseExpressionError(f"unexpected character {offending!r} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._index < len(self._tokens):
            raise self._error(f"unexpected token {self._tokens[self._index]!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise self._error("unexpected end of expression")
        self._index += 1
        return token

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._text!r}")

    def _parse_or(self) -> Expression:
        expression = self._parse_and()
        while self._peek() == "OR":
            self._advance()
            expression = Disjunction(expression, self._parse_and())
        return expression

    def _parse_and(self) -> Expression:
        expression = self._parse_primary()
        while self._peek() == "AND":
            self._advance()
            expression = Conjunction(expression, self._parse_primary())
        return expression

    def _parse_primary(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            if self._advance() != ")":
                raise self._error("expected ')'")
            return expression
        identifier = self._expect_identifier(token)
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        return License(identifier, self._expect_identifier(self._advance()))

    def _expect_identifier(self, token: str) -> str:
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise self._error(f"expected a license identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX identifiers or ``license WITH exception``."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(
            allowlist=frozenset(_normalize(entry) for entry in allowlist),
            denylist=frozenset(_normalize(entry) for entry in denylist),
            copyleft_review=frozenset(_normalize(entry) for entry in copyleft_review),
        )

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license."""
        keys = [_normalize(str(license_))]
        if license_.exception is not None:
            keys.append(_normalize(license_.identifier))
        for key in keys:
            if key in self.denylist:
                return "deny", f"{license_} is denylisted"
            if key in self.copyleft_review:
                return "review", f"{license_} requires copyleft review"
            if key in self.allowlist:
                return "allow", f"{license_} is allowlisted"
        return "deny", f"{license_} is not on the allowlist"


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons that determined it."""
    if isinstance(expression, License):
        decision, reason = policy.decide(expression)
        return decision, (reason,)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    if isinstance(expression, Disjunction):
        return min(left, right, key=lambda outcome: _DECISION_RANK[outcome[0]])
    decision = max(left[0], right[0], key=_DECISION_RANK.__getitem__)
    reasons = tuple(reason for outcome in (left, right) if outcome[0] == decision for reason in outcome[1])
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``pass``, ``review`` or ``fail``, from the strictest component decision."""
        worst = max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(components: Iterable[tuple[str, str]], policy: LicensePolicy) -> GateReport:
    """Evaluate ``(name, license_expression)`` pairs against ``policy``."""
    decisions = []
    for name, expression in components:
        try:
            decision, reasons = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))
