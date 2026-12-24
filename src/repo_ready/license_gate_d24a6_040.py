"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over this grammar
(``AND`` binds tighter than ``OR``; ``WITH`` binds tightest)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception-id)?
    primary   := license-id | "(" or_expr ")"

Operators must be written in upper case.  Anything else -- unknown operators
such as ``XOR``, lower-case operators, stray characters, unbalanced
parentheses, dangling operators -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Every license term gets one of the :data:`DECISIONS`:

- ``deny``: the term is on the denylist, or on no list at all (fail-closed);
- ``review``: the term is on the copyleft-review list;
- ``allow``: the term is on the allowlist.

A term ``X WITH Y`` is looked up as the full term first, then as ``X``, so a
policy can allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while
still reviewing plain ``GPL-2.0-only``.  When a term is on several lists the
strictest decision wins.  ``AND`` takes the strictest operand decision (all
terms apply) and ``OR`` the most lenient one (the consumer may choose).
Components with a missing or malformed expression are denied.  The gate passes
only when every component is allowed.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """``AND`` of two or more sub-expressions: all of them apply."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """``OR`` of two or more sub-expressions: any one of them may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = Union[LicenseTerm, Conjunction, Disjunction]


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
            raise LicenseExpressionError(f"unexpected character {offending!r} in {text!r}")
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
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(
                f"unknown operator or unexpected token {token!r} in {self._text!r}"
            )
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_with(self) -> Expression:
        primary = self._parse_primary()
        if self._peek() != "WITH":
            return primary
        self._advance()
        if not isinstance(primary, LicenseTerm):
            raise LicenseExpressionError(
                f"WITH must follow a license identifier in {self._text!r}"
            )
        exception = self._expect_identifier("exception identifier")
        return LicenseTerm(primary.identifier, exception)

    def _parse_primary(self) -> Expression:
        if self._peek() == "(":
            self._advance()
            expression = self._parse_or()
            if self._peek() != ")":
                raise LicenseExpressionError(f"missing ')' in {self._text!r}")
            self._advance()
            return expression
        return LicenseTerm(self._expect_identifier("license identifier"))

    def _expect_identifier(self, what: str) -> str:
        token = self._advance()
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, got {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists used by the gate; identifiers match case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_normalize(item) for item in getattr(self, name)))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.identifier]
        for candidate in candidates:
            key = _normalize(candidate)
            if key in self.denylist:
                return "deny", f"{candidate} is denylisted"
            if key in self.copyleft_review:
                return "review", f"{candidate} requires copyleft review"
            if key in self.allowlist:
                return "allow", f"{candidate} is allowlisted"
        return "deny", f"{term} is not covered by the policy"


def _normalize(identifier: str) -> str:
    return " ".join(identifier.split()).casefold()


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for a parsed expression under ``policy``."""
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide_term(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, Conjunction) else min
    decision = pick((result[0] for result in results), key=_DECISION_RANK.__getitem__)
    reasons = tuple(reason for result in results if result[0] == decision for reason in result[1])
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        expression = str(component.get("license") or "").strip()
        if not expression:
            decisions.append(ComponentDecision(name, expression, "deny", ("no license declared",)))
            continue
        try:
            parsed = parse_expression(expression)
        except LicenseExpressionError as error:
            decisions.append(
                ComponentDecision(name, expression, "deny", (f"malformed expression: {error}",))
            )
            continue
        decision, reasons = evaluate_expression(parsed, policy)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    counts = {decision: 0 for decision in DECISIONS}
    for item in decisions:
        counts[item.decision] += 1
    return GateReport(tuple(decisions), counts)
