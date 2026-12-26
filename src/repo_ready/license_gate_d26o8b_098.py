"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``, parentheses group)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception-id)?
    primary   := "(" or_expr ")" | license-id

Anything outside the grammar -- unbalanced parentheses, dangling or unknown
operators such as ``XOR`` or ``&``, empty input -- raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy`.  Each license term is decided as:

- ``deny`` when it is on the denylist, or on no list at all (fail closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

A term ``X WITH E`` is first looked up as the whole term, then as ``X``, so a
policy can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while still
denying plain ``GPL-2.0-only``.  ``OR`` lets the consumer pick the best
option and ``AND`` imposes the worst one, ordered ``allow < review < deny``.
A component whose expression is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Compound",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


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
class Compound:
    """An ``AND`` or ``OR`` of two or more sub-expressions."""

    operator: str
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        parts = (f"({op})" if isinstance(op, Compound) else str(op) for op in self.operands)
        return f" {self.operator} ".join(parts)


Expression = Union[License, Compound]


def _tokenize(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _or_expr(self) -> Expression:
        return self._compound("OR", self._and_expr)

    def _and_expr(self) -> Expression:
        return self._compound("AND", self._with_expr)

    def _compound(self, operator: str, operand) -> Expression:
        operands = [operand()]
        while self._peek() == operator:
            self._pos += 1
            operands.append(operand())
        return operands[0] if len(operands) == 1 else Compound(operator, tuple(operands))

    def _with_expr(self) -> Expression:
        primary = self._primary()
        if self._peek() != "WITH":
            return primary
        self._pos += 1
        if not isinstance(primary, License):
            raise LicenseExpressionError("WITH must follow a single license identifier")
        return License(primary.identifier, self._identifier("license exception"))

    def _primary(self) -> Expression:
        if self._peek() == "(":
            self._pos += 1
            expression = self._or_expr()
            token = self._next("')'")
            if token != ")":
                raise LicenseExpressionError(f"expected ')' but found {token!r}")
            return expression
        return License(self._identifier("license identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {expected} but found {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists matched case-insensitively against license terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, frozenset(item.casefold() for item in getattr(self, name)))

    def decide(self, license: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(license).casefold(), license.identifier.casefold()]
        for candidate in dict.fromkeys(candidates):
            if candidate in self.deny:
                return DENY, f"{license} is denylisted"
            if candidate in self.copyleft_review:
                return REVIEW, f"{license} requires copyleft review"
            if candidate in self.allow:
                return ALLOW, f"{license} is allowlisted"
        return DENY, f"{license} is not on the allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons that drove it."""
    if isinstance(expression, License):
        decision, reason = policy.decide(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if expression.operator == "OR":
        return min(results, key=lambda result: _SEVERITY[result[0]])
    decision = max((result[0] for result in results), key=_SEVERITY.__getitem__)
    reasons = tuple(reason for result in results if result[0] == decision for reason in result[1])
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((d.decision for d in self.decisions), key=_SEVERITY.__getitem__, default=ALLOW)
        return {ALLOW: "pass", REVIEW: "review", DENY: "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component of ``components`` (``name`` and ``license`` keys)."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        text = component.get("license")
        try:
            decision, reasons = evaluate_expression(parse_expression(text), policy)  # type: ignore[arg-type]
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, text if isinstance(text, str) else "", decision, reasons))
    return GateReport(tuple(decisions))
