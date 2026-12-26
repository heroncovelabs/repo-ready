"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | license ["WITH" exception]

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override the
precedence.  Operators are case-sensitive as in the SPDX specification, so
``and`` or ``XOR`` are rejected.  Any malformed input raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license term resolves to ``allow``, ``review`` or ``deny``:

- a license on the denylist is ``deny``;
- a ``WITH`` exception not in ``allowed_exceptions`` is ``deny``;
- a license on the copyleft-review list is ``review``;
- a license on the allowlist is ``allow``;
- anything else is ``deny`` (fail-closed).

``AND`` takes the worst decision of its operands and ``OR`` the best one.  A
component whose license is missing or malformed is denied.  Identifiers match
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

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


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
class And:
    """Conjunction: every operand applies."""

    left: Expression
    right: Expression


@dataclass(frozen=True)
class Or:
    """Disjunction: the licensee may choose any operand."""

    left: Expression
    right: Expression


Expression = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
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

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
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
        expression = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            expression = Or(expression, self._and_expr())
        return expression

    def _and_expr(self) -> Expression:
        expression = self._primary()
        while self._peek() == "AND":
            self._index += 1
            expression = And(expression, self._primary())
        return expression

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._or_expr()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._index += 1
            return expression
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next(), "exception identifier")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be uppercase")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(text)).parse()


def _fold(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review license sets."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _fold(getattr(self, name)))

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        identifier = term.identifier.casefold()
        if identifier in self.denylist:
            return "deny", f"{term.identifier} is denylisted"
        if term.exception is not None and term.exception.casefold() not in self.allowed_exceptions:
            return "deny", f"exception {term.exception} is not allowed"
        if identifier in self.copyleft_review:
            return "review", f"{term} requires copyleft review"
        if identifier in self.allowlist:
            return "allow", f"{term} is allowlisted"
        return "deny", f"{term.identifier} is not allowlisted"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons supporting it."""
    if isinstance(expression, License):
        decision, reason = policy.decide(expression)
        return decision, (reason,)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    if left[0] == right[0]:
        return left[0], left[1] + right[1]
    pick = max if isinstance(expression, And) else min
    return pick(left, right, key=lambda result: _DECISION_RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    components: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((_DECISION_RANK[c.decision] for c in self.components), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        raw = component.get("license")
        text = raw if isinstance(raw, str) else ""
        try:
            decision, reasons = evaluate_expression(parse_expression(text), policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, text, decision, reasons))
    return GateReport(tuple(decisions))
