"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest (a license plus an
exception), then ``AND``, then ``OR``; parentheses group.  Operators are the
upper-case keywords ``AND``, ``OR`` and ``WITH``.  Anything else -- a
lower-case ``and``, ``&&``, a stray parenthesis, an empty expression or a
missing operand -- raises :class:`LicenseExpressionError`, so a malformed
expression is never silently accepted.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy`.  Each license resolves to one :data:`DECISIONS` value:

- ``deny`` when it is on the denylist, or on no list at all (fail-closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

A ``license WITH exception`` pair is first looked up as a whole (so
``GPL-2.0-only WITH Classpath-exception-2.0`` may be allowed while bare
``GPL-2.0-only`` is denied) and otherwise falls back to the base license.
``OR`` lets the consumer pick the most permissive option and ``AND`` imposes
the most restrictive one.  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component whose expression cannot be parsed is denied with the
syntax error as its reason.  The gate passes only when every component is
allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
# Ordered from most to least permissive.
DECISIONS = (ALLOW, REVIEW, DENY)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally qualified by an exception."""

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
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = Union[License, And, Or]


def _render_operand(expression: Expression) -> str:
    return str(expression) if isinstance(expression, License) else f"({expression})"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


class _Parser:
    """Recursive-descent parser for the SPDX expression grammar.

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | identifier ["WITH" identifier]
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        if self._index < len(self._tokens):
            raise self._unexpected(self._tokens[self._index])
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self._advance()
            return expression
        identifier = self._identifier(token)
        if self._peek() == "WITH":
            self._advance()
            return License(identifier, self._identifier(self._advance()))
        return License(identifier)

    def _identifier(self, token: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        return token

    def _unexpected(self, token: str) -> LicenseExpressionError:
        if token == ")":
            return LicenseExpressionError("unbalanced closing parenthesis")
        return LicenseExpressionError(f"unknown operator {token!r}")


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; matching is case-insensitive and deny wins over review over allow."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def lookup(self, name: str) -> str | None:
        """Return the decision for an exact license name, or ``None`` if it is unlisted."""
        key = name.casefold()
        if key in self.deny:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allow:
            return ALLOW
        return None

    def decide(self, license_: License) -> tuple[str, str]:
        """Return the decision and its reason for a single license."""
        if license_.exception is not None:
            decision = self.lookup(str(license_))
            if decision is not None:
                return decision, f"{license_}: {_REASONS[decision]}"
        decision = self.lookup(license_.identifier)
        if decision is None:
            return DENY, f"{license_}: not on the allowlist"
        return decision, f"{license_}: {_REASONS[decision]}"


_REASONS = {
    ALLOW: "allowlisted",
    REVIEW: "copyleft, requires review",
    DENY: "denylisted",
}


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the per-license reasons behind it."""
    if isinstance(expression, License):
        decision, reason = policy.decide(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(results, key=lambda result: DECISIONS.index(result[0]))
    decision = max((result[0] for result in results), key=DECISIONS.index)
    return decision, tuple(reason for _, reasons in results for reason in reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate verdict."""

    components: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def decision(self) -> str:
        return max((c.decision for c in self.components), key=DECISIONS.index, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate each ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        raw = component.get("license")
        try:
            decision, reasons = evaluate_expression(parse_expression(raw), policy)  # type: ignore[arg-type]
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"malformed license expression: {error}",)
        decisions.append(
            ComponentDecision(
                name=name,
                version=version,
                expression=raw if isinstance(raw, str) else repr(raw),
                decision=decision,
                reasons=reasons,
            )
        )
    return GateReport(tuple(decisions))
