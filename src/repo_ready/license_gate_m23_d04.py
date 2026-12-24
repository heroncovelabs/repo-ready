"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Operators are accepted in all upper or all lower case, as SPDX allows.  Any
malformed input -- an empty expression, unbalanced parentheses, an invalid
character, a dangling operator or an unknown operator such as ``XOR`` --
raises :class:`LicenseExpressionError`; the parser never guesses.

:func:`evaluate_inventory` checks components against a
:class:`LicensePolicy`.  Each license term is decided as follows, first
looking up the full ``license WITH exception`` term and then the bare
license (identifiers match case-insensitively):

- on the denylist: ``deny``;
- on the copyleft-review list: ``review``;
- on the allowlist: ``allow``;
- unlisted: ``deny`` (fail-closed).

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one, since the consumer may pick any alternative.  A
component with a missing or malformed license expression is denied.  The
gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH", "and", "or", "with"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")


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
    """All operands apply."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.upper() == operator and token in _OPERATORS:
            self._index += 1
            return True
        return False

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._accept("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._term()]
        while self._accept("AND"):
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Node:
        token = self._peek()
        if token == "(":
            self._advance()
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            return node
        identifier = self._identifier("license identifier")
        exception = self._identifier("exception identifier") if self._accept("WITH") else None
        return License(identifier, exception)

    def _identifier(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {expected}, got {token!r}")
        return self._advance()


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``license WITH exception`` terms) per policy list."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_normalize(t) for t in getattr(self, name)))

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(license_)]
        if license_.exception is not None:
            keys.append(license_.identifier)
        for key in keys:
            normalized = _normalize(key)
            if normalized in self.denied:
                return "deny", f"{key} is denied"
            if normalized in self.copyleft_review:
                return "review", f"{key} requires copyleft review"
            if normalized in self.allowed:
                return "allow", f"{key} is allowed"
        return "deny", f"{license_} is not on the allowlist"


def _normalize(term: str) -> str:
    return " ".join(term.split()).casefold()


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for a parsed expression under ``policy``."""
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, And):
        decision = max((d for d, _ in results), key=_RANK.__getitem__)
        reasons = tuple(r for d, rs in results if d == decision for r in rs)
        return decision, reasons
    return min(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The most restrictive component decision (``allow`` when empty)."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component under ``policy``."""
    decisions = []
    for component in components:
        name = component.get("name", "")
        expression = component.get("license") or ""
        if not expression.strip():
            decisions.append(ComponentDecision(name, expression, "deny", ("no license declared",)))
            continue
        try:
            decision, reasons = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return GateReport(tuple(decisions))
