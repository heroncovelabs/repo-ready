"""Evaluate SPDX license expressions and gate a dependency inventory on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser for the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
case-sensitive as the SPDX specification requires; a lowercase operator, an
unknown operator word (``XOR``), a stray symbol, an unbalanced parenthesis or
a missing operand raises :class:`LicenseExpressionError` -- an expression is
never partially accepted.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy` with the outcomes of :data:`DECISIONS`, ordered from
least to most restrictive.  Each license term is decided on its own:

1. ``deny`` when the license, or the full ``license WITH exception`` term, is
   on the denylist;
2. ``allow`` when the full ``license WITH exception`` term is allowlisted, so
   an exception can clear a copyleft license;
3. ``review`` when the license is on the copyleft-review list;
4. ``allow`` when the license is allowlisted;
5. ``deny`` otherwise: an unlisted license fails closed.

``OR`` lets the consumer pick the least restrictive operand and ``AND``
imposes the most restrictive one.  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component with a missing or
malformed license expression is denied with the parse error as its reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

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

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"(?P<space>\s+)|(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>.)")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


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
    """Both operands apply."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.lastgroup == "bad":
            raise LicenseExpressionError(
                f"unexpected character {match.group()!r} at position {match.start()}"
            )
        if match.lastgroup != "space":
            tokens.append(match.group())
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._index += 1
        return token

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._peek() == "AND":
            self._index += 1
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() == "WITH":
            self._index += 1
            exception = self._identifier(self._next("an exception"), "exception")
            if exception.endswith("+"):
                raise LicenseExpressionError(f"exception {exception!r} cannot end with '+'")
            return License(identifier, exception)
        return License(identifier)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators are uppercase")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX ids or ``license WITH exception`` terms."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_license(self, term: License) -> tuple[str, str]:
        """Return the decision and its reason for a single license term."""
        base = term.identifier.casefold()
        full = str(term).casefold()
        if full in self.denylist or base in self.denylist:
            return DENY, f"{term} is denylisted"
        if term.exception is not None and full in self.allowlist:
            return ALLOW, f"{term} is allowlisted"
        if base in self.copyleft_review:
            return REVIEW, f"{term} is copyleft and needs review"
        if base in self.allowlist:
            return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not allowlisted"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``node`` and the reasons that determined it."""
    if isinstance(node, License):
        decision, reason = policy.decide_license(node)
        return decision, (reason,)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    if isinstance(node, Or):
        return min(left, right, key=lambda outcome: _RANK[outcome[0]])
    if left[0] == right[0]:
        return left[0], left[1] + right[1]
    return max(left, right, key=lambda outcome: _RANK[outcome[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only when every one is allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The most restrictive decision across all components."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide each ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        try:
            decision, reasons = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(
            ComponentDecision(name, version, str(expression), decision, reasons)
        )
    return GateReport(tuple(decisions))
