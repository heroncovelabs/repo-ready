"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser that follows the SPDX
grammar: ``OR`` binds loosest, then ``AND``, then ``WITH`` (which applies to a
simple license identifier only), and parentheses group sub-expressions.

Malformed expressions and unknown operators fail closed by raising
:class:`SPDXSyntaxError` (or its subclass :class:`SPDXUnknownOperatorError`).

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "Component",
    "ComponentDecision",
    "Compound",
    "GateResult",
    "License",
    "LicensePolicy",
    "SPDXError",
    "SPDXSyntaxError",
    "SPDXUnknownOperatorError",
    "classify_license",
    "evaluate_expression",
    "evaluate_inventory",
    "gate",
    "license_ids",
    "parse_spdx_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

DEFAULT_COPYLEFT_IDS: tuple[str, ...] = (
    "AGPL-3.0-only",
    "AGPL-3.0-or-later",
    "GPL-2.0-only",
    "GPL-2.0-or-later",
    "GPL-3.0",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "LGPL-2.1-only",
    "LGPL-3.0-only",
    "MPL-2.0",
)

_MAX_DEPTH = 64
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+:\-]*")
_WS_RE = re.compile(r"\s*")


class SPDXError(ValueError):
    """Base error for SPDX expression handling."""


class SPDXSyntaxError(SPDXError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


class SPDXUnknownOperatorError(SPDXSyntaxError):
    """Raised when an expression uses an operator that is not SPDX."""


@dataclass(frozen=True)
class License:
    """A simple license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class Compound:
    """A binary ``AND`` or ``OR`` node."""

    op: str
    left: "Node"
    right: "Node"


Node = Union[License, Compound]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while True:
        pos = _WS_RE.match(text, pos).end()
        if pos >= len(text):
            return tokens
        char = text[pos]
        if char in "()":
            tokens.append(char)
            pos += 1
            continue
        match = _IDENT_RE.match(text, pos)
        if match is None:
            raise SPDXSyntaxError(f"invalid character {char!r} at position {pos}")
        tokens.append(match.group(0))
        pos = match.end()


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    @staticmethod
    def _unexpected(token: str | None) -> SPDXSyntaxError:
        if token is None:
            return SPDXSyntaxError("unexpected end of license expression")
        if token in "()" or token in _OPERATORS:
            return SPDXSyntaxError(f"unexpected token {token!r}")
        return SPDXUnknownOperatorError(f"unknown operator or identifier {token!r}")

    def parse(self) -> Node:
        node = self._or(0)
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return node

    def _or(self, depth: int) -> Node:
        node = self._and(depth)
        while self._peek() == "OR":
            self._advance()
            node = Compound("OR", node, self._and(depth))
        return node

    def _and(self, depth: int) -> Node:
        node = self._atom(depth)
        while self._peek() == "AND":
            self._advance()
            node = Compound("AND", node, self._atom(depth))
        return node

    def _atom(self, depth: int) -> Node:
        token = self._peek()
        if token == "(":
            if depth + 1 > _MAX_DEPTH:
                raise SPDXSyntaxError("license expression nested too deeply")
            self._advance()
            node = self._or(depth + 1)
            if self._peek() != ")":
                raise self._unexpected(self._peek())
            self._advance()
            return node
        if token is None or token in "()" or token in _OPERATORS:
            raise self._unexpected(token)
        self._advance()
        exception = None
        if self._peek() == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc in "()" or exc in _OPERATORS:
                raise self._unexpected(exc)
            exception = self._advance()
        return License(token, exception)


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into a tree of :class:`License` and :class:`Compound` nodes.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`SPDXUnknownOperatorError` for non-SPDX operators.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise SPDXSyntaxError("empty license expression")
    return _Parser(tokens).parse()


def license_ids(node: Node) -> list[str]:
    """Return every license identifier in the tree, in source order."""
    if isinstance(node, License):
        return [node.license_id]
    return license_ids(node.left) + license_ids(node.right)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist / denylist / copyleft-review policy. Matching is case-insensitive."""

    allowlist: tuple[str, ...] = ()
    denylist: tuple[str, ...] = ()
    copyleft: tuple[str, ...] = field(default=DEFAULT_COPYLEFT_IDS)

    def _lower(self, ids: tuple[str, ...]) -> frozenset[str]:
        return frozenset(item.lower() for item in ids)


def classify_license(license_id: str, policy: LicensePolicy) -> str:
    """Classify one license identifier as ALLOW, REVIEW or DENY.

    Order: denylist, then copyleft review, then allowlist. Anything not
    explicitly allowlisted is denied (fail-closed).
    """
    key = license_id.lower()
    if key in policy._lower(policy.denylist):
        return DENY
    if key in policy._lower(policy.copyleft):
        return REVIEW
    if key in policy._lower(policy.allowlist):
        return ALLOW
    return DENY


def _evaluate(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, License):
        if node.exception is not None and node.exception.lower() in policy._lower(policy.denylist):
            return DENY
        return classify_license(node.license_id, policy)
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    if node.op == "AND":
        if DENY in (left, right):
            return DENY
        if REVIEW in (left, right):
            return REVIEW
        return ALLOW
    if ALLOW in (left, right):
        return ALLOW
    if REVIEW in (left, right):
        return REVIEW
    return DENY


def evaluate_expression(text: str, policy: LicensePolicy) -> str:
    """Parse ``text`` and return ALLOW, REVIEW or DENY under ``policy``."""
    return _evaluate(parse_spdx_expression(text), policy)


@dataclass(frozen=True)
class Component:
    """A dependency with its SPDX license expression."""

    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """Per-component policy decision."""

    name: str
    license_expression: str
    decision: str


@dataclass(frozen=True)
class GateResult:
    """Outcome of the gate: passes only when every component is ALLOW."""

    passed: bool
    decisions: tuple[ComponentDecision, ...]

    @property
    def violations(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def evaluate_inventory(components, policy: LicensePolicy) -> list[ComponentDecision]:
    """Return one decision per component. Malformed expressions raise SPDXSyntaxError."""
    return [
        ComponentDecision(c.name, c.license_expression, evaluate_expression(c.license_expression, policy))
        for c in components
    ]


def gate(components, policy: LicensePolicy) -> GateResult:
    """Evaluate an inventory and pass only if every component is allowed."""
    decisions = tuple(evaluate_inventory(components, policy))
    return GateResult(passed=all(d.decision == ALLOW for d in decisions), decisions=decisions)
