"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows SPDX precedence: ``WITH`` binds tightest, then ``AND``, then ``OR``,
and parentheses group.  Operators are case-sensitive; anything that is not a
well-formed expression -- an unknown operator such as ``XOR`` or ``&``,
unbalanced parentheses, a dangling operator or an empty string -- raises
:class:`LicenseExpressionError` instead of being guessed at.

:func:`evaluate_expression` answers whether an expression is satisfiable
with a set of accepted licenses.  :func:`evaluate_inventory` gates a
component inventory against a :class:`LicensePolicy`: every license term is
classified ``allow`` (allowlisted), ``review`` (copyleft needing legal
review) or ``deny`` (denylisted or unknown), ``OR`` picks the best option,
``AND`` the worst, and a component whose license is missing or malformed is
denied.  Policy entries match case-insensitively; a full ``"<id> WITH
<exception>"`` entry takes precedence over the bare license id.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "classify_expression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None

    def __str__(self) -> str:
        return f"{self.id} WITH {self.exception}" if self.exception else self.id


@dataclass(frozen=True)
class And:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        # Always matches: the remaining text is non-blank and ``bad`` takes any character.
        match = _TOKEN_RE.match(text, pos)
        assert match is not None
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._next()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._primary()
        while self._peek() == "AND":
            self._next()
            node = And(node, self._primary())
        return node

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() == "WITH":
            self._next()
            exception = self._identifier(self._next(), "exception identifier")
            return License(license_id, exception)
        return License(license_id)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfiable using only ``accepted`` licenses.

    A term with an exception is accepted when either its full ``"<id> WITH
    <exception>"`` form or its bare id is accepted.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {item.casefold() for item in accepted}

    def walk(current: Node) -> bool:
        if isinstance(current, And):
            return walk(current.left) and walk(current.right)
        if isinstance(current, Or):
            return walk(current.left) or walk(current.right)
        return str(current).casefold() in accepted_keys or current.id.casefold() in accepted_keys

    return walk(node)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of license identifiers."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(item.casefold() for item in getattr(self, name)))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        for key in (str(term).casefold(), term.id.casefold()):
            if key in self.denylist:
                return DENY, f"{term} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term} is copyleft and requires review"
            if key in self.allowlist:
                return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not in any policy list"


def classify_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return the ``(decision, reason)`` for an expression under ``policy``.

    ``OR`` takes the most permissive operand and ``AND`` the most restrictive.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return policy.classify(node)
    left = classify_expression(node.left, policy)
    right = classify_expression(node.right, policy)
    pick = min if isinstance(node, Or) else max
    return pick(left, right, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_inventory(components: Sequence[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Gate each ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        raw = component.get("license")
        license_text = raw if isinstance(raw, str) else ""
        try:
            decision, reason = classify_expression(license_text, policy)
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        decisions.append(ComponentDecision(name, version, license_text, decision, reason))
    return GateReport(tuple(decisions))
