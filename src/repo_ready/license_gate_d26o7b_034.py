"""SPDX license expression evaluator and dependency license policy gate.

``parse_expression`` is a recursive-descent parser for SPDX expressions with
``OR`` (lowest precedence), ``AND``, ``WITH`` (tightest) and parentheses.
Anything malformed, including unknown operators, raises
:class:`LicenseExpressionError` (fail-closed).

``evaluate_expression`` reduces an expression to a decision under a
:class:`LicensePolicy`: ``OR`` picks the best branch, ``AND`` the worst.
Decisions are ``allow``, ``review`` (copyleft needing manual review) and
``deny``.  A license that is on no list is denied.  Only the standard
library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentResult",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?))")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None


@dataclass(frozen=True)
class BinOp:
    op: str  # "AND" or "OR"
    left: object
    right: object


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(
                f"unexpected character at offset {pos}: {text[pos:].strip()[:1]!r}"
            )
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> str:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.with_expr()
        while self.peek() == "AND":
            self.take()
            node = BinOp("AND", node, self.with_expr())
        return node

    def with_expr(self):
        grouped = self.peek() == "("
        node = self.atom()
        if self.peek() == "WITH":
            if grouped or not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a license id")
            self.take()
            exc = self.peek()
            if exc is None or exc in _OPERATORS or exc in ("(", ")"):
                raise LicenseExpressionError("WITH requires an exception id")
            self.take()
            if exc.endswith("+"):
                raise LicenseExpressionError("exception id may not end with '+'")
            node = License(node.id, exc)
        return node

    def atom(self):
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        if tok == "(":
            self.take()
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.take()
            return node
        if tok == ")":
            raise LicenseExpressionError("unbalanced closing parenthesis")
        if tok in _OPERATORS:
            raise LicenseExpressionError(f"operator {tok!r} where a license id was expected")
        if tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operators must be upper case: {tok!r}")
        self.take()
        return License(tok)


def parse_expression(text: str):
    """Parse an SPDX expression into a tree of ``License``/``BinOp`` nodes."""
    return _Parser(_tokenize(text)).parse()


class LicensePolicy:
    """Allow/deny/copyleft-review lists of license ids (case-insensitive).

    Precedence for a single license: deny, then copyleft review, then allow.
    A copyleft license used ``WITH`` an exception in ``allowed_exceptions`` is
    allowed.  Unlisted licenses are denied.
    """

    def __init__(self, allow=(), deny=(), copyleft=(), allowed_exceptions=()) -> None:
        self.allow = frozenset(i.lower() for i in allow)
        self.deny = frozenset(i.lower() for i in deny)
        self.copyleft = frozenset(i.lower() for i in copyleft)
        self.allowed_exceptions = frozenset(i.lower() for i in allowed_exceptions)

    def decide_license(self, lic: License) -> tuple[str, str]:
        key = lic.id.lower()
        base = key[:-1] if key.endswith("+") else key
        name = lic.id if lic.exception is None else f"{lic.id} WITH {lic.exception}"
        if key in self.deny or base in self.deny:
            return DENY, f"{name} is denied"
        if key in self.copyleft or base in self.copyleft:
            if lic.exception is not None and lic.exception.lower() in self.allowed_exceptions:
                return ALLOW, f"{name}: exception permitted"
            return REVIEW, f"{name} is copyleft and needs review"
        if key in self.allow or base in self.allow:
            return ALLOW, f"{name} is allowed"
        return DENY, f"{name} is not on any list"


def _decide(node, policy: LicensePolicy) -> tuple[str, list[str]]:
    if isinstance(node, License):
        d, why = policy.decide_license(node)
        return d, [why]
    ld, lr = _decide(node.left, policy)
    rd, rr = _decide(node.right, policy)
    if node.op == "OR":
        return (ld, lr) if _RANK[ld] <= _RANK[rd] else (rd, rr)
    return (ld if _RANK[ld] >= _RANK[rd] else rd), lr + rr


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Return ``(decision, reasons)``; raises on malformed expressions."""
    return _decide(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentResult:
    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    results: tuple[ComponentResult, ...]

    @property
    def passed(self) -> bool:
        return all(r.decision == ALLOW for r in self.results)

    @property
    def denied(self) -> tuple[ComponentResult, ...]:
        return tuple(r for r in self.results if r.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentResult, ...]:
        return tuple(r for r in self.results if r.decision == REVIEW)


def evaluate_components(
    components: Mapping[str, str] | Iterable[tuple[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate ``name -> license expression`` pairs.

    A missing or malformed expression yields a ``deny`` for that component
    rather than raising, so the gate fails closed.
    """
    items = components.items() if isinstance(components, Mapping) else components
    results = []
    for name, expr in items:
        try:
            if expr is None:
                raise LicenseExpressionError("no license expression")
            decision, reasons = evaluate_expression(expr, policy)
        except LicenseExpressionError as exc:
            decision, reasons = DENY, [f"invalid expression: {exc}"]
        results.append(ComponentResult(name, expr or "", decision, tuple(reasons)))
    return GateReport(tuple(results))
