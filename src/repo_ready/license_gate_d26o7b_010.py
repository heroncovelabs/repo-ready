"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

__all__ = [
    "LicenseExpressionError",
    "parse_expression",
    "evaluate_expression",
    "Policy",
    "ComponentDecision",
    "evaluate_components",
]

_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-+:]*)")
_OPERATORS = ("AND", "OR", "WITH")

ALLOWED = "allowed"
REVIEW = "review"
UNLISTED = "unlisted"
DENIED = "denied"
_RANK = {ALLOWED: 0, REVIEW: 1, UNLISTED: 2, DENIED: 3}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at {pos}: {text[pos:pos+1]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.t = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self):
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == "OR":
            self.next()
            node = ("OR", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.with_expr()
        while self.peek() == "AND":
            self.next()
            node = ("AND", node, self.with_expr())
        return node

    def with_expr(self):
        grouped = self.peek() == "("
        node = self.primary()
        if self.peek() == "WITH":
            if grouped:
                raise LicenseExpressionError("WITH must follow a license id")
            self.next()
            exc = self.next()
            if exc in ("(", ")") or exc in _OPERATORS:
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            if node[0] != "ID":
                raise LicenseExpressionError("WITH must follow a license id")
            node = ("WITH", node[1], exc)
        return node

    def primary(self):
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next_or_none() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            return node
        if tok == ")":
            raise LicenseExpressionError("unexpected ')'")
        if tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        return ("ID", tok)

    def next_or_none(self) -> str | None:
        tok = self.peek()
        if tok is not None:
            self.i += 1
        return tok


def parse_expression(text: str):
    """Parse into a tuple AST: ("ID", id), ("WITH", id, exc), ("AND"|"OR", l, r)."""
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(text: str, leaf_status) -> str:
    """Evaluate; leaf_status(license_id, exception_or_None) -> status string.

    AND takes the worst status of its operands, OR the best.
    """
    def walk(node) -> str:
        kind = node[0]
        if kind == "ID":
            return leaf_status(node[1], None)
        if kind == "WITH":
            return leaf_status(node[1], node[2])
        a, b = walk(node[1]), walk(node[2])
        pick = max if kind == "AND" else min
        return pick(a, b, key=_RANK.__getitem__)

    return walk(parse_expression(text))


def _norm(items: Iterable[str]) -> frozenset[str]:
    return frozenset(str(i).casefold() for i in items)


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def create(cls, allowlist: Iterable[str] = (), denylist: Iterable[str] = (),
               copyleft: Iterable[str] = ()) -> "Policy":
        return cls(_norm(allowlist), _norm(denylist), _norm(copyleft))

    def leaf_status(self, lic: str, exc: str | None) -> str:
        lic_k = lic.casefold()
        keys = {lic_k}
        if exc is not None:
            keys.add(f"{lic_k} with {exc.casefold()}")
            if exc.casefold() in self.denylist:
                return DENIED
        if keys & self.denylist:
            return DENIED
        if keys & self.copyleft:
            return REVIEW
        if keys & self.allowlist:
            return ALLOWED
        return UNLISTED


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    status: str
    decision: str  # "pass" | "review" | "fail"
    reason: str


_DECISION = {ALLOWED: "pass", REVIEW: "review", UNLISTED: "fail", DENIED: "fail"}
_REASON = {
    ALLOWED: "expression satisfied by allowlisted licenses",
    REVIEW: "copyleft license requires manual review",
    UNLISTED: "license not in allowlist",
    DENIED: "license is denylisted",
}


def evaluate_components(components: Iterable[Mapping[str, str]], policy: Policy) -> list[ComponentDecision]:
    """Decide each component ({"name":..., "license":...}); invalid expressions fail."""
    out: list[ComponentDecision] = []
    for comp in components:
        name = str(comp.get("name", ""))
        expr = comp.get("license", "")
        try:
            status = evaluate_expression(expr, policy.leaf_status)
        except LicenseExpressionError as exc:
            out.append(ComponentDecision(name, str(expr), "invalid", "fail", f"invalid expression: {exc}"))
            continue
        out.append(ComponentDecision(name, expr, status, _DECISION[status], _REASON[status]))
    return out
