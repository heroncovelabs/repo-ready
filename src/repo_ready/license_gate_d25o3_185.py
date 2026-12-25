"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

__all__ = [
    "LicenseExpressionError",
    "parse_expression",
    "license_ids",
    "evaluate_expression",
    "LicensePolicy",
    "Decision",
    "evaluate_components",
    "gate_passes",
]


class LicenseExpressionError(ValueError):
    """Raised (fail-closed) for malformed SPDX expressions."""


_TOKEN_RE = re.compile(r"\s*(\(|\)|\+|[A-Za-z0-9.\-:]+)")
_OPERATORS = {"AND", "OR", "WITH"}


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
                f"unexpected character at {pos}: {text[pos:pos + 1]!r}"
            )
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.t = tokens
        self.i = 0

    def peek(self) -> Optional[str]:
        return self.t[self.i] if self.i < len(self.t) else None

    def peek_is(self, word: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.upper() == word

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    @staticmethod
    def _is_op(tok: Optional[str]) -> bool:
        return tok is not None and tok.upper() in _OPERATORS

    def parse(self):
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek_is("OR"):
            self.next()
            node = ("OR", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.atom()
        while self.peek_is("AND"):
            self.next()
            node = ("AND", node, self.atom())
        return node

    def atom(self):
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.next()
            return node
        if tok in (")", "+") or self._is_op(tok):
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        lic = tok
        if self.peek() == "+":
            self.next()
            lic += "+"
        if self.peek_is("WITH"):
            self.next()
            exc = self.next()
            if exc in ("(", ")", "+") or self._is_op(exc):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            return ("WITH", lic, exc)
        return ("LIC", lic)


def parse_expression(text: str):
    """Parse an SPDX expression into a nested tuple AST."""
    return _Parser(_tokenize(text)).parse()


def license_ids(node) -> set[str]:
    kind = node[0]
    if kind == "LIC":
        return {node[1]}
    if kind == "WITH":
        return {f"{node[1]} WITH {node[2]}"}
    return license_ids(node[1]) | license_ids(node[2])


def evaluate_expression(node_or_text, is_acceptable) -> bool:
    """AND = all, OR = any, over leaf predicate ``is_acceptable(id)``."""
    node = parse_expression(node_or_text) if isinstance(node_or_text, str) else node_or_text
    kind = node[0]
    if kind == "AND":
        return evaluate_expression(node[1], is_acceptable) and evaluate_expression(
            node[2], is_acceptable
        )
    if kind == "OR":
        return evaluate_expression(node[1], is_acceptable) or evaluate_expression(
            node[2], is_acceptable
        )
    if kind == "WITH":
        return bool(is_acceptable(f"{node[1]} WITH {node[2]}"))
    return bool(is_acceptable(node[1]))


def _norm(s: str) -> str:
    return s.strip().upper()


@dataclass(frozen=True)
class LicensePolicy:
    allow: frozenset = field(default_factory=frozenset)
    deny: frozenset = field(default_factory=frozenset)
    copyleft: frozenset = field(default_factory=frozenset)

    @classmethod
    def build(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft: Iterable[str] = (),
    ) -> "LicensePolicy":
        def f(xs):
            return frozenset(_norm(x) for x in xs)

        return cls(f(allow), f(deny), f(copyleft))


def _match(ident: str, names: frozenset) -> bool:
    return _norm(ident) in names


@dataclass(frozen=True)
class Decision:
    name: str
    expression: str
    status: str  # "allowed" | "denied" | "review" | "invalid"
    reason: str


def _decide(policy: LicensePolicy, name: str, expr: str) -> Decision:
    try:
        node = parse_expression(expr)
    except LicenseExpressionError as exc:
        return Decision(name, expr, "invalid", f"invalid expression: {exc}")
    ids = license_ids(node)

    def ok(i: str) -> bool:
        return not _match(i, policy.deny) and _match(i, policy.allow)

    def usable(i: str) -> bool:
        return not _match(i, policy.deny) and (
            _match(i, policy.allow) or _match(i, policy.copyleft)
        )

    if evaluate_expression(node, ok):
        return Decision(name, expr, "allowed", "satisfied by allowlisted licenses")
    if evaluate_expression(node, usable):
        cl = sorted(i for i in ids if _match(i, policy.copyleft))
        return Decision(name, expr, "review", "copyleft requires review: " + ", ".join(cl))
    denied = sorted(i for i in ids if _match(i, policy.deny))
    if denied:
        return Decision(name, expr, "denied", "denylisted: " + ", ".join(denied))
    unk = sorted(i for i in ids if not _match(i, policy.allow))
    return Decision(name, expr, "denied", "not allowlisted: " + ", ".join(unk))


def evaluate_components(components, policy: LicensePolicy) -> list[Decision]:
    """``components``: mapping name->expression or iterable of (name, expression)."""
    items = components.items() if isinstance(components, Mapping) else components
    return [_decide(policy, n, e) for n, e in items]


def gate_passes(decisions: Iterable[Decision]) -> bool:
    return all(d.status in ("allowed", "review") for d in decisions)
