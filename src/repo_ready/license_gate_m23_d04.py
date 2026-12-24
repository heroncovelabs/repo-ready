"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ALLOWED = "allowed"
REVIEW = "review"
DENIED = "denied"
INVALID = "invalid"

_SEVERITY = {ALLOWED: 0, REVIEW: 1, DENIED: 2}
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-+:]*)")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:]*\Z")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    def __str__(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BinOp:
    op: str  # "AND" or "OR"
    left: "Node"
    right: "Node"


Node = License | BinOp


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at {pos}: {text[pos:pos + 1]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = list(tokens)
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self) -> Node:
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token: {self.peek()!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.next()
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.primary()
        while self.peek() == "AND":
            self.next()
            node = BinOp("AND", node, self.primary())
        return node

    def _ident(self, what: str) -> str:
        tok = self.next()
        if tok in ("(", ")") or tok in _OPERATORS:
            raise LicenseExpressionError(f"expected {what}, got {tok!r}")
        if tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator (operators are uppercase): {tok!r}")
        if not _ID_RE.match(tok):
            raise LicenseExpressionError(f"invalid identifier: {tok!r}")
        return tok

    def primary(self) -> Node:
        tok = self.peek()
        if tok == "(":
            self.next()
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.next()
            return node
        lic = self._ident("license identifier")
        if self.peek() == "WITH":
            self.next()
            return License(lic, self._ident("exception identifier"))
        return License(lic)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression (recursive descent). AND binds tighter than OR."""
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(node: Node | str, predicate) -> bool:
    """True if the expression is satisfiable given predicate(License) -> bool."""
    if isinstance(node, str):
        node = parse_expression(node)
    if isinstance(node, License):
        return bool(predicate(node))
    left = evaluate_expression(node.left, predicate)
    right = evaluate_expression(node.right, predicate)
    return (left and right) if node.op == "AND" else (left or right)


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] | None = None  # None: any non-listed license is allowed
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    @staticmethod
    def build(
        allowlist: Iterable[str] | None = None,
        denylist: Iterable[str] = (),
        copyleft: Iterable[str] = (),
    ) -> "Policy":
        def norm(items: Iterable[str]) -> frozenset[str]:
            return frozenset(i.strip().lower() for i in items)

        return Policy(
            None if allowlist is None else norm(allowlist),
            norm(denylist),
            norm(copyleft),
        )


@dataclass(frozen=True)
class Decision:
    name: str
    expression: str | None
    status: str
    reason: str


@dataclass
class GateResult:
    decisions: list[Decision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.status == ALLOWED for d in self.decisions)

    def by_status(self, status: str) -> list[Decision]:
        return [d for d in self.decisions if d.status == status]


def _classify_license(lic: License, policy: Policy) -> tuple[str, str]:
    keys = [str(lic).lower(), lic.id.lower()]
    if any(k in policy.denylist for k in keys):
        return DENIED, f"{lic} is denylisted"
    if any(k in policy.copyleft for k in keys):
        return REVIEW, f"{lic} is copyleft and needs review"
    if policy.allowlist is not None and not any(k in policy.allowlist for k in keys):
        return DENIED, f"{lic} is not in the allowlist"
    return ALLOWED, f"{lic} is permitted"


def _classify(node: Node, policy: Policy) -> tuple[str, str]:
    if isinstance(node, License):
        return _classify_license(node, policy)
    a = _classify(node.left, policy)
    b = _classify(node.right, policy)
    if node.op == "AND":
        return a if _SEVERITY[a[0]] >= _SEVERITY[b[0]] else b
    return a if _SEVERITY[a[0]] <= _SEVERITY[b[0]] else b


def evaluate_component(name: str, expression: str | None, policy: Policy) -> Decision:
    if not isinstance(expression, str) or not expression.strip():
        return Decision(name, expression, INVALID, "missing license expression")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as exc:
        return Decision(name, expression, INVALID, f"invalid expression: {exc}")
    status, reason = _classify(node, policy)
    return Decision(name, expression, status, reason)


def evaluate_inventory(
    components: Mapping[str, str | None] | Iterable[tuple[str, str | None]],
    policy: Policy,
) -> GateResult:
    items = components.items() if isinstance(components, Mapping) else components
    return GateResult([evaluate_component(n, e, policy) for n, e in items])
