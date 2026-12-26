"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-]*\+?|LicenseRef-[A-Za-z0-9.\-]+|DocumentRef-[A-Za-z0-9.\-]+:LicenseRef-[A-Za-z0-9.\-]+)")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None


@dataclass(frozen=True)
class BinOp:
    op: str  # "AND" | "OR"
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
        m = _TOKEN.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at {pos}: {text[pos:].strip()[:10]!r}")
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

    def parse(self) -> Node:
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.next()
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.with_expr()
        while self.peek() == "AND":
            self.next()
            node = BinOp("AND", node, self.with_expr())
        return node

    def with_expr(self) -> Node:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")" or tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        lic = tok
        if self.peek() == "WITH":
            self.next()
            exc = self.next()
            if exc in ("(", ")") or exc in _OPERATORS or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            return License(lic, exc)
        return License(lic)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression into an AST; raise LicenseExpressionError."""
    return _Parser(_tokenize(text)).parse()


def _satisfied(node: Node, accepted) -> bool:
    if isinstance(node, License):
        return bool(accepted(node))
    if node.op == "AND":
        return _satisfied(node.left, accepted) and _satisfied(node.right, accepted)
    return _satisfied(node.left, accepted) or _satisfied(node.right, accepted)


def evaluate_expression(text: str, accepted_ids: Iterable[str]) -> bool:
    """True if the expression is satisfiable using only accepted_ids.

    A "ID WITH EXC" leaf is accepted if "ID WITH EXC" or ID is listed.
    """
    acc = {a.lower() for a in accepted_ids}

    def ok(lic: License) -> bool:
        keys = _keys(lic)
        return any(k in acc for k in keys)

    return _satisfied(parse_expression(text), ok)


def _keys(lic: License) -> list[str]:
    base = lic.id.lower()
    keys = [base]
    if base.endswith("+"):
        keys.append(base[:-1])
    if lic.exception:
        keys = [f"{k} with {lic.exception.lower()}" for k in keys] + keys
    return keys


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    @staticmethod
    def create(allowlist: Iterable[str] = (), denylist: Iterable[str] = (),
               copyleft: Iterable[str] = ()) -> "Policy":
        def norm(v: Iterable[str]) -> frozenset[str]:
            return frozenset(" ".join(s.split()).lower() for s in v)
        return Policy(norm(allowlist), norm(denylist), norm(copyleft))


@dataclass(frozen=True)
class Decision:
    component: str
    license: str
    verdict: str
    reason: str


@dataclass
class GateResult:
    decisions: list[Decision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.verdict != DENY for d in self.decisions)

    @property
    def needs_review(self) -> bool:
        return any(d.verdict == REVIEW for d in self.decisions)


def _leaf(lic: License, policy: Policy) -> tuple[str, str]:
    keys = _keys(lic)
    exc = lic.exception.lower() if lic.exception else None
    if any(k in policy.denylist for k in keys) or (exc and exc in policy.denylist):
        return DENY, "denylisted"
    if any(k in policy.allowlist for k in keys):
        return ALLOW, "allowlisted"
    if any(k in policy.copyleft for k in keys):
        if exc and exc in policy.allowlist:
            return ALLOW, "copyleft exception allowlisted"
        return REVIEW, "copyleft requires review"
    return DENY, "not in allowlist"


def _judge(node: Node, policy: Policy) -> tuple[str, str]:
    if isinstance(node, License):
        v, why = _leaf(node, policy)
        name = node.id + (f" WITH {node.exception}" if node.exception else "")
        return v, f"{name}: {why}"
    a = _judge(node.left, policy)
    b = _judge(node.right, policy)
    if node.op == "AND":
        return max(a, b, key=lambda x: _RANK[x[0]]) if a[0] != b[0] else (a[0], f"{a[1]}; {b[1]}")
    return min(a, b, key=lambda x: _RANK[x[0]]) if a[0] != b[0] else (a[0], f"{a[1]}; {b[1]}")


def evaluate_components(components: Iterable[Mapping[str, str]], policy: Policy) -> GateResult:
    """Decide each component ({"name", "license"}); invalid expressions raise."""
    result = GateResult()
    for comp in components:
        name = str(comp.get("name", ""))
        expr = comp.get("license")
        if not name:
            raise LicenseExpressionError("component missing name")
        if not isinstance(expr, str):
            raise LicenseExpressionError(f"component {name!r} missing license expression")
        verdict, reason = _judge(parse_expression(expr), policy)
        result.decisions.append(Decision(name, expr, verdict, reason))
    return result
