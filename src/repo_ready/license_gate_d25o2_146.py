"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

PASS = "pass"
REVIEW = "review"
FAIL = "fail"

_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-]*\+?|\S)")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*\+?$")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed (fail-closed)."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    def __str__(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BinOp:
    op: str
    left: "Node"
    right: "Node"


Node = License | BinOp


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("empty license expression")
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected input at {pos}")
        tok = m.group(1)
        if tok not in ("(", ")") and not _ID_RE.match(tok):
            raise LicenseExpressionError(f"invalid token {tok!r}")
        tokens.append(tok)
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def peek_op(self) -> str | None:
        tok = self.peek()
        return tok.upper() if tok is not None else None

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
        while self.peek_op() == "OR":
            self.next()
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.primary()
        while self.peek_op() == "AND":
            self.next()
            node = BinOp("AND", node, self.primary())
        return node

    def primary(self) -> Node:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.next()
            return node
        if tok == ")" or tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        exc = None
        if self.peek_op() == "WITH":
            self.next()
            exc = self.next()
            if exc in ("(", ")") or exc.upper() in _OPERATORS:
                raise LicenseExpressionError("WITH requires an exception id")
        nxt = self.peek()
        if nxt is not None and nxt != ")" and nxt.upper() not in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {nxt!r}")
        return License(tok, exc)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression; precedence WITH > AND > OR."""
    return _Parser(_tokenize(text)).parse()


def _norm(items: Iterable[str]) -> frozenset[str]:
    return frozenset(x.lower() for x in items)


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    @staticmethod
    def build(allow: Iterable[str] = (), deny: Iterable[str] = (),
              copyleft: Iterable[str] = (),
              allowed_exceptions: Iterable[str] = ()) -> "Policy":
        return Policy(_norm(allow), _norm(deny), _norm(copyleft), _norm(allowed_exceptions))


def _lookup(names: frozenset[str], lic: str) -> bool:
    low = lic.lower()
    return low in names or (low.endswith("+") and low[:-1] in names)


def _rank(decision: str) -> int:
    return {PASS: 0, REVIEW: 1, FAIL: 2}[decision]


def evaluate_node(node: Node, policy: Policy) -> str:
    """Return PASS, REVIEW or FAIL; unknown licenses fail closed."""
    if isinstance(node, License):
        if _lookup(policy.denylist, node.id):
            return FAIL
        if _lookup(policy.copyleft, node.id):
            if node.exception and node.exception.lower() in policy.allowed_exceptions:
                return PASS
            return REVIEW
        if _lookup(policy.allowlist, node.id):
            return PASS
        return FAIL
    left = evaluate_node(node.left, policy)
    right = evaluate_node(node.right, policy)
    if node.op == "AND":
        return max(left, right, key=_rank)
    if node.op == "OR":
        return min(left, right, key=_rank)
    raise LicenseExpressionError(f"unknown operator {node.op!r}")


@dataclass(frozen=True)
class Decision:
    name: str
    expression: str
    decision: str
    reason: str


@dataclass
class GateReport:
    decisions: list[Decision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == PASS for d in self.decisions)

    def by_decision(self, decision: str) -> list[Decision]:
        return [d for d in self.decisions if d.decision == decision]


_REASONS = {
    PASS: "permitted by policy",
    REVIEW: "copyleft requires review",
    FAIL: "denied or not allowlisted",
}


def evaluate_components(components: Mapping[str, str] | Iterable[tuple[str, str]],
                        policy: Policy) -> GateReport:
    """Evaluate ``name -> SPDX expression`` pairs; malformed ones fail."""
    items = components.items() if isinstance(components, Mapping) else components
    report = GateReport()
    for name, expr in items:
        try:
            result = evaluate_node(parse_expression(expr), policy)
            reason = _REASONS[result]
        except LicenseExpressionError as exc:
            result, reason = FAIL, f"invalid expression: {exc}"
        report.decisions.append(Decision(name, str(expr), result, reason))
    return report
