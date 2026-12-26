"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

PASS = "pass"
REVIEW = "review"
FAIL = "fail"
_RANK = {PASS: 0, REVIEW: 1, FAIL: 2}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?))")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    @property
    def text(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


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
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at position {pos}: {text[pos:].strip()[:1]!r}")
        tokens.append(m.group(0).strip())
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = tokens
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
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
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

    def _ident(self) -> str:
        tok = self.next()
        if tok in ("(", ")") or tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected license identifier, got {tok!r}")
        return tok

    def with_expr(self) -> Node:
        if self.peek() == "(":
            self.next()
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            if self.peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a license identifier")
            return node
        lic = self._ident()
        if self.peek() == "WITH":
            self.next()
            exc = self._ident()
            if exc.endswith("+"):
                raise LicenseExpressionError("exception identifier cannot end with '+'")
            return License(lic, exc)
        return License(lic)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression with a recursive-descent parser."""
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(node: Node | str, accepted: Iterable[str]) -> bool:
    """True if the expression is satisfiable using only accepted licenses.

    ``accepted`` entries may be ``ID`` or ``ID WITH EXCEPTION``.
    """
    if isinstance(node, str):
        node = parse_expression(node)
    acc = set(accepted)

    def ok(n: Node) -> bool:
        if isinstance(n, License):
            return n.text in acc or n.id in acc
        if n.op == "AND":
            return ok(n.left) and ok(n.right)
        return ok(n.left) or ok(n.right)

    return ok(node)


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> "Policy":
        return cls(frozenset(allowlist), frozenset(denylist), frozenset(copyleft_review))


@dataclass(frozen=True)
class Decision:
    name: str
    version: str
    license: str
    status: str
    reason: str


@dataclass
class GateReport:
    decisions: list[Decision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.status != FAIL for d in self.decisions)

    @property
    def needs_review(self) -> bool:
        return any(d.status == REVIEW for d in self.decisions)


def _leaf_status(lic: License, policy: Policy) -> tuple[str, str]:
    keys = {lic.text, lic.id}
    if keys & policy.denylist:
        return FAIL, f"{lic.text} is denylisted"
    if keys & policy.copyleft_review:
        return REVIEW, f"{lic.text} requires copyleft review"
    if keys & policy.allowlist:
        return PASS, f"{lic.text} is allowlisted"
    return FAIL, f"{lic.text} is not allowlisted"


def _status(node: Node, policy: Policy) -> tuple[str, str]:
    if isinstance(node, License):
        return _leaf_status(node, policy)
    left = _status(node.left, policy)
    right = _status(node.right, policy)
    if node.op == "AND":
        return max(left, right, key=lambda s: _RANK[s[0]])
    return min(left, right, key=lambda s: _RANK[s[0]])


def evaluate_policy(expression: str, policy: Policy) -> tuple[str, str]:
    """Return (status, reason) for one expression. Raises on bad syntax."""
    return _status(parse_expression(expression), policy)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: Policy
) -> GateReport:
    """Evaluate components (dicts with name, version, license) against policy."""
    report = GateReport()
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        lic = comp.get("license")
        if not isinstance(lic, str) or not lic.strip():
            report.decisions.append(Decision(name, version, "", FAIL, "missing license expression"))
            continue
        try:
            status, reason = evaluate_policy(lic, policy)
        except LicenseExpressionError as exc:
            status, reason = FAIL, f"invalid license expression: {exc}"
        report.decisions.append(Decision(name, version, lic, status, reason))
    return report
