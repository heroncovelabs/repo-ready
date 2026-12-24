"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?|DocumentRef-[A-Za-z0-9.\-]+:LicenseRef-[A-Za-z0-9.\-]+|LicenseRef-[A-Za-z0-9.\-]+))")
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
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise LicenseExpressionError(
                f"unexpected character at position {pos}: {text[pos:].strip()[:1]!r}"
            )
        tokens.append(m.group(0).strip())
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
        grouped = self.peek() == "("
        node = self.primary()
        if self.peek() == "WITH":
            if grouped:
                raise LicenseExpressionError("WITH cannot follow a parenthesized group")
            self.next()
            exc = self.next()
            if exc in ("(", ")") or exc in _OPERATORS or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            if not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a license id")
            node = License(node.id, exc)
            if self.peek() == "WITH":
                raise LicenseExpressionError("duplicate WITH")
        return node

    def primary(self) -> Node:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")" or tok in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        return License(tok)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST (recursive descent)."""
    return _Parser(_tokenize(text)).parse()


def _norm(s: str) -> str:
    return s.strip().lower()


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
        return cls(
            frozenset(_norm(x) for x in allowlist),
            frozenset(_norm(x) for x in denylist),
            frozenset(_norm(x) for x in copyleft_review),
        )


def _keys(lic: License) -> list[str]:
    ids = [_norm(lic.id)]
    if ids[0].endswith("+"):
        ids.append(ids[0][:-1])
    if lic.exception is None:
        return ids
    exc = _norm(lic.exception)
    return [f"{i} with {exc}" for i in ids] + ids


def _leaf(lic: License, policy: Policy) -> tuple[str, str]:
    label = lic.id + (f" WITH {lic.exception}" if lic.exception else "")
    keys = _keys(lic)
    # most specific key first; deny > review > allow at each level
    for key in keys:
        if key in policy.denylist:
            return DENY, f"{label} is denylisted"
        if key in policy.copyleft_review:
            return REVIEW, f"{label} requires copyleft review"
        if key in policy.allowlist:
            return ALLOW, f"{label} is allowlisted"
    return DENY, f"{label} is not allowlisted"


def evaluate_node(node: Node, policy: Policy) -> tuple[str, str]:
    """Return (decision, reason). AND takes the worst branch, OR the best."""
    if isinstance(node, License):
        return _leaf(node, policy)
    left = evaluate_node(node.left, policy)
    right = evaluate_node(node.right, policy)
    if node.op == "AND":
        pick = left if _RANK[left[0]] >= _RANK[right[0]] else right
    elif node.op == "OR":
        pick = left if _RANK[left[0]] <= _RANK[right[0]] else right
    else:  # pragma: no cover - parser never builds others
        raise LicenseExpressionError(f"unknown operator {node.op!r}")
    return pick


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass
class GateReport:
    decisions: list[ComponentDecision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == decision]


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: Policy
) -> GateReport:
    """Evaluate components ({name, version, license}) against a policy.

    Components with a missing or malformed license are denied (fail-closed).
    """
    report = GateReport()
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        expr = comp.get("license")
        if not isinstance(expr, str):
            decision, reason = DENY, "missing license expression"
            expr = ""
        else:
            try:
                decision, reason = evaluate_node(parse_expression(expr), policy)
            except LicenseExpressionError as exc:
                decision, reason = DENY, f"invalid license expression: {exc}"
        report.decisions.append(ComponentDecision(name, version, expr, decision, reason))
    return report
