"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ALLOW = "allow"
REVIEW = "review"
UNKNOWN = "unknown"
DENY = "deny"
INVALID = "invalid"

_SEVERITY = {ALLOW: 0, REVIEW: 1, UNKNOWN: 2, DENY: 3, INVALID: 4}
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+]*)|(\S))")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    def text(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BinOp:
    op: str  # "AND" or "OR"
    left: "Node"
    right: "Node"


Node = License | BinOp


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise LicenseExpressionError(f"unexpected input at {pos}")
        if m.group(1):
            tokens.append(("(", "("))
        elif m.group(2):
            tokens.append((")", ")"))
        elif m.group(3):
            word = m.group(3)
            tokens.append(("op", word) if word in _OPERATORS else ("id", word))
        else:
            raise LicenseExpressionError(f"unexpected character {m.group(4)!r}")
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        tok = self.peek()
        if tok is not None:
            raise LicenseExpressionError(f"unexpected token {tok[1]!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self._is_op("OR"):
            self.take()
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.with_expr()
        while self._is_op("AND"):
            self.take()
            node = BinOp("AND", node, self.with_expr())
        return node

    def with_expr(self) -> Node:
        is_paren = self.peek() == ("(", "(")
        node = self.primary()
        if self._is_op("WITH"):
            if is_paren or not isinstance(node, License):
                raise LicenseExpressionError("WITH requires a license identifier")
            self.take()
            kind, val = self.take()
            if kind != "id":
                raise LicenseExpressionError(f"expected exception identifier, got {val!r}")
            node = License(node.id, val)
        return node

    def primary(self) -> Node:
        kind, val = self.take()
        if kind == "id":
            return License(val)
        if kind == "(":
            node = self.or_expr()
            kind2, val2 = self.take()
            if kind2 != ")":
                raise LicenseExpressionError(f"expected ')', got {val2!r}")
            return node
        raise LicenseExpressionError(f"unexpected token {val!r}")

    def _is_op(self, name: str) -> bool:
        return self.peek() == ("op", name)


def parse_expression(text: str) -> Node:
    """Parse an SPDX expression into an AST (AND binds tighter than OR)."""
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()


def make_policy(
    allowlist: Iterable[str] = (),
    denylist: Iterable[str] = (),
    copyleft_review: Iterable[str] = (),
) -> Policy:
    def norm(items: Iterable[str]) -> frozenset[str]:
        out = set()
        for item in items:
            if not isinstance(item, str) or not item.strip():
                raise LicenseExpressionError("policy entries must be non-empty strings")
            out.add(item.strip().lower())
        return frozenset(out)

    return Policy(norm(allowlist), norm(denylist), norm(copyleft_review))


def _leaf_decision(lic: License, policy: Policy) -> str:
    full = lic.text().lower()
    base = lic.id.lower()
    if full in policy.denylist or base in policy.denylist:
        return DENY
    if full in policy.allowlist:
        return ALLOW
    if lic.exception is None and base in policy.allowlist:
        return ALLOW
    if full in policy.copyleft_review or base in policy.copyleft_review:
        return REVIEW
    return UNKNOWN


def evaluate_expression(node: Node | str, policy: Policy) -> str:
    """Return the decision for an expression: AND = worst, OR = best."""
    if isinstance(node, str):
        node = parse_expression(node)
    if isinstance(node, License):
        return _leaf_decision(node, policy)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    pick = max if node.op == "AND" else min
    return pick(left, right, key=_SEVERITY.__getitem__)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass
class GateResult:
    decisions: list[ComponentDecision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == decision]


_REASONS = {
    ALLOW: "license expression satisfied by allowlist",
    REVIEW: "copyleft license requires manual review",
    UNKNOWN: "license not covered by allowlist",
    DENY: "license denied by policy",
}


def evaluate_components(
    components: Sequence[Mapping[str, object]], policy: Policy
) -> GateResult:
    """Evaluate component dicts (name, version, license) against a policy."""
    result = GateResult()
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        raw = comp.get("license")
        lic = raw if isinstance(raw, str) else ""
        try:
            decision = evaluate_expression(lic, policy)
            reason = _REASONS[decision]
        except LicenseExpressionError as exc:
            decision, reason = INVALID, f"invalid license expression: {exc}"
        result.decisions.append(ComponentDecision(name, version, lic, decision, reason))
    return result
