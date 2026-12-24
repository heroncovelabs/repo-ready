"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?))")
_OPERATORS = ("AND", "OR", "WITH")

DEFAULT_COPYLEFT = frozenset(
    {
        "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
        "AGPL-3.0-only", "AGPL-3.0-or-later", "LGPL-2.1-only",
        "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later",
        "MPL-2.0", "EPL-2.0", "GPL-2.0", "GPL-3.0", "AGPL-3.0", "LGPL-2.1",
        "LGPL-3.0", "GPL-2.0+", "GPL-3.0+", "LGPL-2.1+", "LGPL-3.0+",
    }
)


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None


@dataclass(frozen=True)
class BinOp:
    op: str  # "AND" or "OR"
    left: Any
    right: Any


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        m = _TOKEN_RE.match(stripped, pos)
        if not m:
            raise LicenseExpressionError(
                f"unexpected character at position {pos}: {stripped[pos:].lstrip()[:1]!r}"
            )
        tokens.append(m.group(0).strip())
        pos = m.end()
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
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

    @staticmethod
    def _is_operator(tok: str) -> bool:
        return tok.upper() in _OPERATORS

    def parse(self) -> Any:
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self) -> Any:
        node = self.and_expr()
        while self.peek() == "OR":
            self.next()
            node = BinOp("OR", node, self.and_expr())
        return node

    def and_expr(self) -> Any:
        node = self.with_expr()
        while self.peek() == "AND":
            self.next()
            node = BinOp("AND", node, self.with_expr())
        return node

    def with_expr(self) -> Any:
        parenthesized = self.peek() == "("
        node = self.primary()
        if self.peek() == "WITH":
            if parenthesized or not isinstance(node, License):
                raise LicenseExpressionError("WITH requires a license identifier")
            self.next()
            exc = self.next()
            if exc in ("(", ")") or self._is_operator(exc) or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception identifier {exc!r}")
            node = License(node.id, exc)
        return node

    def primary(self) -> Any:
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if tok == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if self._is_operator(tok):
            raise LicenseExpressionError(f"unexpected operator {tok!r}")
        return License(tok)


def parse_expression(text: str) -> Any:
    """Parse an SPDX expression into License/BinOp nodes (recursive descent)."""
    return _Parser(_tokenize(text)).parse()


def _norm(s: str) -> str:
    return s.lower()


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = DEFAULT_COPYLEFT

    @staticmethod
    def build(
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft: Iterable[str] | None = None,
    ) -> "Policy":
        return Policy(
            frozenset(_norm(x) for x in allowlist),
            frozenset(_norm(x) for x in denylist),
            DEFAULT_COPYLEFT if copyleft is None else frozenset(copyleft),
        )


def _leaf_decision(lic: License, policy: Policy) -> tuple[str, str]:
    full = lic.id if lic.exception is None else f"{lic.id} WITH {lic.exception}"
    names = {_norm(lic.id), _norm(full)}
    if names & {_norm(x) for x in policy.denylist}:
        return DENY, f"{full} is denylisted"
    if names & {_norm(x) for x in policy.allowlist}:
        return ALLOW, f"{full} is allowlisted"
    copyleft = {_norm(c) for c in policy.copyleft}
    if names & copyleft:
        return REVIEW, f"{full} is copyleft and needs review"
    return DENY, f"{full} is not in the allowlist"


def evaluate_expression(node: Any, policy: Policy) -> tuple[str, list[str]]:
    """AND takes the worst branch, OR the best branch."""
    if isinstance(node, License):
        d, r = _leaf_decision(node, policy)
        return d, [r]
    ld, lr = evaluate_expression(node.left, policy)
    rd, rr = evaluate_expression(node.right, policy)
    if node.op == "AND":
        return (ld if _RANK[ld] >= _RANK[rd] else rd), lr + rr
    if node.op == "OR":
        return (ld if _RANK[ld] <= _RANK[rd] else rd), lr + rr
    raise LicenseExpressionError(f"unknown operator {node.op!r}")


@dataclass
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class GateResult:
    passed: bool
    decisions: list[ComponentDecision]


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: Policy
) -> GateResult:
    """Evaluate components ({name, version, license}); passes only if all allow."""
    decisions: list[ComponentDecision] = []
    for comp in components:
        name = str(comp.get("name", ""))
        lic = comp.get("license")
        try:
            tree = parse_expression(lic)  # type: ignore[arg-type]
        except LicenseExpressionError as exc:
            raise LicenseExpressionError(f"component {name!r}: {exc}") from exc
        d, reasons = evaluate_expression(tree, policy)
        decisions.append(
            ComponentDecision(name, str(comp.get("version", "")), lic, d, reasons)
        )
    return GateResult(all(c.decision == ALLOW for c in decisions), decisions)
