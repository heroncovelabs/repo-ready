"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LicenseExpressionError",
    "License",
    "BoolOp",
    "parse_expression",
    "evaluate_expression",
    "Policy",
    "ComponentDecision",
    "GateResult",
    "evaluate_components",
]


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    def render(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BoolOp:
    op: str  # "AND" or "OR"
    operands: tuple

    def render(self) -> str:
        return "(" + f" {self.op} ".join(o.render() for o in self.operands) + ")"


_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.+:_-]*)")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:_-]*\+?$")
_OPERATORS = {"AND", "OR", "WITH"}


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        m = _TOKEN_RE.match(stripped, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at position {pos}: {stripped[pos:pos + 1]!r}")
        tokens.append(m.group(1))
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

    def parse(self):
        node = self.or_expr()
        tok = self.peek()
        if tok is not None:
            if tok == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown or misplaced operator/token: {tok!r}")
        return node

    def _chain(self, op: str, sub):
        items = [sub()]
        while self.peek() == op:
            self.next()
            items.append(sub())
        return items[0] if len(items) == 1 else BoolOp(op, tuple(items))

    def or_expr(self):
        return self._chain("OR", self.and_expr)

    def and_expr(self):
        return self._chain("AND", self.with_expr)

    def with_expr(self):
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self.next()
            if self.peek() == "WITH":
                raise LicenseExpressionError("WITH requires a license identifier, not a group")
            return node
        if tok == ")" or tok in _OPERATORS:
            raise LicenseExpressionError(f"expected license identifier, got {tok!r}")
        if not _ID_RE.match(tok):
            raise LicenseExpressionError(f"invalid license identifier: {tok!r}")
        if self.peek() == "WITH":
            self.next()
            exc = self.next()
            if exc in _OPERATORS or exc in ("(", ")") or not _ID_RE.match(exc) or exc.endswith("+"):
                raise LicenseExpressionError(f"invalid exception identifier: {exc!r}")
            return License(tok, exc)
        return License(tok)


def parse_expression(text: str):
    """Parse an SPDX expression into License / BoolOp nodes (AND binds tighter than OR)."""
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(node_or_text, predicate) -> bool:
    """True if the expression is satisfied: AND = all, OR = any, over predicate(License)."""
    node = parse_expression(node_or_text) if isinstance(node_or_text, str) else node_or_text
    if isinstance(node, License):
        return bool(predicate(node))
    if node.op == "AND":
        return all(evaluate_expression(o, predicate) for o in node.operands)
    return any(evaluate_expression(o, predicate) for o in node.operands)


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset = frozenset()
    denylist: frozenset = frozenset()
    copyleft: frozenset = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft: Iterable[str] = (),
    ) -> "Policy":
        def clean(name: str, values) -> frozenset:
            if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
                raise ValueError(f"{name} must be an iterable of license identifiers, not a string")
            items = list(values)
            for item in items:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{name} entries must be non-empty strings: {item!r}")
            return frozenset(i.strip() for i in items)

        return cls(clean("allowlist", allowlist), clean("denylist", denylist), clean("copyleft", copyleft))


_ALLOWED, _REVIEW, _UNLISTED, _DENIED = 0, 1, 2, 3
_NAMES = {_ALLOWED: "allowed", _REVIEW: "copyleft-review", _UNLISTED: "not-allowlisted", _DENIED: "denied"}


def _rank(node, policy: Policy) -> int:
    if isinstance(node, License):
        # Most specific match wins: the exact expression ("ID WITH exc"), then
        # the bare id; within one level deny > allow > copyleft.
        base = node.id[:-1] if node.id.endswith("+") else node.id
        levels = [[node.render()]]
        if node.exception is not None:
            levels.append([node.id, base])
        else:
            levels[0] += [base]
        for keys in levels:
            for names, rank in (
                (policy.denylist, _DENIED),
                (policy.allowlist, _ALLOWED),
                (policy.copyleft, _REVIEW),
            ):
                if any(k in names for k in keys):
                    return rank
        return _UNLISTED
    ranks = [_rank(o, policy) for o in node.operands]
    return max(ranks) if node.op == "AND" else min(ranks)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str  # "pass", "review" or "fail"
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == "pass" for d in self.decisions)

    @property
    def failed(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == "fail")

    @property
    def review(self) -> tuple:
        return tuple(d for d in self.decisions if d.decision == "review")


def evaluate_components(components: Sequence[Mapping[str, str]], policy: Policy) -> GateResult:
    """Decide pass/review/fail per component ({'name','version','license'})."""
    out = []
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        expr = comp.get("license")
        shown = expr if isinstance(expr, str) else ""
        try:
            if not isinstance(expr, str):
                raise LicenseExpressionError("missing license expression")
            rank = _rank(parse_expression(expr), policy)
        except LicenseExpressionError as exc:
            out.append(ComponentDecision(name, version, shown, "fail", f"invalid license expression: {exc}"))
            continue
        decision = {_ALLOWED: "pass", _REVIEW: "review"}.get(rank, "fail")
        out.append(ComponentDecision(name, version, shown, decision, _NAMES[rank]))
    return GateResult(tuple(out))
