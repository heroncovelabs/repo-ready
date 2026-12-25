"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LicenseExpressionError",
    "parse_expression",
    "expression_leaves",
    "evaluate_expression",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "evaluate_components",
]


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or invalid gate input."""


_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")
_OPERATORS = {"AND", "OR", "WITH"}

# AST nodes: ("lic", id, exception_or_None), ("and", l, r), ("or", l, r)


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(
                f"unexpected character {text[pos:].lstrip()[0]!r} in {text!r}"
            )
        pos = m.end()
        if m.group(1):
            tokens.append(("(", "("))
        elif m.group(2):
            tokens.append((")", ")"))
        else:
            word = m.group(3)
            if word in _OPERATORS:
                tokens.append(("op", word))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(f"unknown operator {word!r}")
            else:
                tokens.append(("id", word))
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

    def parse(self):
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()[1]!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == ("op", "OR"):
            self.take()
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.with_expr()
        while self.peek() == ("op", "AND"):
            self.take()
            node = ("and", node, self.with_expr())
        return node

    def with_expr(self):
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        if tok[0] == "(":
            self.take()
            node = self.or_expr()
            if self.take()[0] != ")":
                raise LicenseExpressionError("expected ')'")
            if self.peek() == ("op", "WITH"):
                raise LicenseExpressionError("WITH cannot follow a parenthesised group")
            return node
        if tok[0] != "id":
            raise LicenseExpressionError(f"unexpected token {tok[1]!r}")
        self.take()
        exception = None
        if self.peek() == ("op", "WITH"):
            self.take()
            nxt = self.take()
            if nxt[0] != "id":
                raise LicenseExpressionError(f"expected exception id, got {nxt[1]!r}")
            exception = nxt[1]
        return ("lic", tok[1], exception)


def parse_expression(text: str):
    """Parse an SPDX expression into a nested-tuple AST (AND binds tighter than OR)."""
    return _Parser(_tokenize(text)).parse()


def expression_leaves(node) -> list[tuple[str, str | None]]:
    """Return (license, exception) pairs in order of appearance."""
    if node[0] == "lic":
        return [(node[1], node[2])]
    return expression_leaves(node[1]) + expression_leaves(node[2])


def evaluate_expression(expression: str, accepted) -> bool:
    """True if the expression is satisfiable given ``accepted(license, exception)``."""

    def ev(node) -> bool:
        if node[0] == "lic":
            return bool(accepted(node[1], node[2]))
        left, right = ev(node[1]), ev(node[2])
        return (left and right) if node[0] == "and" else (left or right)

    return ev(parse_expression(expression))


@dataclass(frozen=True)
class LicensePolicy:
    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for attr in ("allowlist", "denylist", "copyleft"):
            items = getattr(self, attr)
            if isinstance(items, str):
                raise LicenseExpressionError(f"{attr} must be a collection of strings")
            out = set()
            for item in items:
                if not isinstance(item, str) or not item.strip():
                    raise LicenseExpressionError("policy entries must be non-empty strings")
                out.add(" ".join(item.split()).lower())
            object.__setattr__(self, attr, frozenset(out))

    @classmethod
    def create(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(allowlist, denylist, copyleft)


# severity ranks
_ALLOW, _REVIEW, _UNKNOWN, _DENY = 0, 1, 2, 3
_RANK_NAME = {
    _ALLOW: "allowed",
    _REVIEW: "copyleft-review",
    _UNKNOWN: "not-allowlisted",
    _DENY: "denylisted",
}
_RANK_DECISION = {_ALLOW: "pass", _REVIEW: "review", _UNKNOWN: "fail", _DENY: "fail"}


def _leaf_rank(policy: LicensePolicy, lic: str, exc: str | None) -> int:
    base = lic.lower()
    full = f"{base} with {exc.lower()}" if exc else base
    if base in policy.denylist or full in policy.denylist:
        return _DENY
    if full in policy.allowlist:
        return _ALLOW
    if base in policy.copyleft or full in policy.copyleft:
        return _REVIEW
    if base in policy.allowlist:
        return _ALLOW
    return _UNKNOWN


def _rank(policy: LicensePolicy, node) -> int:
    if node[0] == "lic":
        return _leaf_rank(policy, node[1], node[2])
    l, r = _rank(policy, node[1]), _rank(policy, node[2])
    return max(l, r) if node[0] == "and" else min(l, r)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str  # "pass", "review" or "fail"
    reason: str


@dataclass
class GateResult:
    decisions: list[ComponentDecision] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == "pass" for d in self.decisions)

    @property
    def failed(self) -> bool:
        return any(d.decision == "fail" for d in self.decisions)


def evaluate_components(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateResult:
    """Decide pass/review/fail for each component ({name, version, license})."""
    result = GateResult()
    for comp in components:
        if not isinstance(comp, Mapping) or not isinstance(comp.get("name"), str) or not comp["name"]:
            raise LicenseExpressionError("each component needs a non-empty string 'name'")
        name = comp["name"]
        version = str(comp.get("version", ""))
        expr = comp.get("license")
        if not isinstance(expr, str) or not expr.strip():
            result.decisions.append(
                ComponentDecision(name, version, "", "fail", "missing license expression")
            )
            continue
        try:
            rank = _rank(policy, parse_expression(expr))
        except LicenseExpressionError as exc:
            result.decisions.append(
                ComponentDecision(name, version, expr, "fail", f"invalid expression: {exc}")
            )
            continue
        result.decisions.append(
            ComponentDecision(name, version, expr, _RANK_DECISION[rank], _RANK_NAME[rank])
        )
    return result
