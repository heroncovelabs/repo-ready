"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LicenseSyntaxError",
    "License",
    "And",
    "Or",
    "parse_expression",
    "licenses_in",
    "Policy",
    "Decision",
    "GateResult",
    "evaluate_component",
    "evaluate_inventory",
]

_TOKEN_RE = re.compile(r"\s*(\(|\)|\+|[A-Za-z0-9.\-:]+)")
_OPERATORS = {"AND", "OR", "WITH"}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*$")

COPYLEFT_PREFIXES = ("GPL", "AGPL", "LGPL", "MPL", "EPL", "CDDL", "EUPL", "OSL", "CPL")

PASS, REVIEW, FAIL = "pass", "review", "fail"
_RANK = {PASS: 0, REVIEW: 1, FAIL: 2}


class LicenseSyntaxError(ValueError):
    """Raised for malformed SPDX expressions (fail-closed)."""


@dataclass(frozen=True)
class License:
    id: str
    exception: str | None = None

    def __str__(self) -> str:
        return self.id + (f" WITH {self.exception}" if self.exception else "")


@dataclass(frozen=True)
class And:
    left: object
    right: object


@dataclass(frozen=True)
class Or:
    left: object
    right: object


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseSyntaxError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseSyntaxError(f"unexpected character at {pos}: {text[pos:][:1]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise LicenseSyntaxError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def peek_is(self, word: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.upper() == word

    def next(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseSyntaxError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self):
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseSyntaxError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek_is("OR"):
            self.next()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self):
        node = self.atom()
        while self.peek_is("AND"):
            self.next()
            node = And(node, self.atom())
        return node

    def atom(self):
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseSyntaxError("expected ')'")
            return node
        if tok == ")":
            raise LicenseSyntaxError("unbalanced ')'")
        if tok == "+" or tok.upper() in _OPERATORS:
            raise LicenseSyntaxError(f"unexpected operator {tok!r}")
        if not _ID_RE.match(tok):
            raise LicenseSyntaxError(f"invalid license identifier {tok!r}")
        ident = tok
        if self.peek() == "+":
            self.next()
            ident += "+"
        exc = None
        if self.peek_is("WITH"):
            self.next()
            exc = self.next()
            if exc.upper() in _OPERATORS or not _ID_RE.match(exc):
                raise LicenseSyntaxError(f"invalid exception identifier {exc!r}")
        return License(ident, exc)


def parse_expression(text: str):
    """Parse an SPDX expression (recursive descent); AND binds tighter than OR."""
    return _Parser(_tokenize(text)).parse()


def licenses_in(node) -> list[License]:
    if isinstance(node, License):
        return [node]
    return licenses_in(node.left) + licenses_in(node.right)


def _norm(s: str) -> str:
    return s.strip().lower()


def _is_copyleft(lic: License, prefixes: Sequence[str]) -> bool:
    base = lic.id.rstrip("+").upper()
    return any(base.startswith(p.upper()) for p in prefixes)


@dataclass(frozen=True)
class Policy:
    allow: frozenset = frozenset()
    deny: frozenset = frozenset()
    copyleft_review: bool = True
    copyleft_prefixes: tuple = COPYLEFT_PREFIXES
    allow_exceptions: frozenset = frozenset()

    @classmethod
    def build(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: bool = True,
        allow_exceptions: Iterable[str] = (),
    ) -> "Policy":
        return cls(
            allow=frozenset(_norm(a).rstrip("+") for a in allow),
            deny=frozenset(_norm(d).rstrip("+") for d in deny),
            copyleft_review=copyleft_review,
            allow_exceptions=frozenset(_norm(e) for e in allow_exceptions),
        )


def _license_status(lic: License, policy: Policy) -> tuple[str, str]:
    key = lic.id.rstrip("+").lower()
    if key in policy.deny:
        return FAIL, f"{lic} is denied"
    if key not in policy.allow:
        return FAIL, f"{lic} is not in allowlist"
    exc_ok = bool(lic.exception) and _norm(lic.exception) in policy.allow_exceptions
    if lic.exception and not exc_ok and _is_copyleft(lic, policy.copyleft_prefixes):
        return FAIL, f"exception {lic.exception} is not allowed"
    if policy.copyleft_review and _is_copyleft(lic, policy.copyleft_prefixes) and not exc_ok:
        return REVIEW, f"{lic} is copyleft and needs review"
    return PASS, f"{lic} allowed"


def _eval(node, policy: Policy) -> tuple[str, str]:
    if isinstance(node, License):
        return _license_status(node, policy)
    left = _eval(node.left, policy)
    right = _eval(node.right, policy)
    pick = max if isinstance(node, And) else min
    joiner = "; " if isinstance(node, And) else " | "
    if left[0] == right[0]:
        return left[0], f"{left[1]}{joiner}{right[1]}"
    return pick(left, right, key=lambda x: _RANK[x[0]])


@dataclass(frozen=True)
class Decision:
    name: str
    expression: str | None
    status: str
    reason: str

    @property
    def ok(self) -> bool:
        return self.status == PASS


@dataclass
class GateResult:
    decisions: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.status == PASS for d in self.decisions)

    @property
    def failed(self) -> list:
        return [d for d in self.decisions if d.status == FAIL]

    @property
    def review(self) -> list:
        return [d for d in self.decisions if d.status == REVIEW]


def evaluate_component(name: str, expression: str | None, policy: Policy) -> Decision:
    if expression is None or not str(expression).strip():
        return Decision(name, expression, FAIL, "missing license expression")
    try:
        tree = parse_expression(expression)
    except LicenseSyntaxError as exc:
        return Decision(name, expression, FAIL, f"invalid expression: {exc}")
    status, reason = _eval(tree, policy)
    return Decision(name, expression, status, reason)


def evaluate_inventory(components, policy: Policy) -> GateResult:
    """components: mapping name->expression, or iterable of (name, expr) / dicts."""
    if isinstance(components, Mapping):
        items = list(components.items())
    else:
        items = []
        for c in components:
            if isinstance(c, Mapping):
                items.append((c.get("name", "?"), c.get("license")))
            else:
                items.append((c[0], c[1]))
    return GateResult([evaluate_component(n, e, policy) for n, e in items])
