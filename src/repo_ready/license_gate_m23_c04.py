"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?|LicenseRef-[A-Za-z0-9.\-]+))")
_KEYWORDS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    id: str


@dataclass(frozen=True)
class With:
    license: str
    exception: str


@dataclass(frozen=True)
class And:
    items: tuple


@dataclass(frozen=True)
class Or:
    items: tuple


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at offset {pos}: {text[pos:].strip()[:10]!r}")
        tokens.append(m.group(0).strip())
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

    def parse(self):
        node = self.or_expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def or_expr(self):
        items = [self.and_expr()]
        while self.peek() == "OR":
            self.next()
            items.append(self.and_expr())
        return items[0] if len(items) == 1 else Or(tuple(items))

    def and_expr(self):
        items = [self.with_expr()]
        while self.peek() == "AND":
            self.next()
            items.append(self.with_expr())
        return items[0] if len(items) == 1 else And(tuple(items))

    def _ident(self) -> str:
        tok = self.next()
        if tok in _KEYWORDS or tok in ("(", ")"):
            raise LicenseExpressionError(f"expected license identifier, got {tok!r}")
        return tok

    def with_expr(self):
        if self.peek() == "(":
            self.next()
            node = self.or_expr()
            if self.next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        lic = self._ident()
        if self.peek() == "WITH":
            self.next()
            return With(lic, self._ident())
        return License(lic)


def parse_expression(text: str):
    """Parse an SPDX expression into an AST (recursive descent)."""
    return _Parser(_tokenize(text)).parse()


def _norm(s: str) -> str:
    return s.casefold()


def evaluate_expression(node, classify) -> str:
    """Evaluate AST; classify(license_id, exception_or_None) -> allow/review/deny.

    AND takes the worst outcome, OR takes the best.
    """
    if isinstance(node, License):
        return classify(node.id, None)
    if isinstance(node, With):
        return classify(node.license, node.exception)
    if isinstance(node, And):
        return max((evaluate_expression(n, classify) for n in node.items), key=_RANK.__getitem__)
    if isinstance(node, Or):
        return min((evaluate_expression(n, classify) for n in node.items), key=_RANK.__getitem__)
    raise LicenseExpressionError(f"unknown node {node!r}")


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset = frozenset()
    denylist: frozenset = frozenset()
    copyleft_review: frozenset = frozenset()
    allowed_exceptions: frozenset = frozenset()

    @staticmethod
    def build(allowlist: Iterable[str] = (), denylist: Iterable[str] = (),
              copyleft_review: Iterable[str] = (),
              allowed_exceptions: Iterable[str] = ()) -> "Policy":
        f = lambda xs: frozenset(_norm(x) for x in xs)  # noqa: E731
        return Policy(f(allowlist), f(denylist), f(copyleft_review), f(allowed_exceptions))

    def classify(self, lic: str, exception: str | None) -> str:
        # Denylist wins, then review, then allow; unknown is denied (fail-closed).
        base = _norm(lic)
        if exception is None:
            if base in self.denylist:
                return DENY
            if base in self.copyleft_review:
                return REVIEW
            return ALLOW if base in self.allowlist else DENY
        combined = _norm(f"{lic} WITH {exception}")
        exc = _norm(exception)
        if combined in self.denylist or exc in self.denylist or base in self.denylist:
            return DENY
        if combined in self.allowlist:
            return ALLOW
        if combined in self.copyleft_review:
            return REVIEW
        if exc in self.allowed_exceptions:
            return self.classify(lic, None)
        return DENY  # unknown exception is never trusted


@dataclass(frozen=True)
class Decision:
    name: str
    license: str | None
    decision: str
    reason: str


@dataclass
class GateResult:
    decisions: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> list:
        return [d for d in self.decisions if d.decision == DENY]

    @property
    def review(self) -> list:
        return [d for d in self.decisions if d.decision == REVIEW]


def evaluate_inventory(components: Sequence[Mapping[str, object]], policy: Policy) -> GateResult:
    """Decide each component ({'name', 'license'}) against the policy."""
    result = GateResult()
    for comp in components:
        name = str(comp.get("name", "")) if isinstance(comp, Mapping) else ""
        expr = comp.get("license") if isinstance(comp, Mapping) else None
        if not isinstance(expr, str) or not expr.strip():
            result.decisions.append(Decision(name, None, DENY, "missing license"))
            continue
        try:
            outcome = evaluate_expression(parse_expression(expr), policy.classify)
        except LicenseExpressionError as exc:
            result.decisions.append(Decision(name, expr, DENY, f"invalid expression: {exc}"))
            continue
        reason = {
            ALLOW: "permitted by allowlist",
            REVIEW: "copyleft license requires review",
            DENY: "denied or not in allowlist",
        }[outcome]
        result.decisions.append(Decision(name, expr, outcome, reason))
    return result
