"""SPDX license expression evaluator and dependency license policy gate.

Expressions support ``AND``, ``OR``, ``WITH`` and parentheses; ``WITH`` binds
tightest, then ``AND``, then ``OR``.  Anything not recognised raises
:class:`LicenseExpressionError` (fail-closed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?))")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*\+?\Z")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class Term:
    license: str
    exception: str | None = None

    def __str__(self) -> str:
        return self.license if self.exception is None else f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class BoolOp:
    op: str  # "AND" | "OR"
    operands: tuple


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise LicenseExpressionError(f"unexpected character at offset {pos}: {text[pos:pos + 1]!r}")
        tokens.append(m.group(0).strip())
        pos = m.end()
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.t = list(tokens)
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
        return items[0] if len(items) == 1 else BoolOp("OR", tuple(items))

    def and_expr(self):
        items = [self.atom()]
        while self.peek() == "AND":
            self.next()
            items.append(self.atom())
        return items[0] if len(items) == 1 else BoolOp("AND", tuple(items))

    def _ident(self, what: str) -> str:
        tok = self.next()
        if tok in ("(", ")") or tok.upper() in ("AND", "OR", "WITH") or not _ID.match(tok):
            raise LicenseExpressionError(f"expected {what}, got {tok!r}")
        return tok

    def atom(self):
        if self.peek() == "(":
            self.next()
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.next()
            return node
        lic = self._ident("license identifier")
        exc = None
        if self.peek() == "WITH":
            self.next()
            exc = self._ident("exception identifier")
            if exc.endswith("+"):
                raise LicenseExpressionError("exception identifier cannot end with '+'")
        return Term(lic, exc)


def parse_expression(text: str):
    """Parse an SPDX expression into Term / BoolOp nodes."""
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class Policy:
    allowlist: frozenset = frozenset()
    denylist: frozenset = frozenset()
    copyleft_review: frozenset = frozenset()


def make_policy(allowlist: Iterable[str] = (), denylist: Iterable[str] = (),
                copyleft_review: Iterable[str] = ()) -> Policy:
    def norm(items: Iterable[str]) -> frozenset:
        return frozenset(i.strip().lower() for i in items)

    return Policy(norm(allowlist), norm(denylist), norm(copyleft_review))


def _base(lic: str) -> str:
    return lic[:-1] if lic.endswith("+") else lic


def _term_decision(term: Term, policy: Policy) -> tuple[str, str]:
    full = str(term).lower()
    lic = term.license.lower()
    keys = [full, lic, _base(lic)]
    if any(k in policy.denylist for k in keys):
        return DENY, f"{term} is denylisted"
    if term.exception is not None and full in policy.allowlist:
        return ALLOW, f"{term} is allowlisted"
    if any(k in policy.copyleft_review for k in keys):
        if term.exception is not None and term.exception.lower() in policy.allowlist:
            return ALLOW, f"{term} is allowlisted via exception"
        return REVIEW, f"{term} requires copyleft review"
    if any(k in policy.allowlist for k in keys):
        return ALLOW, f"{term} is allowlisted"
    return DENY, f"{term} is not in the allowlist"


def _eval(node, policy: Policy) -> tuple[str, str]:
    if isinstance(node, Term):
        return _term_decision(node, policy)
    results = [_eval(n, policy) for n in node.operands]
    pick = min if node.op == "OR" else max
    return pick(results, key=lambda r: _RANK[r[0]])


def evaluate_expression(text: str, policy: Policy) -> tuple[str, str]:
    """Return (decision, reason). OR picks the best option, AND the worst."""
    return _eval(parse_expression(text), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass
class GateReport:
    decisions: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failed(self) -> bool:
        return any(d.decision == DENY for d in self.decisions)


def evaluate_inventory(components: Iterable[Mapping], policy: Policy) -> GateReport:
    """Decide for each component ({name, version, license}).

    Missing or malformed licenses are denied (fail-closed) with the reason.
    """
    report = GateReport()
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        lic = comp.get("license")
        shown = lic if isinstance(lic, str) else ""
        try:
            decision, reason = evaluate_expression(lic, policy)  # type: ignore[arg-type]
        except LicenseExpressionError as exc:
            decision, reason = DENY, f"invalid license expression: {exc}"
        report.decisions.append(ComponentDecision(name, version, shown, decision, reason))
    return report
