"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

__all__ = [
    "LicenseExpressionError",
    "parse_expression",
    "license_ids",
    "evaluate_expression",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "evaluate_components",
]

DEFAULT_COPYLEFT = frozenset(
    {
        "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
        "AGPL-3.0-only", "AGPL-3.0-or-later", "LGPL-2.1-only",
        "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later",
        "MPL-2.0", "EPL-2.0", "CDDL-1.0",
    }
)

_TOKEN = re.compile(r"\s*(\(|\)|\+|[A-Za-z0-9][A-Za-z0-9.\-]*)")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions (fail-closed)."""


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("empty license expression")
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _TOKEN.match(text, pos)
        if not m:
            raise LicenseExpressionError(
                f"unexpected character at {pos}: {text[pos:pos + 1]!r}"
            )
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.t = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def peek_is(self, word: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.upper() == word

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
        node = self.and_expr()
        while self.peek_is("OR"):
            self.next()
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.primary()
        while self.peek_is("AND"):
            self.next()
            node = ("and", node, self.primary())
        return node

    def primary(self):
        tok = self.next()
        if tok == "(":
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.next()
            return node
        if tok in (")", "+") or tok.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        lic = tok
        if self.peek() == "+":
            self.next()
            lic += "+"
        if self.peek_is("WITH"):
            self.next()
            exc = self.next()
            if exc in ("(", ")", "+") or exc.upper() in _OPERATORS:
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            return ("with", lic, exc)
        return ("license", lic)


def parse_expression(text: str):
    """Parse into a nested tuple tree; AND binds tighter than OR."""
    return _Parser(_tokenize(text)).parse()


def license_ids(node) -> list[str]:
    """Return license ids (exceptions as 'ID WITH EXC') in order."""
    if isinstance(node, str):
        node = parse_expression(node)
    kind = node[0]
    if kind == "license":
        return [node[1]]
    if kind == "with":
        return [f"{node[1]} WITH {node[2]}"]
    return license_ids(node[1]) + license_ids(node[2])


def evaluate_expression(expression, accepts) -> bool:
    """OR = any, AND = all; leaves are tested via accepts(license_id)."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    kind = node[0]
    if kind == "or":
        return evaluate_expression(node[1], accepts) or evaluate_expression(node[2], accepts)
    if kind == "and":
        return evaluate_expression(node[1], accepts) and evaluate_expression(node[2], accepts)
    if kind == "with":
        return bool(accepts(f"{node[1]} WITH {node[2]}"))
    return bool(accepts(node[1]))


def _norm(s: str) -> str:
    return s.strip().lower()


@dataclass(frozen=True)
class LicensePolicy:
    allow: frozenset = frozenset()
    deny: frozenset = frozenset()
    copyleft: frozenset = DEFAULT_COPYLEFT

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft"):
            value = frozenset(_norm(x) for x in getattr(self, name))
            object.__setattr__(self, name, value)


def _matches(lic: str, ids: frozenset) -> bool:
    n = _norm(lic)
    if n in ids:
        return True
    base = n.split(" with ")[0]
    return base in ids or base.rstrip("+") in ids


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str
    decision: str  # allow | review | deny
    reason: str


@dataclass
class GateResult:
    decisions: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == "allow" for d in self.decisions)

    @property
    def denied(self) -> list:
        return [d for d in self.decisions if d.decision == "deny"]

    @property
    def review(self) -> list:
        return [d for d in self.decisions if d.decision == "review"]


def _decide(expression: str, policy: LicensePolicy) -> tuple[str, str]:
    try:
        tree = parse_expression(expression)
    except LicenseExpressionError as exc:
        return "deny", f"invalid license expression: {exc}"

    def ok(lic: str) -> bool:
        return _matches(lic, policy.allow) and not _matches(lic, policy.deny)

    def clean(lic: str) -> bool:
        return ok(lic) and not _matches(lic, policy.copyleft)

    if evaluate_expression(tree, clean):
        return "allow", "satisfied by allowlisted licenses"
    if evaluate_expression(tree, ok):
        return "review", "requires copyleft review"
    if evaluate_expression(tree, lambda lic: not _matches(lic, policy.deny)):
        return "deny", "license not on allowlist"
    return "deny", "denylisted license"


def evaluate_components(components: Iterable, policy: LicensePolicy) -> GateResult:
    """components: mappings with name/license, or (name, license) pairs."""
    result = GateResult()
    for comp in components:
        if isinstance(comp, Mapping):
            name = str(comp.get("name", "?"))
            lic = comp.get("license")
        else:
            name, lic = comp[0], comp[1]
        if not lic:
            result.decisions.append(ComponentDecision(name, "", "deny", "missing license"))
            continue
        decision, reason = _decide(lic, policy)
        result.decisions.append(ComponentDecision(name, lic, decision, reason))
    return result
