"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

PASS = "pass"
REVIEW = "review"
FAIL = "fail"
_RANK = {PASS: 0, REVIEW: 1, FAIL: 2}

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(f"unexpected character at {pos}: {text[pos:pos + 1]!r}")
        if m.group(1):
            tokens.append(("(", "("))
        elif m.group(2):
            tokens.append((")", ")"))
        else:
            word = m.group(3)
            if word in _OPERATORS:
                tokens.append((word, word))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(f"unknown operator: {word!r} (operators are uppercase)")
            else:
                tokens.append(("ID", word))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.or_expr()
        if self.i != len(self.tokens):
            raise LicenseExpressionError(f"unexpected token: {self.tokens[self.i][1]!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = ("OR", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.with_expr()
        while self.peek() == "AND":
            self.take()
            node = ("AND", node, self.with_expr())
        return node

    def with_expr(self):
        kind = self.peek()
        if kind == "(":
            self.take()
            node = self.or_expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.take()
            if self.peek() == "WITH":
                raise LicenseExpressionError("WITH cannot follow a parenthesized expression")
            return node
        if kind == "ID":
            lic = self.take()[1]
            if self.peek() == "WITH":
                self.take()
                if self.peek() != "ID":
                    raise LicenseExpressionError("WITH requires an exception identifier")
                return ("WITH", lic, self.take()[1])
            return ("LIC", lic)
        if kind is None:
            raise LicenseExpressionError("unexpected end of expression")
        raise LicenseExpressionError(f"unexpected token: {self.tokens[self.i][1]!r}")


def parse_expression(text: str):
    """Parse an SPDX expression into a nested tuple AST."""
    return _Parser(_tokenize(text)).parse()


def _norm(s: str) -> str:
    return s.strip().casefold()


def evaluate_expression(text: str, accepted: Iterable[str]) -> bool:
    """True if the expression is satisfiable using only `accepted` licenses.

    A WITH term is satisfied by "LIC WITH EXC" or by the exact combined entry;
    the bare license alone does not satisfy an exception term unless listed
    as the combined form.
    """
    ok = {_norm(a) for a in accepted}

    def ev(node) -> bool:
        tag = node[0]
        if tag == "LIC":
            return _norm(node[1]) in ok
        if tag == "WITH":
            return _norm(f"{node[1]} WITH {node[2]}") in ok
        if tag == "AND":
            return ev(node[1]) and ev(node[2])
        return ev(node[1]) or ev(node[2])

    return ev(parse_expression(text))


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


def _leaf_status(label: str, bare: str, allow, deny, copyleft) -> tuple[str, str]:
    keys = {_norm(label), _norm(bare)}
    if keys & deny:
        return FAIL, f"{label} is denylisted"
    if keys & allow:
        return PASS, f"{label} is allowlisted"
    if keys & copyleft:
        return REVIEW, f"{label} is copyleft and needs review"
    return FAIL, f"{label} is not in the allowlist"


def _judge(node, allow, deny, copyleft) -> tuple[str, str]:
    tag = node[0]
    if tag == "LIC":
        return _leaf_status(node[1], node[1], allow, deny, copyleft)
    if tag == "WITH":
        label = f"{node[1]} WITH {node[2]}"
        return _leaf_status(label, node[1], allow, deny, copyleft)
    left = _judge(node[1], allow, deny, copyleft)
    right = _judge(node[2], allow, deny, copyleft)
    if tag == "AND":
        return max(left, right, key=lambda r: _RANK[r[0]])
    return min(left, right, key=lambda r: _RANK[r[0]])


def evaluate_components(
    components: Sequence[Mapping[str, object]],
    allowlist: Iterable[str] = (),
    denylist: Iterable[str] = (),
    copyleft: Iterable[str] = (),
) -> GateReport:
    """Evaluate components ({name, version, license}) against the policy.

    Denylist beats allowlist, which beats copyleft review; anything else fails.
    AND takes the worst branch, OR the best branch.
    """
    allow = {_norm(x) for x in allowlist}
    deny = {_norm(x) for x in denylist}
    cl = {_norm(x) for x in copyleft}
    report = GateReport()
    for comp in components:
        if not isinstance(comp, Mapping):
            raise LicenseExpressionError("component must be a mapping")
        unknown = set(comp) - {"name", "version", "license"}
        if unknown:
            raise LicenseExpressionError(f"unknown component keys: {sorted(map(str, unknown))}")
        for key in ("name", "version"):
            val = comp.get(key)
            if not isinstance(val, str) or not val.strip():
                raise LicenseExpressionError(f"component {key} must be a non-empty string")
        name = comp["name"]
        version = comp["version"]
        expr = comp.get("license")
        if not isinstance(expr, str) or not expr.strip():
            report.decisions.append(Decision(name, version, str(expr or ""), FAIL, "missing license"))
            continue
        try:
            status, reason = _judge(parse_expression(expr), allow, deny, cl)
        except LicenseExpressionError as exc:
            status, reason = FAIL, f"invalid license expression: {exc}"
        report.decisions.append(Decision(name, version, expr, status, reason))
    return report
