"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser using the SPDX
precedence ``WITH`` > ``AND`` > ``OR`` and parentheses for grouping::

    expr     := and_expr ("OR" and_expr)*
    and_expr := term ("AND" term)*
    term     := "(" expr ")" | ID ["WITH" ID]

Operators must be upper case.  Anything the grammar does not accept
(unbalanced parentheses, dangling operators, adjacent identifiers such as an
unknown operator ``XOR``, stray characters, empty input) raises
:class:`LicenseExpressionError`; the gate treats such components as failures
(fail closed).

``evaluate_policy`` checks a component inventory against allowlist, denylist
and copyleft-review lists.  For ``A OR B`` the best alternative is chosen; for
``A AND B`` the worst requirement wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

__all__ = [
    "LicenseExpressionError",
    "License",
    "BoolOp",
    "parse_expression",
    "licenses_in",
    "evaluate_expression",
    "LicensePolicy",
    "evaluate_component",
    "evaluate_policy",
]

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")
_KEYWORDS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


@dataclass(frozen=True)
class License:
    """A license id, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None

    @property
    def key(self) -> str:
        return self.id if self.exception is None else f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class BoolOp:
    """An ``AND`` / ``OR`` node."""

    op: str
    operands: tuple[Any, ...]


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if not text[pos:].strip():
            break
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise LicenseExpressionError(
                f"unexpected character {text[pos:].lstrip()[0]!r} in {text!r}"
            )
        tokens.append(m.group(0).strip())
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> str:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self) -> Any:
        if not self.tokens:
            raise LicenseExpressionError("empty expression")
        node = self.expr()
        if self.peek() is not None:
            raise LicenseExpressionError(f"unexpected token {self.peek()!r}")
        return node

    def expr(self) -> Any:
        return self._chain("OR", self.and_expr)

    def and_expr(self) -> Any:
        return self._chain("AND", self.term)

    def _chain(self, op: str, sub: Any) -> Any:
        operands = [sub()]
        while self.peek() == op:
            self.take()
            operands.append(sub())
        return operands[0] if len(operands) == 1 else BoolOp(op, tuple(operands))

    def term(self) -> Any:
        tok = self.take()
        if tok == "(":
            node = self.expr()
            if self.peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self.take()
            return node
        if tok == ")" or tok in _KEYWORDS:
            raise LicenseExpressionError(f"unexpected token {tok!r}")
        if self.peek() == "WITH":
            self.take()
            exc = self.take()
            if exc in ("(", ")") or exc in _KEYWORDS:
                raise LicenseExpressionError(f"invalid exception {exc!r}")
            return License(tok, exc)
        return License(tok)


def parse_expression(text: str) -> License | BoolOp:
    """Parse ``text`` into a :class:`License` / :class:`BoolOp` tree."""
    return _Parser(_tokenize(text)).parse()


def licenses_in(node: License | BoolOp) -> list[License]:
    """All leaf licenses of a parsed tree, in order."""
    if isinstance(node, License):
        return [node]
    return [leaf for child in node.operands for leaf in licenses_in(child)]


def evaluate_expression(expression: str | License | BoolOp, accepted: Iterable[str]) -> bool:
    """True if the expression is satisfiable using only ``accepted`` licenses.

    Matching is case-insensitive.  A ``WITH`` leaf is matched by its full
    ``ID WITH EXCEPTION`` form only.
    """
    ok = {a.lower() for a in accepted}
    node = parse_expression(expression) if isinstance(expression, str) else expression

    def ev(n: Any) -> bool:
        if isinstance(n, License):
            return n.key.lower() in ok
        results = (ev(c) for c in n.operands)
        return all(results) if n.op == "AND" else any(results)

    return ev(node)


# Ranks: lower is better.
_ALLOWED, _REVIEW, _UNLISTED, _DENIED = 0, 1, 2, 3
_REASONS = {
    _ALLOWED: "allowed",
    _REVIEW: "copyleft review required",
    _UNLISTED: "not on allowlist",
    _DENIED: "denied",
}


@dataclass(frozen=True)
class LicensePolicy:
    """Allow / deny / copyleft-review license lists (case-insensitive)."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            values = frozenset(s.lower() for s in getattr(self, name))
            object.__setattr__(self, name, values)

    def rank(self, lic: License) -> int:
        """Classify one license; deny beats review beats allow."""
        keys = [lic.key.lower()]
        if lic.exception is not None:
            keys.append(lic.id.lower())
        if any(k in self.deny for k in keys):
            return _DENIED
        if any(k in self.copyleft_review for k in keys):
            return _REVIEW
        # An exception-qualified license is allowed only by its full form.
        if lic.key.lower() in self.allow:
            return _ALLOWED
        return _UNLISTED


def _rank_tree(node: Any, policy: LicensePolicy) -> int:
    if isinstance(node, License):
        return policy.rank(node)
    ranks = [_rank_tree(c, policy) for c in node.operands]
    return max(ranks) if node.op == "AND" else min(ranks)


def evaluate_component(name: str, expression: Any, policy: LicensePolicy) -> dict[str, Any]:
    """Decide one component: ``pass``, ``review`` or ``fail``."""
    if not isinstance(expression, str):
        return {"component": name, "license": expression, "decision": "fail",
                "reason": "missing license expression"}
    try:
        tree = parse_expression(expression)
    except LicenseExpressionError as exc:
        return {"component": name, "license": expression, "decision": "fail",
                "reason": f"invalid license expression: {exc}"}
    rank = _rank_tree(tree, policy)
    decision = {_ALLOWED: "pass", _REVIEW: "review"}.get(rank, "fail")
    return {"component": name, "license": expression, "decision": decision,
            "reason": _REASONS[rank]}


def evaluate_policy(
    components: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    policy: LicensePolicy,
) -> dict[str, Any]:
    """Evaluate an inventory.

    ``components`` is either a ``{name: expression}`` mapping or an iterable
    of ``{"name": ..., "license": ...}`` mappings.  The result is a JSON-ready
    dict with per-component ``decisions``, a ``summary`` and ``passed`` (true
    only when every component passes, so ``review`` blocks the gate).
    """
    if isinstance(components, Mapping):
        items = list(components.items())
    else:
        items = [(c.get("name", ""), c.get("license")) for c in components]
    decisions = [evaluate_component(str(n), e, policy) for n, e in items]
    summary = {"pass": 0, "review": 0, "fail": 0}
    for d in decisions:
        summary[d["decision"]] += 1
    return {
        "passed": summary["review"] == 0 and summary["fail"] == 0,
        "summary": summary,
        "decisions": decisions,
    }
