"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression (``AND``, ``OR``, ``WITH`` and parentheses) into a small syntax
tree with a recursive-descent parser.  Malformed text, including unknown
operators, raises :class:`LicenseExpressionError`.

Policy decisions are made per license, in this order:

- ``deny`` if the id is on the denied list, or on no list at all;
- ``review`` if the id is on the copyleft review list;
- ``allow`` if the id is on the allowed list.

When several lists name the same id, the denied list wins.  A ``X WITH Y``
term is looked up as a whole first; if no list names the whole term, the
base license ``X`` alone decides.  Expressions are combined with ``OR``
taking the best decision of its operands and ``AND`` the worst.

Identifiers match case-insensitively.  :func:`evaluate_inventory` judges each
component on its own: a missing, malformed or unparsable license is denied
with a reason and the remaining components are still judged.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import re

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateResult",
    "LicenseExpressionError",
    "LicensePolicy",
    "License",
    "Or",
    "decide_license",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Rank of each decision: higher is worse.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_ID_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class License:
    """A simple license id, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None

    def text(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple[object, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[object, ...]


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "(", ")"
    value: str


def _norm(text: str) -> str:
    return " ".join(text.split()).upper()


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("(", ch))
            i += 1
        elif ch == ")":
            tokens.append(_Token(")", ch))
            i += 1
        elif ch in _ID_CHARS:
            j = i
            while j < n and text[j] in _ID_CHARS:
                j += 1
            word = text[i:j]
            if j < n and text[j] == "+":
                word += "+"
                j += 1
            if word in _OPERATORS:
                tokens.append(_Token(word, word))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"unknown operator {word!r}: operators must be upper-case AND, OR, WITH"
                )
            else:
                tokens.append(_Token("ID", word))
            i = j
        else:
            raise LicenseExpressionError(f"unexpected character {ch!r} at position {i}")
    return tokens


class _Parser:
    """Recursive-descent parser.

    expr        := and_expr ( OR and_expr )*
    and_expr    := with_expr ( AND with_expr )*
    with_expr   := atom ( WITH ID )?
    atom        := ID | '(' expr ')'
    """

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return tok

    def _check_no_stray_id(self) -> None:
        tok = self._peek()
        if tok is not None and tok.kind == "ID":
            raise LicenseExpressionError(f"unknown operator or unexpected token {tok.value!r}")

    def parse(self) -> object:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            self._check_no_stray_id()
            raise LicenseExpressionError(f"unexpected token {tok.value!r}")
        return node

    def _expr(self) -> object:
        operands = [self._and_expr()]
        while self._peek() is not None and self._peek().kind == "OR":
            self._next()
            operands.append(self._and_expr())
        self._check_no_stray_id()
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> object:
        operands = [self._with_expr()]
        while self._peek() is not None and self._peek().kind == "AND":
            self._next()
            operands.append(self._with_expr())
        self._check_no_stray_id()
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> object:
        node = self._atom()
        self._check_no_stray_id()
        if self._peek() is not None and self._peek().kind == "WITH":
            self._next()
            if not isinstance(node, License) or node.exception is not None:
                raise LicenseExpressionError("WITH must follow a simple license id")
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise LicenseExpressionError("WITH must be followed by an exception id")
            self._next()
            if exc.value.endswith("+"):
                raise LicenseExpressionError(f"exception id {exc.value!r} cannot end in '+'")
            node = License(node.id, exc.value)
            self._check_no_stray_id()
        return node

    def _atom(self) -> object:
        tok = self._next()
        if tok.kind == "ID":
            return License(tok.value)
        if tok.kind == "(":
            node = self._expr()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self._next()
            return node
        raise LicenseExpressionError(f"unexpected token {tok.value!r}")


def parse_expression(text: str) -> object:
    """Parse an SPDX license expression into a tree of License/And/Or nodes.

    Raises :class:`LicenseExpressionError` for malformed input.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review license ids (case-insensitive)."""

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = frozenset(_norm(v) for v in getattr(self, name))
            object.__setattr__(self, name, values)

    def listed(self, key: str) -> bool:
        return key in self.allowed or key in self.denied or key in self.review

    def decide(self, key: str) -> str:
        """Decide one normalized key (id or ``ID WITH EXC``) from the lists."""
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return DENY


@dataclass(frozen=True)
class Verdict:
    """Decision for an expression plus the per-license decisions behind it."""

    decision: str
    leaves: tuple[tuple[str, str, str], ...]  # (license text, decision, why)

    def reason(self) -> str:
        return "; ".join(f"{text}: {dec} ({why})" for text, dec, why in self.leaves)


def _leaf(node: License, policy: LicensePolicy) -> tuple[str, str, str]:
    text = node.text()
    if node.exception is not None:
        whole = _norm(text)
        if policy.listed(whole):
            dec = policy.decide(whole)
            return text, dec, f"listed as whole expression {whole!r}"
    base = _norm(node.id)
    dec = policy.decide(base)
    if dec == DENY and not policy.listed(base):
        why = "not on any policy list"
    elif dec == DENY:
        why = "denied"
    elif dec == REVIEW:
        why = "copyleft review"
    else:
        why = "allowed"
    return text, dec, why


def _evaluate_node(node: object, policy: LicensePolicy) -> tuple[str, list[tuple[str, str, str]]]:
    if isinstance(node, License):
        leaf = _leaf(node, policy)
        return leaf[1], [leaf]
    if isinstance(node, Or):
        parts = [_evaluate_node(op, policy) for op in node.operands]
        dec = min((p[0] for p in parts), key=_RANK.__getitem__)
    elif isinstance(node, And):
        parts = [_evaluate_node(op, policy) for op in node.operands]
        dec = max((p[0] for p in parts), key=_RANK.__getitem__)
    else:  # pragma: no cover - parser only produces the node types above
        raise LicenseExpressionError(f"unknown expression node {node!r}")
    leaves: list[tuple[str, str, str]] = []
    for _, sub in parts:
        leaves.extend(sub)
    return dec, leaves


def evaluate_expression(text: str, policy: LicensePolicy) -> Verdict:
    """Parse and evaluate an SPDX expression against ``policy``.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    dec, leaves = _evaluate_node(parse_expression(text), policy)
    return Verdict(decision=dec, leaves=tuple(leaves))


def decide_license(license_id: str, policy: LicensePolicy) -> str:
    """Decision for a single license id (no expression syntax)."""
    return _leaf(License(license_id), policy)[1]


@dataclass(frozen=True)
class ComponentDecision:
    name: str | None
    license: object
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def _judge(component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(None, None, DENY, "malformed component: expected a mapping")
    name = component.get("name")
    name = name if isinstance(name, str) else None
    lic = component.get("license")
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(name, lic, DENY, "missing license")
    if not isinstance(lic, str):
        return ComponentDecision(name, lic, DENY, f"malformed license: expected a string, not {type(lic).__name__}")
    try:
        verdict = evaluate_expression(lic, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, lic, DENY, f"malformed license expression: {exc}")
    return ComponentDecision(name, lic, verdict.decision, verdict.reason())


def evaluate_inventory(components: Iterable[object], policy: LicensePolicy) -> GateResult:
    """Judge each component's license expression; never stops at the first failure."""
    return GateResult(tuple(_judge(c, policy) for c in components))
