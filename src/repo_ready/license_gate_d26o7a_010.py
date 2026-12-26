"""Evaluate SPDX license expressions and apply a dependency license policy gate.

The expression grammar is parsed by a recursive-descent parser::

    expression  := and_expr ( "OR" and_expr )*
    and_expr    := with_expr ( "AND" with_expr )*
    with_expr   := primary ( "WITH" exception_id )?
    primary     := license_id "+"? | "(" expression ")"

``WITH`` binds tighter than ``AND`` and ``AND`` binds tighter than ``OR``.
Malformed expressions and unknown operators raise :class:`SPDXExpressionError`.
Inside the inventory gate such expressions are reported as ``deny`` (fail-closed).

Only the Python standard library is used. No network access is performed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Callable, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "AndNode",
    "ComponentDecision",
    "LicensePolicy",
    "LicenseTerm",
    "OrNode",
    "SPDXExpressionError",
    "WithTerm",
    "evaluate_component",
    "evaluate_inventory",
    "evaluate_spdx_expression",
    "license_gate_passes",
    "parse_spdx_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_MAX_NESTING_DEPTH = 32
_OPERATORS = ("AND", "OR", "WITH")
_WORD_RE = re.compile(r"[A-Za-z0-9.\-]+")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")
_COPYLEFT_PREFIXES = ("gpl-", "lgpl-", "agpl-", "mpl-", "epl-", "eupl-", "cddl-", "osl-", "sspl-")


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX license expressions or unknown operators."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with the ``+`` (or-later) suffix."""

    id: str
    or_later: bool = False


@dataclass(frozen=True)
class WithTerm:
    """A license identifier combined with an exception via ``WITH``."""

    license: LicenseTerm
    exception: str


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = Union[LicenseTerm, WithTerm, AndNode, OrNode]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "+", "ID" or "OP"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        ch = text[pos]
        if ch.isspace():
            pos += 1
        elif ch in "()+":
            tokens.append(_Token(ch, ch, pos))
            pos += 1
        else:
            match = _WORD_RE.match(text, pos)
            if match is None:
                raise SPDXExpressionError(f"unexpected character {ch!r} at position {pos}")
            word = match.group()
            if word in _OPERATORS:
                kind = "OP"
            elif word.upper() in _OPERATORS:
                raise SPDXExpressionError(
                    f"unknown operator {word!r} at position {pos} (operators must be uppercase)"
                )
            elif _ID_RE.fullmatch(word):
                kind = "ID"
            else:
                raise SPDXExpressionError(f"invalid license identifier {word!r} at position {pos}")
            tokens.append(_Token(kind, word, pos))
            pos = match.end()
    return tokens


def _describe(tok: _Token | None) -> str:
    if tok is None:
        return "end of expression"
    return f"{tok.value!r} at position {tok.pos}"


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0
        self._depth = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise SPDXExpressionError("unexpected end of expression")
        self._index += 1
        return tok

    def _at_operator(self, value: str) -> bool:
        tok = self._peek()
        return tok is not None and tok.kind == "OP" and tok.value == value

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXExpressionError("empty license expression")
        node = self._or_expr()
        tok = self._peek()
        if tok is not None:
            if tok.kind == "ID":
                raise SPDXExpressionError(f"unknown operator {tok.value!r} at position {tok.pos}")
            raise SPDXExpressionError(f"unexpected {_describe(tok)}")
        return node

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._at_operator("OR"):
            self._index += 1
            node = OrNode(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._at_operator("AND"):
            self._index += 1
            node = AndNode(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        tok = self._advance()
        if tok.kind == "(":
            self._depth += 1
            if self._depth > _MAX_NESTING_DEPTH:
                raise SPDXExpressionError("license expression is nested too deeply")
            node = self._or_expr()
            close = self._advance()
            if close.kind != ")":
                raise SPDXExpressionError(f"expected ')' but found {_describe(close)}")
            self._depth -= 1
            return node
        if tok.kind != "ID":
            raise SPDXExpressionError(f"expected license id or '(' but found {_describe(tok)}")
        plus = False
        nxt = self._peek()
        if nxt is not None and nxt.kind == "+" and nxt.pos == tok.pos + len(tok.value):
            self._index += 1
            plus = True
        license_term = LicenseTerm(tok.value, plus)
        if self._at_operator("WITH"):
            self._index += 1
            exc = self._advance()
            if exc.kind != "ID":
                raise SPDXExpressionError(f"expected exception id after 'WITH' but found {_describe(exc)}")
            return WithTerm(license_term, exc.value)
        return license_term


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXExpressionError` for any malformed input.
    """
    if not isinstance(text, str):
        raise SPDXExpressionError("license expression must be a string")
    return _Parser(text).parse()


def _term_key(node: LicenseTerm | WithTerm) -> str:
    if isinstance(node, WithTerm):
        return f"{_term_key(node.license)} WITH {node.exception}".casefold()
    return (node.id + ("+" if node.or_later else "")).casefold()


def _base_id(node: LicenseTerm | WithTerm) -> str:
    return (node.license.id if isinstance(node, WithTerm) else node.id).casefold()


def _terms(node: Node) -> Iterable[LicenseTerm | WithTerm]:
    if isinstance(node, (AndNode, OrNode)):
        yield from _terms(node.left)
        yield from _terms(node.right)
    else:
        yield node


def _satisfied(node: Node, accepted: frozenset[str]) -> bool:
    if isinstance(node, AndNode):
        return _satisfied(node.left, accepted) and _satisfied(node.right, accepted)
    if isinstance(node, OrNode):
        return _satisfied(node.left, accepted) or _satisfied(node.right, accepted)
    return _term_key(node) in accepted


def _unavoidable(node: Node, predicate: Callable[[LicenseTerm | WithTerm], bool]) -> bool:
    """True when every way of satisfying ``node`` uses a term matching ``predicate``."""
    if isinstance(node, AndNode):
        return _unavoidable(node.left, predicate) or _unavoidable(node.right, predicate)
    if isinstance(node, OrNode):
        return _unavoidable(node.left, predicate) and _unavoidable(node.right, predicate)
    return predicate(node)


def _fold_entries(items: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(items, str):
        raise TypeError(f"{label} must be a collection of strings, not a string")
    folded = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label} entries must be non-empty strings")
        folded.add(item.strip().casefold())
    return frozenset(folded)


def evaluate_spdx_expression(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return True when ``expression`` is satisfied by the accepted license terms.

    Terms are compared case-insensitively. ``GPL-2.0+`` needs the entry
    ``GPL-2.0+``; ``MIT WITH X`` needs the entry ``MIT WITH X``.
    """
    node = parse_spdx_expression(expression) if isinstance(expression, str) else expression
    return _satisfied(node, _fold_entries(accepted, "accepted"))


@dataclass(frozen=True)
class LicensePolicy:
    """Policy for the gate.

    ``allowlist`` of None disables the allowlist check; otherwise an expression
    must be satisfiable using only allowlisted terms. ``denylist`` terms (matched
    by license id or by full ``ID WITH EXC`` term) block the component when no
    alternative avoids them. ``flag_copyleft`` routes components whose copyleft
    use is unavoidable to review.
    """

    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = frozenset()
    flag_copyleft: bool = True

    def __post_init__(self) -> None:
        if self.allowlist is not None:
            object.__setattr__(self, "allowlist", _fold_entries(self.allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _fold_entries(self.denylist, "denylist"))


@dataclass(frozen=True)
class ComponentDecision:
    """The gate outcome for one component."""

    name: str
    expression: str
    status: str  # ALLOW, REVIEW or DENY
    reasons: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def _is_copyleft(node: LicenseTerm | WithTerm) -> bool:
    return _base_id(node).startswith(_COPYLEFT_PREFIXES)


def evaluate_component(name: str, expression: str, policy: LicensePolicy | None = None) -> ComponentDecision:
    """Decide ALLOW, REVIEW or DENY for a component's license expression.

    A malformed expression is always DENY (fail-closed).
    """
    policy = policy or LicensePolicy()
    try:
        node = parse_spdx_expression(expression)
    except SPDXExpressionError as exc:
        return ComponentDecision(name, expression, DENY, (f"malformed SPDX expression: {exc}",))

    deny_reasons: list[str] = []
    review_reasons: list[str] = []
    if policy.denylist:
        if _unavoidable(node, lambda t: _base_id(t) in policy.denylist or _term_key(t) in policy.denylist):
            for term in _terms(node):
                if _base_id(term) in policy.denylist or _term_key(term) in policy.denylist:
                    deny_reasons.append(f"denylisted license: {_term_key(term)}")
    if policy.allowlist is not None and not _satisfied(node, policy.allowlist):
        deny_reasons.append("expression cannot be satisfied by the allowlist")
    if policy.flag_copyleft and _unavoidable(node, _is_copyleft):
        copyleft = sorted({_term_key(t) for t in _terms(node) if _is_copyleft(t)})
        review_reasons.append("copyleft license requires review: " + ", ".join(copyleft))

    if deny_reasons:
        return ComponentDecision(name, expression, DENY, tuple(deny_reasons + review_reasons))
    if review_reasons:
        return ComponentDecision(name, expression, REVIEW, tuple(review_reasons))
    return ComponentDecision(name, expression, ALLOW)


def evaluate_inventory(
    components: Mapping[str, str] | Iterable[tuple[str, str]],
    policy: LicensePolicy | None = None,
) -> list[ComponentDecision]:
    """Evaluate ``{name: expression}`` or ``[(name, expression), ...]`` in order."""
    items = components.items() if isinstance(components, Mapping) else components
    return [evaluate_component(name, expression, policy) for name, expression in items]


def license_gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """True only when every component decision is ALLOW (empty inventory passes)."""
    return all(decision.status == ALLOW for decision in decisions)
