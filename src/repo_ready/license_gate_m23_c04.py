"""Evaluate SPDX license expressions and gate dependency inventories by policy.

A recursive-descent parser turns an SPDX expression into a small AST. ``AND``
binds tighter than ``OR``, ``WITH`` binds to a single license identifier, and
parentheses group. Malformed expressions and unknown operators raise
:class:`SPDXExpressionError`; the inventory gate treats them as denials
(fail-closed).

Only the Python standard library is used. No network access is performed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "COPYLEFT_PREFIXES",
    "DENY",
    "REVIEW",
    "And",
    "Component",
    "ComponentDecision",
    "License",
    "LicensePolicy",
    "Or",
    "SPDXExpressionError",
    "evaluate_inventory",
    "evaluate_spdx_expression",
    "gate_passes",
    "parse_spdx_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

OPERATORS: tuple[str, ...] = ("AND", "OR", "WITH")

COPYLEFT_PREFIXES: tuple[str, ...] = (
    "GPL-",
    "LGPL-",
    "AGPL-",
    "MPL-",
    "EPL-",
    "EUPL-",
    "CDDL-",
    "OSL-",
    "SSPL-",
)

_TOKEN_RE = re.compile(r"[()]|[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with ``+`` and ``WITH`` exception."""

    identifier: str
    or_later: bool = False
    exception: str | None = None


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")" or "WORD"
    text: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SPDXExpressionError(
                f"unexpected character {text[pos]!r} at position {pos}"
            )
        value = match.group()
        kind = value if value in ("(", ")") else "WORD"
        tokens.append(_Token(kind, value, pos))
        pos = match.end()
    return tokens


def _describe(tok: _Token) -> str:
    if tok.kind == "WORD" and tok.text.isalpha() and tok.text.isupper():
        return f"unknown operator {tok.text!r}"
    return f"unexpected token {tok.text!r} at position {tok.pos}"


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXExpressionError("empty license expression")
        node = self._or()
        tok = self._peek()
        if tok is not None:
            raise SPDXExpressionError(_describe(tok))
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise SPDXExpressionError("unexpected end of license expression")
        self._pos += 1
        return tok

    def _is_op(self, name: str) -> bool:
        tok = self._peek()
        return tok is not None and tok.kind == "WORD" and tok.text == name

    def _or(self) -> Node:
        node = self._and()
        while self._is_op("OR"):
            self._pos += 1
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._is_op("AND"):
            self._pos += 1
            node = And(node, self._with())
        return node

    def _with(self) -> Node:
        node, simple = self._atom()
        if not self._is_op("WITH"):
            return node
        if not simple:
            raise SPDXExpressionError(
                "WITH must directly follow a license identifier, not a group"
            )
        self._pos += 1
        tok = self._next()
        if tok.kind != "WORD" or tok.text.endswith("+"):
            raise SPDXExpressionError(f"invalid exception after WITH at position {tok.pos}")
        if tok.text.upper() in OPERATORS:
            raise SPDXExpressionError(f"missing exception identifier before {tok.text!r}")
        assert isinstance(node, License)
        return License(node.identifier, node.or_later, tok.text)

    def _atom(self) -> tuple[Node, bool]:
        tok = self._next()
        if tok.kind == "(":
            node = self._or()
            close = self._next()
            if close.kind != ")":
                raise SPDXExpressionError(_describe(close))
            return node, False
        if tok.kind == ")":
            raise SPDXExpressionError(f"unexpected ')' at position {tok.pos}")
        if tok.text in OPERATORS:
            raise SPDXExpressionError(f"operator {tok.text!r} has no left operand")
        if tok.text.upper() in OPERATORS:
            raise SPDXExpressionError(
                f"operators must be uppercase, found {tok.text!r}"
            )
        or_later = tok.text.endswith("+")
        identifier = tok.text[:-1] if or_later else tok.text
        return License(identifier, or_later, None), True


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        SPDXExpressionError: if the text is not a string, is empty, is
            syntactically malformed, or uses an unknown operator.
    """
    if not isinstance(text, str):
        raise SPDXExpressionError("license expression must be a string")
    return _Parser(text).parse()


def evaluate_spdx_expression(expression: Union[str, Node], allows: Callable[[License], bool]) -> bool:
    """Return whether the expression holds when each leaf license is judged by ``allows``.

    ``AND`` requires both sides, ``OR`` requires either side.
    """
    node = parse_spdx_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return bool(allows(node))
    if isinstance(node, And):
        return evaluate_spdx_expression(node.left, allows) and evaluate_spdx_expression(node.right, allows)
    if isinstance(node, Or):
        return evaluate_spdx_expression(node.left, allows) or evaluate_spdx_expression(node.right, allows)
    raise SPDXExpressionError(f"unknown expression node {type(node).__name__}")


def _leaves(node: Node) -> list[License]:
    if isinstance(node, License):
        return [node]
    return _leaves(node.left) + _leaves(node.right)


def _matches(lic: License, entries: frozenset[str]) -> bool:
    if lic.identifier.upper() in entries:
        return True
    return lic.exception is not None and f"{lic.identifier} WITH {lic.exception}".upper() in entries


def _is_copyleft(lic: License, prefixes: tuple[str, ...]) -> bool:
    ident = lic.identifier.upper()
    return any(ident.startswith(prefix.upper()) for prefix in prefixes)


@dataclass(frozen=True)
class LicensePolicy:
    """Dependency license policy.

    ``allowlist`` of ``None`` means no allowlist is enforced. ``denylist`` entries
    and ``allowlist`` entries are license identifiers, or ``"ID WITH EXCEPTION"``.
    Matching is case-insensitive.
    """

    allowlist: Iterable[str] | None = None
    denylist: Iterable[str] = ()
    copyleft_review: bool = True
    copyleft_prefixes: tuple[str, ...] = COPYLEFT_PREFIXES

    def __post_init__(self) -> None:
        if self.allowlist is not None:
            object.__setattr__(self, "allowlist", frozenset(e.upper() for e in self.allowlist))
        object.__setattr__(self, "denylist", frozenset(e.upper() for e in self.denylist))


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license_expression: str | None
    decision: str  # ALLOW, DENY or REVIEW
    reasons: tuple[str, ...]


def _decide(expression: str | None, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if expression is None:
        return DENY, ("missing license expression",)
    try:
        node = parse_spdx_expression(expression)
    except SPDXExpressionError as exc:
        return DENY, (f"invalid license expression: {exc}",)

    def not_denied(lic: License) -> bool:
        return not _matches(lic, policy.denylist)

    def permitted(lic: License) -> bool:
        if not not_denied(lic):
            return False
        return policy.allowlist is None or _matches(lic, policy.allowlist)

    if not evaluate_spdx_expression(node, not_denied):
        denied = sorted({lic.identifier for lic in _leaves(node) if not not_denied(lic)})
        return DENY, ("denylisted license: " + ", ".join(denied),)
    if not evaluate_spdx_expression(node, permitted):
        return DENY, ("not satisfiable with allowlisted licenses",)
    if policy.copyleft_review and not evaluate_spdx_expression(
        node, lambda lic: permitted(lic) and not _is_copyleft(lic, policy.copyleft_prefixes)
    ):
        copyleft = sorted({lic.identifier for lic in _leaves(node) if _is_copyleft(lic, policy.copyleft_prefixes)})
        return REVIEW, ("copyleft license requires review: " + ", ".join(copyleft),)
    return ALLOW, ()


def evaluate_inventory(
    components: Iterable[Component | tuple[str, str | None]],
    policy: LicensePolicy | None = None,
) -> list[ComponentDecision]:
    """Decide ALLOW, DENY or REVIEW for every component, in input order.

    Components may be :class:`Component` instances or ``(name, expression)`` pairs.
    Missing or malformed expressions are denied rather than raising.
    """
    active = policy if policy is not None else LicensePolicy()
    decisions: list[ComponentDecision] = []
    for item in components:
        if isinstance(item, Component):
            name, expression = item.name, item.license_expression
        else:
            name, expression = item
        decision, reasons = _decide(expression, active)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return decisions


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """Return True only when every component is ALLOW. REVIEW and DENY both fail the gate."""
    return all(d.decision == ALLOW for d in decisions)
