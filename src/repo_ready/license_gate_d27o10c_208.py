"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_spdx_expression` is a recursive-descent
parser for SPDX license expressions.  Grammar (``AND`` binds tighter than
``OR``, ``WITH`` binds to a single license identifier)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := ( "(" expression ")" | license-id [ "WITH" exception-id ] )
    license-id := idstring [ "+" ]

Malformed expressions and unknown operators raise
:class:`LicenseExpressionError` (fail-closed).

Each leaf license is classified against a :class:`LicensePolicy` as
``allow``, ``review`` (copyleft that needs human review) or ``deny``.
Expressions combine statuses like SPDX choices: ``AND`` requires both sides
so the weaker status wins, ``OR`` lets the consumer choose so the better
status wins.  :func:`evaluate_inventory` applies this to every component
and :func:`check_license_policy` returns a :class:`LicenseGateReport` whose
``passed`` flag is true only when every component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Optional, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "And",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicenseGateReport",
    "LicensePolicy",
    "Or",
    "License",
    "check_license_policy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_spdx_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}
_OPERATORS = ("AND", "OR", "WITH")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")
_COPYLEFT_RE = re.compile(
    r"^(?:A|L)?GPL(?:-|$)|^MPL(?:-|$)|^EPL-|^EUPL-|^CDDL-|^OSL-|^SSPL-|^CPAL-",
    re.IGNORECASE,
)


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally ``+`` (or later) and ``WITH`` an exception."""

    identifier: str
    or_later: bool = False
    exception: Optional[str] = None

    def __str__(self) -> str:
        text = self.identifier + ("+" if self.or_later else "")
        if self.exception is not None:
            text += " WITH " + self.exception
        return text


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char in "()":
            tokens.append(char)
            pos += 1
        else:
            match = _WORD_RE.match(text, pos)
            if match is None:
                raise LicenseExpressionError(
                    f"unexpected character {char!r} at offset {pos}"
                )
            tokens.append(match.group())
            pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> Optional[str]:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or()
        token = self._peek()
        if token is not None:
            if token.isalpha() and token not in _OPERATORS:
                raise LicenseExpressionError(f"unknown operator {token!r}")
            raise LicenseExpressionError(f"unexpected token {token!r}")
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek() == "OR":
            self._pos += 1
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek() == "AND":
            self._pos += 1
            node = And(node, self._with())
        return node

    def _with(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._or()
            if self._peek() != ")":
                raise LicenseExpressionError("missing closing parenthesis")
            self._pos += 1
            return node
        license_ = _license_from_token(token)
        if self._peek() == "WITH":
            self._pos += 1
            exception = self._next()
            if exception in _OPERATORS or exception in ("(", ")") or exception.endswith("+"):
                raise LicenseExpressionError(
                    f"invalid license exception {exception!r}"
                )
            license_ = License(license_.identifier, license_.or_later, exception)
        return license_


def _license_from_token(token: str) -> License:
    if token in _OPERATORS or token in ("(", ")"):
        raise LicenseExpressionError(f"unexpected token {token!r}")
    or_later = token.endswith("+")
    identifier = token[:-1] if or_later else token
    if not identifier:
        raise LicenseExpressionError(f"invalid license identifier {token!r}")
    return License(identifier, or_later)


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into a tree of :class:`License`/:class:`And`/:class:`Or`.

    Raises :class:`LicenseExpressionError` for empty input, malformed syntax,
    unbalanced parentheses, misplaced ``WITH`` or unknown operators.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return _Parser(tokens).parse()


def evaluate_expression(node: Union[Node, str], status_of: Callable[[License], str]) -> str:
    """Combine leaf statuses over a parsed expression.

    ``status_of`` maps each :class:`License` leaf to ``allow``, ``review`` or
    ``deny``.  ``AND`` yields the weaker of its operands, ``OR`` the stronger.
    """
    if isinstance(node, str):
        node = parse_spdx_expression(node)
    if isinstance(node, License):
        status = status_of(node)
        if status not in _RANK:
            raise ValueError(f"unknown status {status!r}")
        return status
    left = evaluate_expression(node.left, status_of)
    right = evaluate_expression(node.right, status_of)
    if isinstance(node, And):
        return min(left, right, key=_RANK.__getitem__)
    return max(left, right, key=_RANK.__getitem__)


def _leaves(node: Node) -> Iterator[License]:
    if isinstance(node, License):
        yield node
    else:
        yield from _leaves(node.left)
        yield from _leaves(node.right)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and extra copyleft identifiers (case-insensitive).

    Decision for a single license: denylisted -> ``deny``; allowlisted ->
    ``allow``; copyleft (GPL, LGPL, AGPL, MPL, EPL, EUPL, CDDL, ... or listed in
    ``copyleft_ids``) -> ``review``; anything else -> ``deny`` (fail-closed).
    """

    allowlist: frozenset = frozenset()
    denylist: frozenset = frozenset()
    copyleft_ids: frozenset = frozenset()

    def license_status(self, license_: License) -> str:
        key = license_.identifier.casefold()
        if key in {d.casefold() for d in self.denylist}:
            return DENY
        if key in {a.casefold() for a in self.allowlist}:
            return ALLOW
        if _COPYLEFT_RE.match(license_.identifier) or key in {
            c.casefold() for c in self.copyleft_ids
        }:
            return REVIEW
        return DENY


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: Optional[str]
    license: Optional[str]
    status: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


@dataclass(frozen=True)
class LicenseGateReport:
    decisions: tuple

    @property
    def passed(self) -> bool:
        return all(d.status == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple:
        return tuple(d for d in self.decisions if d.status != ALLOW)


def _decide(name: str, version: Optional[str], expression: Optional[str], policy: LicensePolicy) -> ComponentDecision:
    if expression is None or not str(expression).strip():
        return ComponentDecision(name, version, None, DENY, "missing license")
    node = parse_spdx_expression(str(expression))
    leaves = {str(lic): policy.license_status(lic) for lic in _leaves(node)}
    status = evaluate_expression(node, policy.license_status)
    reason = "; ".join(f"{lic}: {leaf_status}" for lic, leaf_status in leaves.items())
    return ComponentDecision(name, version, str(expression).strip(), status, reason)


def evaluate_inventory(components: Iterable[Mapping], policy: LicensePolicy) -> tuple:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with ``name`` (required), optional ``version``
    and ``license`` (SPDX expression).  A missing license is denied; a malformed
    expression raises :class:`LicenseExpressionError`.
    """
    decisions = []
    for component in components:
        if not isinstance(component, Mapping):
            raise TypeError("each component must be a mapping")
        name = component.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("component name must be a non-empty string")
        decisions.append(
            _decide(name, component.get("version"), component.get("license"), policy)
        )
    return tuple(decisions)


def check_license_policy(components: Iterable[Mapping], policy: LicensePolicy) -> LicenseGateReport:
    """Evaluate an inventory and wrap the decisions in a :class:`LicenseGateReport`."""
    return LicenseGateReport(evaluate_inventory(components, policy))
