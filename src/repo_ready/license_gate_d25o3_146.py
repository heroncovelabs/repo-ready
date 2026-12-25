"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression such as
``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a small
tree.  Operators are case-sensitive as SPDX requires: ``AND``, ``OR`` and
``WITH``.  ``AND`` binds tighter than ``OR``; ``WITH`` attaches an exception
id to a single license id.  Any malformed text or unknown operator raises
:class:`SpdxSyntaxError` (fail-closed).

:func:`evaluate_policy` takes a list of components (mappings with a
non-empty string ``name`` and a string ``license`` expression) and a policy
mapping with the optional keys below, and returns one
:class:`ComponentDecision` per component, in input order:

- ``allow``: license ids that are acceptable.
- ``deny``: license ids that are never acceptable.
- ``copyleft_review``: license ids that need human review.

A component is ``denied`` when its expression cannot be satisfied by allowed
licenses, ``review`` when it needs copyleft review, otherwise ``allowed``.
Expression semantics:

- ``A AND B``: satisfied only when both sides are acceptable.
- ``A OR B``: satisfied when either side is acceptable.
- ``A WITH X``: the license id ``A`` is judged; the exception is ignored.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Union

__all__ = [
    "ALLOWED",
    "DENIED",
    "REVIEW",
    "ComponentDecision",
    "SpdxSyntaxError",
    "And",
    "License",
    "Or",
    "With",
    "evaluate_policy",
    "parse_expression",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.\-+:_]+)")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class License:
    """A single SPDX license id, optionally with a ``WITH`` exception."""

    id: str
    exception: str | None = None


@dataclass(frozen=True)
class With:
    """A license with an exception: ``license WITH exception``."""

    license: License
    exception: str


@dataclass(frozen=True)
class And:
    """Conjunction of two sub-expressions."""

    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    """Disjunction of two sub-expressions."""

    left: "Node"
    right: "Node"


Node = Union[License, With, And, Or]


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component."""

    name: str
    license: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character {stripped[pos]!r} at position {pos}")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser.

    Grammar::

        expr     := and_expr ( "OR" and_expr )*
        and_expr := with_expr ( "AND" with_expr )*
        with_expr := atom ( "WITH" ID )?
        atom     := ID | "(" expr ")"
    """

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression in {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expr()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r} in {self._text!r}")
        return node

    def _expr(self) -> Node:
        node = self._and()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._with())
        return node

    def _with(self) -> Node:
        node = self._atom()
        if self._peek() == "WITH":
            self._advance()
            exception = self._identifier("exception id")
            if not isinstance(node, License) or node.exception is not None:
                raise SpdxSyntaxError(f"WITH must follow a single license id in {self._text!r}")
            node = With(node, exception)
        return node

    def _identifier(self, what: str) -> str:
        token = self._advance()
        if token in ("(", ")") or token in _OPERATORS:
            raise SpdxSyntaxError(f"expected {what}, got {token!r} in {self._text!r}")
        return token

    def _atom(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expr()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._advance()
            return node
        if token == ")" or token in _OPERATORS:
            raise SpdxSyntaxError(f"expected license id, got {token!r} in {self._text!r}")
        return License(token)


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises:
        SpdxSyntaxError: For non-string, empty, malformed or unknown-operator input.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"license expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("empty license expression")
    return _Parser(_tokenize(text), text).parse()


def _leaf_id(node: License | With) -> str:
    return node.id if isinstance(node, License) else node.license.id


def _status(node: Node, policy: "_Policy") -> str:
    """Return ``allowed``, ``review`` or ``denied`` for one expression node."""
    if isinstance(node, (License, With)):
        lid = _leaf_id(node)
        if lid in policy.deny:
            return DENIED
        if lid in policy.review:
            return REVIEW
        if lid in policy.allow:
            return ALLOWED
        return DENIED
    left = _status(node.left, policy)
    right = _status(node.right, policy)
    order = {ALLOWED: 0, REVIEW: 1, DENIED: 2}
    if isinstance(node, And):
        return max(left, right, key=order.__getitem__)
    return min(left, right, key=order.__getitem__)


@dataclass(frozen=True)
class _Policy:
    allow: frozenset
    deny: frozenset
    review: frozenset


def _id_set(policy: Mapping, key: str) -> frozenset:
    value = policy.get(key, ())
    if isinstance(value, str) or not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"policy[{key!r}] must be a list of license ids")
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"policy[{key!r}] contains a blank or non-string id")
    return frozenset(item.strip() for item in value)


def evaluate_policy(components: object, policy: object) -> list[ComponentDecision]:
    """Decide every component against ``policy``.

    Args:
        components: list or tuple of mappings with non-empty string ``name``
            and string ``license`` expression.
        policy: mapping with optional ``allow``, ``deny`` and
            ``copyleft_review`` lists of license ids.

    Returns:
        One :class:`ComponentDecision` per component, in input order.

    Raises:
        TypeError: When ``components`` or ``policy`` has the wrong type.
        ValueError: When a component is malformed or a policy list is invalid.
        SpdxSyntaxError: When a component's license expression is malformed.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple")
    if not isinstance(policy, Mapping):
        raise TypeError("policy must be a mapping")
    resolved = _Policy(
        allow=_id_set(policy, "allow"),
        deny=_id_set(policy, "deny"),
        review=_id_set(policy, "copyleft_review"),
    )
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise ValueError(f"components[{index}] must be a mapping")
        name = component.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        expression = component.get("license")
        if not isinstance(expression, str):
            raise ValueError(f"components[{index}].license must be a string")
        tree = parse_expression(expression)
        status = _status(tree, resolved)
        reasons = {
            ALLOWED: "license expression satisfied by allow list",
            REVIEW: "license expression requires copyleft review",
            DENIED: "license expression not satisfied by policy",
        }
        decisions.append(
            ComponentDecision(name.strip(), expression.strip(), status, reasons[status])
        )
    return decisions
