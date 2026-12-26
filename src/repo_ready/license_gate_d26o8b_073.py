"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a tree using a recursive-descent parser with the usual SPDX
precedence (``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses
override).  :func:`evaluate_expression` decides whether such a tree is
satisfied by a set of allowed license identifiers.

:func:`evaluate_inventory` applies a policy to a component inventory.  Each
component is a mapping with a non-empty string ``name`` and a non-empty string
``license`` expression.  The policy is a mapping with optional lists
``allowlist``, ``denylist`` and ``copyleft_review`` of license identifiers
(``copyleft_review`` identifiers are matched like ``allowlist`` entries but
flag the component for human review).

Malformed expressions and unknown operators raise :class:`SpdxSyntaxError`
(fail-closed).  Every component receives a :class:`ComponentDecision` whose
``status`` is one of :data:`STATUSES`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "STATUSES",
    "And",
    "ComponentDecision",
    "License",
    "Or",
    "SpdxSyntaxError",
    "With",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"
STATUSES: tuple[str, ...] = (ALLOW, DENY, REVIEW)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(
    r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.+\-:]*))"
)


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally ``+`` (or-later) suffixed."""

    identifier: str

    def __str__(self) -> str:
        return self.identifier


@dataclass(frozen=True)
class With:
    """``license WITH exception``."""

    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction of two or more operands."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return "(" + " AND ".join(str(o) for o in self.operands) + ")"


@dataclass(frozen=True)
class Or:
    """Disjunction of two or more operands."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return "(" + " OR ".join(str(o) for o in self.operands) + ")"


Node = Union[License, With, And, Or]


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``status`` is ``allow``, ``deny`` or ``review``.  ``reasons`` lists the
    rule that produced a non-allow status (empty when allowed).
    """

    name: str
    expression: str
    status: str
    reasons: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into ``(``, ``)`` and word tokens, rejecting stray characters."""
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(f"unexpected character {text[pos:].lstrip()[:1]!r} at offset {pos}")
        tokens.append(match.group(1) or match.group(2) or match.group(3))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr ('OR' and_expr)*."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or_expr()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r}")
        return node

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._take()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._take()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._take()
            if isinstance(node, Or) or isinstance(node, And):
                raise SpdxSyntaxError("WITH must follow a license identifier")
            exception = self._take()
            if exception == "(" or exception == ")" or exception in _OPERATORS:
                raise SpdxSyntaxError(f"expected exception identifier, got {exception!r}")
            node = With(node, exception)
        return node

    def _primary(self) -> Node:
        token = self._take()
        if token == "(":
            node = self._or_expr()
            if self._take() != ")":
                raise SpdxSyntaxError("expected ')'")
            return node
        if token == ")" or token in _OPERATORS:
            raise SpdxSyntaxError(f"unexpected token {token!r}")
        return License(token)


def parse_expression(expression: object) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises:
        SpdxSyntaxError: When ``expression`` is not a non-empty string, has
            unbalanced parentheses, a dangling or misplaced operator, an
            unknown character, or a ``WITH`` without an exception identifier.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(expression).__name__}")
    if not expression.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(expression)
    return _Parser(tokens).parse()


def _identifiers(node: Node) -> set[str]:
    """Return every license identifier referenced anywhere in ``node``."""
    if isinstance(node, License):
        return {node.identifier}
    if isinstance(node, With):
        return {node.license.identifier}
    found: set[str] = set()
    for operand in node.operands:
        found |= _identifiers(operand)
    return found


def _satisfied(node: Node, allowed: frozenset[str]) -> bool:
    """Return whether ``node`` holds when only ``allowed`` identifiers are permitted.

    A ``WITH`` term holds when its license is allowed; the exception is not
    looked up, because the policy lists licenses rather than exceptions.
    """
    if isinstance(node, License):
        return node.identifier in allowed
    if isinstance(node, With):
        return node.license.identifier in allowed
    if isinstance(node, And):
        return all(_satisfied(operand, allowed) for operand in node.operands)
    return any(_satisfied(operand, allowed) for operand in node.operands)


def evaluate_expression(expression: object, allowed: object) -> bool:
    """Return whether ``expression`` is satisfied by the ``allowed`` identifiers.

    ``allowed`` is a collection of license identifiers (strings).  ``AND``
    requires every operand, ``OR`` requires any operand, and ``WITH`` is
    satisfied by its license alone.

    Raises:
        SpdxSyntaxError: When ``expression`` is malformed.
        TypeError: When ``allowed`` is not a list, tuple, set or frozenset of strings.
    """
    if not isinstance(allowed, (list, tuple, set, frozenset)):
        raise TypeError(f"allowed must be a collection, got {type(allowed).__name__}")
    if any(not isinstance(item, str) for item in allowed):
        raise TypeError("allowed identifiers must be strings")
    tree = parse_expression(expression)
    return _satisfied(tree, frozenset(allowed))


def _as_identifier_set(policy: Mapping[str, Any], key: str) -> frozenset[str]:
    value = policy.get(key, [])
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"policy[{key!r}] must be a list of strings")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise TypeError(f"policy[{key!r}] must contain only non-empty strings")
    return frozenset(item.strip() for item in value)


def _decide(name: str, expression: str, tree: Node, policy: Mapping[str, Any]) -> ComponentDecision:
    """Apply deny, then allow, then review rules to one parsed component."""
    denied = _as_identifier_set(policy, "denylist")
    allowed = _as_identifier_set(policy, "allowlist")
    review = _as_identifier_set(policy, "copyleft_review")
    identifiers = _identifiers(tree)

    # Deny first: a component that can only be satisfied through denied
    # licenses is rejected.  Use the complement of the denylist as the
    # permitted set so OR alternatives still count.
    if not _satisfied(tree, frozenset(identifiers - denied)):
        hits = sorted(identifiers & denied)
        return ComponentDecision(name, expression, DENY, tuple(f"denylisted: {h}" for h in hits))

    # Copyleft-review licenses are usable after human review, so they count as
    # acceptable here; the review rule below then flags them.
    if not _satisfied(tree, allowed | review):
        return ComponentDecision(name, expression, DENY, ("not allowlisted",))

    flagged = sorted(identifiers & review)
    if flagged:
        return ComponentDecision(
            name, expression, REVIEW, tuple(f"copyleft review: {f}" for f in flagged)
        )
    return ComponentDecision(name, expression, ALLOW, ())


def evaluate_inventory(components: object, policy: object) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    ``components`` is a list or tuple of mappings with a non-empty string
    ``name`` and a non-empty string ``license`` expression.  ``policy`` is a
    mapping whose optional ``allowlist``, ``denylist`` and ``copyleft_review``
    values are lists of license identifiers.

    Decision rules, applied in order:
      1. ``deny`` when the expression cannot be satisfied without a denylisted
         license (OR alternatives are considered).
      2. ``deny`` when the expression is not satisfied by the allowlist or
         the ``copyleft_review`` list.
      3. ``review`` when the expression uses a ``copyleft_review`` license.
      4. ``allow`` otherwise.

    Raises:
        TypeError: When ``components`` or ``policy`` has the wrong shape.
        SpdxSyntaxError: When a component's license expression is malformed
            (fail-closed; the whole inventory is rejected).
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, Mapping):
        raise TypeError(f"policy must be a mapping, got {type(policy).__name__}")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise TypeError(f"components[{index}] must be a mapping")
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError(f"components[{index}].license must be a non-empty string")
        tree = parse_expression(expression)
        decisions.append(_decide(name.strip(), expression.strip(), tree, policy))
    return decisions
