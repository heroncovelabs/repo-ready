"""Evaluate SPDX license expressions and gate a component inventory on policy.

Pure standard library.

Expression grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := atom ("WITH" exception_id)?
    atom       := license_id ["+"] | "(" expression ")"

Operators are case-sensitive upper-case words.  Any other word that looks like
an operator (for example ``and`` or ``WITHOUT``) is rejected with
:class:`UnknownOperatorError`; every other malformed input raises
:class:`LicenseExpressionError`.  Parsing fails closed: nothing is evaluated
from a partially understood expression.

:func:`evaluate_inventory` checks each component's ``license`` expression
against a :class:`LicensePolicy`.  Each leaf license is classified as
``denied`` (on the denylist, or not on the allowlist), ``review`` (copyleft
list) or ``allowed``.  ``AND`` takes the worst side, ``OR`` the best side.
A component decision is ``allow``, ``review`` or ``deny``, or ``error`` when
its expression is malformed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "ERROR",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "OrNode",
    "PolicyError",
    "UnknownOperatorError",
    "WithNode",
    "evaluate_inventory",
    "gate_passes",
    "license_ids",
    "parse_expression",
    "policy_status",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
ERROR = "error"

_LEAF_ALLOWED = "allowed"
_LEAF_REVIEW = "review"
_LEAF_DENIED = "denied"

_OPERATORS = ("AND", "OR", "WITH")
_OPERATOR_LIKE = re.compile(r"^(and|or|with|without|not|and/or)$", re.IGNORECASE)
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX license expression."""


class UnknownOperatorError(LicenseExpressionError):
    """Raised when an operator-like word is not one of AND, OR, WITH."""


class PolicyError(ValueError):
    """Raised for a malformed policy or component inventory."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license, optionally with a ``+`` (or-later) suffix stripped into ``or_later``."""

    license_id: str
    or_later: bool = False


@dataclass(frozen=True)
class WithNode:
    """A license qualified by an exception: ``<license> WITH <exception>``."""

    license: LicenseNode
    exception: str


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = Union[LicenseNode, WithNode, AndNode, OrNode]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "OP", "ID"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char in "()":
            tokens.append(_Token(char, char, index))
            index += 1
        else:
            match = _ID_PATTERN.match(text, index)
            if match is None:
                raise LicenseExpressionError(f"unexpected character {char!r} at position {index}")
            word = match.group(0)
            end = match.end()
            # Words are delimited by whitespace or parentheses only.
            if end < len(text) and not (text[end].isspace() or text[end] in "()"):
                raise LicenseExpressionError(f"unexpected character {text[end]!r} at position {end}")
            if word in _OPERATORS:
                tokens.append(_Token("OP", word, index))
            elif _OPERATOR_LIKE.match(word):
                raise UnknownOperatorError(f"unknown operator {word!r} at position {index}")
            else:
                tokens.append(_Token("ID", word, index))
            index = end
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _is_op(self, token: _Token | None, value: str) -> bool:
        return token is not None and token.kind == "OP" and token.value == value

    def parse(self) -> Node:
        node = self._or()
        leftover = self._peek()
        if leftover is not None:
            raise LicenseExpressionError(
                f"unexpected {leftover.value!r} at position {leftover.position}"
            )
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._is_op(self._peek(), "OR"):
            self._next()
            node = OrNode(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._is_op(self._peek(), "AND"):
            self._next()
            node = AndNode(node, self._with())
        return node

    def _with(self) -> Node:
        node = self._atom()
        if self._is_op(self._peek(), "WITH"):
            self._next()
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise LicenseExpressionError("WITH must be followed by an exception identifier")
            self._next()
            if not isinstance(node, LicenseNode):
                raise LicenseExpressionError("WITH must follow a license identifier")
            return WithNode(node, exc.value)
        return node

    def _atom(self) -> Node:
        token = self._next()
        if token.kind == "(":
            node = self._or()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise LicenseExpressionError(f"unbalanced parenthesis opened at position {token.position}")
            self._next()
            return node
        if token.kind == "ID":
            if token.value.endswith("+"):
                base = token.value[:-1]
                if not base or base.endswith("+"):
                    raise LicenseExpressionError(f"malformed license identifier {token.value!r}")
                return LicenseNode(base, or_later=True)
            return LicenseNode(token.value)
        if token.kind == ")":
            raise LicenseExpressionError(f"unexpected ')' at position {token.position}")
        raise LicenseExpressionError(f"unexpected operator {token.value!r} at position {token.position}")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        TypeError: When ``text`` is not a string.
        LicenseExpressionError: When the expression is empty or malformed.
        UnknownOperatorError: When an operator-like word is not AND, OR or WITH.
    """
    if not isinstance(text, str):
        raise TypeError(f"license expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise LicenseExpressionError("license expression must not be empty")
    return _Parser(_tokenize(text), text).parse()


def license_ids(node: Node) -> list[str]:
    """Return every license identifier in ``node`` in source order (exceptions excluded).

    ``GPL-2.0+`` contributes ``GPL-2.0``.
    """
    if isinstance(node, LicenseNode):
        return [node.license_id]
    if isinstance(node, WithNode):
        return [node.license.license_id]
    return license_ids(node.left) + license_ids(node.right)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX license ids.

    A license on the denylist is always denied.  A license on the copyleft
    list needs review.  Any other license must be on the allowlist, otherwise
    it is denied (fail-closed).  Ids are compared exactly, without the ``+``.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft"):
            value = getattr(self, name)
            if not isinstance(value, (set, frozenset)):
                raise PolicyError(f"{name} must be a set or frozenset")
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    raise PolicyError(f"{name} entries must be non-empty strings")


_RANK = {_LEAF_ALLOWED: 0, _LEAF_REVIEW: 1, _LEAF_DENIED: 2}


def _leaf_status(license_id: str, policy: LicensePolicy) -> str:
    if license_id in policy.denylist:
        return _LEAF_DENIED
    if license_id in policy.copyleft:
        return _LEAF_REVIEW
    if license_id in policy.allowlist:
        return _LEAF_ALLOWED
    return _LEAF_DENIED


def _status(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, LicenseNode):
        return _leaf_status(node.license_id, policy)
    if isinstance(node, WithNode):
        return _leaf_status(node.license.license_id, policy)
    left = _status(node.left, policy)
    right = _status(node.right, policy)
    if isinstance(node, AndNode):
        # Every operand must be satisfied: the worst side wins.
        return max(left, right, key=_RANK.__getitem__)
    # OrNode: one satisfied operand is enough: the best side wins.
    return min(left, right, key=_RANK.__getitem__)


def policy_status(expression: str, policy: LicensePolicy) -> str:
    """Return ``"allowed"``, ``"review"`` or ``"denied"`` for an expression.

    Raises the same errors as :func:`parse_expression` for malformed input.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _status(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component.

    ``decision`` is :data:`ALLOW`, :data:`REVIEW`, :data:`DENY` or
    :data:`ERROR` (malformed expression).  ``reasons`` lists the licenses
    that caused a non-allow decision, or the parse error message.
    """

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


_DECISION_FOR_STATUS = {_LEAF_ALLOWED: ALLOW, _LEAF_REVIEW: REVIEW, _LEAF_DENIED: DENY}


def _component_name(component: Mapping[str, Any], index: int) -> str:
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PolicyError(f"components[{index}].name must be a non-empty string")
    return name.strip()


def _component_reasons(node: Node, policy: LicensePolicy) -> tuple[str, ...]:
    reasons: list[str] = []
    for license_id in dict.fromkeys(license_ids(node)):
        status = _leaf_status(license_id, policy)
        if status == _LEAF_DENIED:
            reasons.append(f"{license_id} is denied")
        elif status == _LEAF_REVIEW:
            reasons.append(f"{license_id} requires copyleft review")
    return tuple(reasons)


def evaluate_inventory(components: Iterable[Mapping[str, Any]], policy: LicensePolicy) -> list[ComponentDecision]:
    """Decide every component of an inventory, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` expression.  A malformed expression yields an :data:`ERROR`
    decision rather than an exception, so the other components still evaluate.

    Raises:
        PolicyError: When the inventory or a component's fields are malformed.
        TypeError: When ``policy`` is not a :class:`LicensePolicy`.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise PolicyError("components must be a list or tuple of mappings")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise PolicyError(f"components[{index}] must be a mapping")
        name = _component_name(component, index)
        expression = component.get("license")
        if not isinstance(expression, str) or not expression.strip():
            raise PolicyError(f"components[{index}].license must be a non-empty string")
        try:
            node = parse_expression(expression)
        except LicenseExpressionError as error:
            decisions.append(ComponentDecision(name, expression, ERROR, (str(error),)))
            continue
        status = _status(node, policy)
        reasons = () if status == _LEAF_ALLOWED else _component_reasons(node, policy)
        decisions.append(ComponentDecision(name, expression, _DECISION_FOR_STATUS[status], reasons))
    return decisions


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """Return True only when every decision is :data:`ALLOW`.

    An empty inventory passes.  Any ``deny``, ``review`` or ``error`` fails
    the gate (fail-closed).
    """
    return all(decision.decision == ALLOW for decision in decisions)
