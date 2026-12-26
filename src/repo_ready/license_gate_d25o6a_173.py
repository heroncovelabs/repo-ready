"""SPDX license expression evaluator and repository dependency license policy gate.

Pure standard library.

:func:`parseSpdxExpression` turns an SPDX license expression such as
``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into an AST
using a recursive-descent parser.  Operator precedence is ``WITH`` binds to a
single license id, ``AND`` binds tighter than ``OR``, and parentheses group.
Operators are case-sensitive (``AND``, ``OR``, ``WITH``) as the SPDX spec
requires.  Anything malformed or unknown raises :class:`SpdxSyntaxError`
(fail-closed).

:func:`evaluateComponents` takes a component inventory (a list or tuple of
mappings with a non-empty string ``name`` and a string ``license`` expression)
and a policy mapping with optional keys:

- ``allow``: license ids that are acceptable.
- ``deny``: license ids that are forbidden.
- ``copyleft``: license ids that need human review.

Each component gets one :class:`ComponentDecision` whose ``status`` is one of
:data:`STATUSES`.  A compound expression is evaluated as a whole: an ``OR``
is satisfied when any branch is acceptable, an ``AND`` needs every branch.
A license is *denied* when it is on the deny list, *review* when it is on the
copyleft list and otherwise *allowed* when it is on the allow list.  Ids on no
list are *unlisted* and are not acceptable (fail-closed).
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
    "STATUSES",
    "UNLISTED",
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "OrNode",
    "SpdxSyntaxError",
    "WithNode",
    "evaluateComponents",
    "evaluateExpression",
    "parseSpdxExpression",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"
UNLISTED = "unlisted"
STATUSES: tuple[str, ...] = (ALLOWED, DENIED, REVIEW, UNLISTED)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\(|\)|[A-Za-z0-9.+\-:_]+|\S")
_ID_RE = re.compile(r"^[A-Za-z0-9.\-+:_]+$")


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression, unknown operator or bad input."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class WithNode:
    """A license with an exception: ``<license> WITH <exception>``."""

    license: LicenseNode
    exception: str


@dataclass(frozen=True)
class AndNode:
    """Conjunction of two or more operands."""

    operands: tuple["SpdxNode", ...]


@dataclass(frozen=True)
class OrNode:
    """Disjunction of two or more operands."""

    operands: tuple["SpdxNode", ...]


SpdxNode = Union[LicenseNode, WithNode, AndNode, OrNode]


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``status`` is one of :data:`STATUSES`; ``licenses`` lists every license id
    found in the expression (sorted, unique); ``reason`` explains the outcome.
    """

    name: str
    expression: str
    status: str
    licenses: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["licenses"] = list(self.licenses)
        return data


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        if token.isspace():
            continue
        if token in ("(", ")"):
            tokens.append(token)
        elif _ID_RE.match(token) or token in _OPERATORS:
            tokens.append(token)
        else:
            raise SpdxSyntaxError(f"unexpected character {token!r} in expression {text!r}")
    return tokens


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr ('OR' and_expr)*."""

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._text = text

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> SpdxNode:
        node = self._or_expr()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r} in expression {self._text!r}")
        return node

    def _or_expr(self) -> SpdxNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> SpdxNode:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _primary(self) -> SpdxNode:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._advance() != ")":
                raise SpdxSyntaxError(f"expected ')' in expression {self._text!r}")
            return node
        if token in _OPERATORS or token == ")":
            raise SpdxSyntaxError(f"unexpected token {token!r} in expression {self._text!r}")
        license_node = LicenseNode(token)
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in _OPERATORS or exception in ("(", ")"):
                raise SpdxSyntaxError(
                    f"expected exception id after WITH in expression {self._text!r}"
                )
            return WithNode(license_node, exception)
        return license_node


def parseSpdxExpression(text: object) -> SpdxNode:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: When ``text`` is not a non-blank string, contains an
            unexpected character, unbalanced parentheses, a dangling operator,
            an operator in license position, or a ``WITH`` without an exception.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be blank")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError(f"expression {text!r} has no license ids")
    return _Parser(tokens, text).parse()


_POLICY_KEYS = ("allow", "deny", "copyleft")


def _normalise_policy(policy: object) -> dict[str, frozenset[str]]:
    """Validate a policy mapping and return its three id sets.

    Missing keys mean an empty list.  Unknown keys, non-list/tuple/set values
    and blank ids raise :class:`ValueError`; a non-mapping raises
    :class:`TypeError`.
    """
    if not isinstance(policy, Mapping):
        raise TypeError(f"policy must be a mapping, got {type(policy).__name__}")
    unknown = sorted(str(key) for key in policy if key not in _POLICY_KEYS)
    if unknown:
        raise ValueError(f"unknown policy keys: {', '.join(unknown)}")
    sets: dict[str, frozenset[str]] = {}
    for key in _POLICY_KEYS:
        values = policy.get(key, ())
        if not isinstance(values, (list, tuple, set, frozenset)):
            raise ValueError(f"policy {key!r} must be a list of license ids")
        ids: set[str] = set()
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"policy {key!r} contains a blank or non-string id: {value!r}")
            ids.add(value.strip())
        sets[key] = frozenset(ids)
    return sets


def _leaf_status(license_id: str, lists: dict[str, frozenset[str]]) -> str:
    # Deny beats review, review beats allow: a copyleft id that is also
    # allowed still needs a human to look at it.
    if license_id in lists["deny"]:
        return DENIED
    if license_id in lists["copyleft"]:
        return REVIEW
    if license_id in lists["allow"]:
        return ALLOWED
    return UNLISTED


def _node_status(node: SpdxNode, lists: dict[str, frozenset[str]]) -> str:
    if isinstance(node, LicenseNode):
        return _leaf_status(node.license_id, lists)
    if isinstance(node, WithNode):
        return _leaf_status(node.license.license_id, lists)
    statuses = [_node_status(operand, lists) for operand in node.operands]
    if isinstance(node, AndNode):
        # Every branch must be acceptable: one denial sinks the conjunction.
        for status in (DENIED, REVIEW, UNLISTED):
            if status in statuses:
                return status
        return ALLOWED
    # OR: one acceptable branch is enough; otherwise report the least bad one.
    for status in (ALLOWED, REVIEW, UNLISTED):
        if status in statuses:
            return status
    return DENIED


def _collect_ids(node: SpdxNode, found: set[str]) -> None:
    if isinstance(node, LicenseNode):
        found.add(node.license_id)
    elif isinstance(node, WithNode):
        found.add(node.license.license_id)
    else:
        for operand in node.operands:
            _collect_ids(operand, found)


def evaluateExpression(text: object, policy: object) -> str:
    """Return the policy status of one SPDX expression.

    The result is one of :data:`STATUSES`.

    Raises:
        SpdxSyntaxError: When ``text`` is not a well-formed expression.
        TypeError: When ``policy`` is not a mapping.
        ValueError: When ``policy`` has unknown keys or invalid ids.
    """
    lists = _normalise_policy(policy)
    return _node_status(parseSpdxExpression(text), lists)


def _component_name(component: Mapping, index: int) -> str:
    field = f"components[{index}]"
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{field}.name must be a non-empty string")
    return name.strip()


def evaluateComponents(components: object, policy: object) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` SPDX expression.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy`` is
            not a mapping.
        ValueError: When a component is not a mapping, has a blank name, or
            the policy is invalid.
        SpdxSyntaxError: When a component's license expression is malformed.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    lists = _normalise_policy(policy)
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise ValueError(f"components[{index}] must be a mapping")
        name = _component_name(component, index)
        expression = component.get("license")
        if not isinstance(expression, str):
            raise ValueError(f"components[{index}].license must be an SPDX expression string")
        tree = parseSpdxExpression(expression)
        found: set[str] = set()
        _collect_ids(tree, found)
        status = _node_status(tree, lists)
        decisions.append(
            ComponentDecision(
                name=name,
                expression=expression.strip(),
                status=status,
                licenses=tuple(sorted(found)),
                reason=_reason(status, sorted(found), lists),
            )
        )
    return decisions


def _reason(status: str, licenses: list[str], lists: dict[str, frozenset[str]]) -> str:
    listed = ", ".join(licenses)
    if status == ALLOWED:
        return f"expression satisfied by allowed license(s): {listed}"
    if status == DENIED:
        return f"expression forbidden by deny list: {listed}"
    if status == REVIEW:
        return f"expression needs copyleft review: {listed}"
    return f"expression has license(s) on no policy list: {listed}"
