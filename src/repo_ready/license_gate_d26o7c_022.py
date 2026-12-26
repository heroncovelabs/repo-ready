"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parseExpression` turns an SPDX expression into
an immutable tree using a recursive-descent parser.  Operator precedence is
``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``;
parentheses group.  Malformed text, empty expressions and unknown operators
raise :class:`SpdxSyntaxError` (fail-closed).

:func:`evaluateInventory` checks a component inventory against three policies:

- ``allowlist``: every license of a component must be in the allowed set;
- ``denylist``: no license of a component may be in the denied set;
- ``copyleft_review``: a component whose expression mentions a copyleft
  license needs review.

Each component receives a :class:`ComponentDecision` with ``status`` one of
:data:`PASS`, :data:`FAIL`, :data:`REVIEW`.  A component fails when its
expression cannot be satisfied by allowed licenses or is hit by the denylist.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "AndNode",
    "ComponentDecision",
    "FAIL",
    "LicenseNode",
    "OrNode",
    "PASS",
    "REVIEW",
    "SpdxSyntaxError",
    "WithNode",
    "evaluateExpression",
    "evaluateInventory",
    "parseExpression",
]

PASS = "pass"
FAIL = "fail"
REVIEW = "review"

#: Common copyleft license identifiers that require review.
COPYLEFT_IDS: frozenset[str] = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CC-BY-SA-4.0",
        "EPL-1.0",
        "EPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "OSL-3.0",
    }
)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.\-+:]+)")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license identifier, optionally with ``+`` (or-later)."""

    license_id: str

    def licenses(self) -> frozenset[str]:
        return frozenset({self.license_id})


@dataclass(frozen=True)
class WithNode:
    """A license qualified by an exception, for example ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: "Expression"
    exception: str

    def licenses(self) -> frozenset[str]:
        return self.license.licenses()


@dataclass(frozen=True)
class AndNode:
    """Conjunction of two or more sub-expressions."""

    operands: tuple["Expression", ...]

    def licenses(self) -> frozenset[str]:
        return frozenset().union(*(operand.licenses() for operand in self.operands))


@dataclass(frozen=True)
class OrNode:
    """Disjunction of two or more sub-expressions."""

    operands: tuple["Expression", ...]

    def licenses(self) -> frozenset[str]:
        return frozenset().union(*(operand.licenses() for operand in self.operands))


Expression = Union[LicenseNode, WithNode, AndNode, OrNode]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character {stripped[position]!r} at {position}")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        node = self._or()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _or(self) -> Expression:
        operands = [self._and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and(self) -> Expression:
        operands = [self._with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _with(self) -> Expression:
        node = self._atom()
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in _OPERATORS or exception in ("(", ")"):
                raise SpdxSyntaxError(f"expected exception id after WITH in {self._text!r}")
            if isinstance(node, WithNode):
                raise SpdxSyntaxError(f"chained WITH is not allowed in {self._text!r}")
            node = WithNode(node, exception)
        return node

    def _atom(self) -> Expression:
        token = self._advance()
        if token == "(":
            node = self._or()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._advance()
            return node
        if token in (")",) or token in _OPERATORS:
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._text!r}")
        return LicenseNode(token)


def parseExpression(text: object) -> Expression:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: When ``text`` is not a string, is empty, contains
            unknown characters, unknown operators, unbalanced parentheses or
            a dangling operator.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens, text).parse()


def evaluateExpression(node: Expression, allowed: frozenset[str] | set[str]) -> bool:
    """Return True when ``node`` is satisfied using only ``allowed`` licenses.

    AND requires every operand, OR requires any operand, a WITH node is
    satisfied when its license is.
    """
    if isinstance(node, LicenseNode):
        return node.license_id in allowed
    if isinstance(node, WithNode):
        return evaluateExpression(node.license, allowed)
    if isinstance(node, AndNode):
        return all(evaluateExpression(operand, allowed) for operand in node.operands)
    if isinstance(node, OrNode):
        return any(evaluateExpression(operand, allowed) for operand in node.operands)
    raise SpdxSyntaxError(f"unknown expression node {type(node).__name__}")


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component.

    ``status`` is :data:`PASS`, :data:`FAIL` or :data:`REVIEW`; ``reasons``
    lists why, in a fixed order, and is empty for a pass.
    """

    name: str
    license: str
    status: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "license": self.license,
            "status": self.status,
            "reasons": list(self.reasons),
        }


def _normalise_ids(value: object, name: str) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"{name} must be a list, tuple or set of license ids or None")
    ids: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must contain only non-empty strings, got {item!r}")
        ids.add(item.strip())
    return frozenset(ids)


def _decide(name: str, license_text: str, allowlist, denylist) -> ComponentDecision:
    try:
        node = parseExpression(license_text)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, license_text, FAIL, (f"syntax error: {error}",))
    licenses = node.licenses()
    reasons: list[str] = []
    if denylist is not None:
        usable = licenses - denylist
        if not evaluateExpression(node, usable):
            hit = sorted(licenses & denylist)
            reasons.append(f"denied license: {', '.join(hit)}")
    if allowlist is not None and not reasons:
        if not evaluateExpression(node, allowlist):
            reasons.append("license not in allowlist")
    if reasons:
        return ComponentDecision(name, license_text, FAIL, tuple(reasons))
    non_copyleft = licenses - COPYLEFT_IDS
    if licenses & COPYLEFT_IDS and not evaluateExpression(node, non_copyleft):
        hit = sorted(licenses & COPYLEFT_IDS)
        return ComponentDecision(
            name, license_text, REVIEW, (f"copyleft license needs review: {', '.join(hit)}",)
        )
    return ComponentDecision(name, license_text, PASS)


def evaluateInventory(components: object, allowlist: object = None, denylist: object = None) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` holding an SPDX expression.  An expression that fails to parse
    is a FAIL decision (fail-closed).  Policies:

    - ``allowlist`` (optional): the expression must be satisfiable using only
      these license ids, otherwise FAIL.
    - ``denylist`` (optional): the expression must be satisfiable without any
      of these ids, otherwise FAIL.  A denied license chosen by an OR
      alternative does not fail the component when another choice is allowed.
    - copyleft review: when the expression is only satisfiable with a copyleft
      license (see :data:`COPYLEFT_IDS`), the decision is REVIEW.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a policy is
            neither ``None`` nor a list, tuple or set.
        ValueError: When a component is not a mapping with a non-empty name
            and a string license, or a policy holds a blank id.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allowed = _normalise_ids(allowlist, "allowlist")
    denied = _normalise_ids(denylist, "denylist")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise ValueError(f"components[{index}] must be a mapping")
        name = component.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        license_text = component.get("license")
        if not isinstance(license_text, str):
            raise ValueError(f"components[{index}].license must be a string")
        decisions.append(_decide(name.strip(), license_text, allowed, denied))
    return decisions
