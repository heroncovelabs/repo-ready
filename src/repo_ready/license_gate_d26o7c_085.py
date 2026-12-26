"""SPDX license expression evaluator and repository license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression such
as ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into an AST
using a recursive-descent parser.  Operator precedence is ``WITH`` binds to a
single license id, then ``AND`` binds tighter than ``OR``.  Malformed text
(empty input, unbalanced parentheses, dangling operators, unknown operators
such as a lowercase ``and`` that is not a keyword, or a ``WITH`` without an
exception id) raises :class:`SpdxSyntaxError`; the gate fails closed on it.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory.  Each component is a mapping with a non-empty string ``name`` and a
non-empty string ``license`` expression.  Every component gets a
:class:`ComponentDecision` whose ``status`` is one of :data:`STATUSES`:

- ``deny``: no alternative is satisfiable.  A license id that is denied, or
  not on the allowlist, fails closed.  ``AND`` fails when any operand fails;
  ``OR`` fails only when every alternative fails.
- ``review``: the best satisfiable alternative is a copyleft id.
- ``allow``: the best satisfiable alternative is a non-copyleft allowed id.
- ``invalid``: the expression is malformed; fail-closed.

Evaluation is a boolean satisfiability check over the AST, so ``A OR B`` is
allowed when either side is allowed and ``A AND B`` only when both are.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "INVALID",
    "REVIEW",
    "STATUSES",
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "LicensePolicy",
    "OrNode",
    "SpdxSyntaxError",
    "WithNode",
    "evaluate_inventory",
    "license_ids",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
INVALID = "invalid"
STATUSES: tuple[str, ...] = (ALLOW, REVIEW, DENY, INVALID)

# Common copyleft license ids that need human review by default.
DEFAULT_COPYLEFT: frozenset[str] = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EPL-2.0",
    }
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+:]*$")
_KEYWORDS = frozenset({"AND", "OR", "WITH"})


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions (fail-closed)."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally carrying an exception id via WithNode."""

    license_id: str


@dataclass(frozen=True)
class WithNode:
    """A license id qualified by an exception id (``<license> WITH <exception>``)."""

    license_id: str
    exception_id: str


@dataclass(frozen=True)
class AndNode:
    """Conjunction of two or more operands."""

    operands: tuple["Node", ...]


@dataclass(frozen=True)
class OrNode:
    """Disjunction of two or more operands."""

    operands: tuple["Node", ...]


Node = Union[LicenseNode, WithNode, AndNode, OrNode]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char in "()":
            tokens.append(char)
            index += 1
        else:
            end = index
            while end < len(text) and not text[end].isspace() and text[end] not in "()":
                end += 1
            tokens.append(text[index:end])
            index = end
    return tokens


class _Parser:
    """Recursive-descent parser:

    expr     := and_expr ( "OR" and_expr )*
    and_expr := primary ( "AND" primary )*
    primary  := "(" expr ")" | license ( "WITH" exception )?
    """

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expr()
            closing = self._peek()
            if closing != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._next()
            return node
        if token == ")":
            raise SpdxSyntaxError(f"unexpected ')' in {self._text!r}")
        license_id = _check_id(token, self._text)
        if self._peek() == "WITH":
            self._next()
            exception = self._next()
            if exception in ("(", ")") or exception in _KEYWORDS:
                raise SpdxSyntaxError(f"WITH needs an exception id in {self._text!r}")
            return WithNode(license_id, _check_id(exception, self._text))
        return LicenseNode(license_id)


def _check_id(token: str, text: str) -> str:
    if token in _KEYWORDS:
        raise SpdxSyntaxError(f"operator {token!r} is missing an operand in {text!r}")
    if not _ID_RE.match(token):
        raise SpdxSyntaxError(f"invalid license id {token!r} in {text!r}")
    return token


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: When ``text`` is not a non-empty string or is malformed.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(_tokenize(text), text).parse()


def license_ids(node: Node) -> list[str]:
    """Return every license id in ``node`` in source order (exceptions excluded)."""
    if isinstance(node, LicenseNode):
        return [node.license_id]
    if isinstance(node, WithNode):
        return [node.license_id]
    ids: list[str] = []
    for operand in node.operands:
        ids.extend(license_ids(operand))
    return ids


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review rules.

    ``allowed`` and ``denied`` hold license ids; ``copyleft`` defaults to
    :data:`DEFAULT_COPYLEFT`.  A license id that is denied is always denied,
    even when it is also listed as allowed.  A license id that is neither
    allowed nor denied is denied (fail-closed).  A copyleft id that is allowed
    still yields ``review``.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft: frozenset[str] = DEFAULT_COPYLEFT


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component: ``status`` is one of :data:`STATUSES`."""

    name: str
    expression: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "status": self.status,
            "reason": self.reason,
        }


def _leaf_status(license_id: str, policy: LicensePolicy) -> str:
    if license_id in policy.denied:
        return DENY
    if license_id not in policy.allowed:
        return DENY
    if license_id in policy.copyleft:
        return REVIEW
    return ALLOW


def _rank(status: str) -> int:
    return {ALLOW: 0, REVIEW: 1, DENY: 2}[status]


def _status(node: Node, policy: LicensePolicy) -> str:
    """Return the best achievable status of ``node`` (OR picks the best side)."""
    if isinstance(node, (LicenseNode, WithNode)):
        return _leaf_status(node.license_id, policy)
    statuses = [_status(operand, policy) for operand in node.operands]
    if isinstance(node, AndNode):
        return max(statuses, key=_rank)
    return min(statuses, key=_rank)


def _decide(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, expression, INVALID, str(error))
    status = _status(node, policy)
    reasons = {
        ALLOW: "satisfies the allowlist",
        REVIEW: "requires copyleft review",
        DENY: "rejected by license policy",
    }
    return ComponentDecision(name, expression, status, reasons[status])


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` expression.  A component with a malformed record or expression
    yields an ``invalid`` decision (fail-closed) instead of raising.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy`` is
            not a :class:`LicensePolicy`.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            decisions.append(
                ComponentDecision(f"components[{index}]", "", INVALID, "component must be a mapping")
            )
            continue
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            decisions.append(
                ComponentDecision(f"components[{index}]", "", INVALID, "name must be a non-empty string")
            )
            continue
        if not isinstance(expression, str):
            decisions.append(ComponentDecision(name, "", INVALID, "license must be a string"))
            continue
        decisions.append(_decide(name, expression, policy))
    return decisions
