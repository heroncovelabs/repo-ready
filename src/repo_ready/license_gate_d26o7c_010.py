"""SPDX license expression evaluator and repository dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a tree using a recursive-descent parser with the grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id | "(" expression ")"

``AND`` binds tighter than ``OR``; operators are case-sensitive as SPDX
requires.  Malformed input and unknown operators raise
:class:`SpdxSyntaxError` (fail-closed).

:func:`evaluate_gate` takes a component inventory (a list or tuple of
mappings with a non-empty string ``name`` and a string ``license``
expression) and a policy mapping with optional keys:

- ``allow``: license ids that are acceptable.
- ``deny``: license ids that are forbidden.
- ``copyleft``: license ids that need review.

Each component receives a :class:`ComponentDecision` with ``status`` one of
:data:`ALLOWED`, :data:`DENIED` or :data:`REVIEW`.  A component is
``ALLOWED`` when its expression can be satisfied with allowed licenses only,
``REVIEW`` when it needs a copyleft license to be satisfied (and no
all-allowed way exists), and ``DENIED`` otherwise.  A malformed expression
raises :class:`SpdxSyntaxError` instead of producing a decision.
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
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "OrNode",
    "PolicyError",
    "SpdxSyntaxError",
    "WithNode",
    "evaluate_gate",
    "evaluate_expression",
    "parse_expression",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"
STATUSES: tuple[str, ...] = (ALLOWED, REVIEW, DENIED)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.\-+:]+)")
_ID_RE = re.compile(r"^[A-Za-z0-9.\-]+(\+)?$")
_EXCEPTION_RE = re.compile(r"^[A-Za-z0-9.\-]+$")


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


class PolicyError(ValueError):
    """Raised for a malformed component inventory or policy."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally with an exception (``WITH``)."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    """All operands must be satisfied."""

    operands: tuple["Node", ...]


@dataclass(frozen=True)
class OrNode:
    """At least one operand must be satisfied."""

    operands: tuple["Node", ...]


@dataclass(frozen=True)
class WithNode:
    """A license with an exception; the exception is stored on the license."""

    license: "LicenseNode"
    exception: str


Node = Union[LicenseNode, AndNode, OrNode, WithNode]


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
    """Recursive-descent parser over the token list."""

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._expression()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r} in {self._text!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._take()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._take()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._take()
            exception = self._take()
            if exception in _OPERATORS or exception in ("(", ")") or not _EXCEPTION_RE.match(exception):
                raise SpdxSyntaxError(f"invalid exception id {exception!r} in {self._text!r}")
            if not isinstance(node, LicenseNode) or node.exception is not None:
                raise SpdxSyntaxError(f"WITH must follow a single license id in {self._text!r}")
            return WithNode(node, exception)
        return node

    def _primary(self) -> Node:
        token = self._take()
        if token == "(":
            node = self._expression()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._take()
            return node
        if token == ")":
            raise SpdxSyntaxError(f"unexpected ')' in {self._text!r}")
        if token in _OPERATORS:
            raise SpdxSyntaxError(f"operator {token!r} without operand in {self._text!r}")
        if not _ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r} in {self._text!r}")
        return LicenseNode(token)


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into a node tree.

    Raises:
        SpdxSyntaxError: When ``text`` is not a non-empty string or is malformed.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(_tokenize(text), text).parse()


_RANK = {ALLOWED: 0, REVIEW: 1, DENIED: 2}


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component.

    ``status`` is one of :data:`ALLOWED`, :data:`REVIEW` or :data:`DENIED`.
    ``message`` explains the decision in one sentence.
    """

    name: str
    license: str
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _id_set(policy: Mapping[str, Any], key: str) -> frozenset[str]:
    value = policy.get(key, ())
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, set, frozenset)):
        raise PolicyError(f"policy {key!r} must be a list of license ids")
    ids: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise PolicyError(f"policy {key!r} must contain only non-empty strings")
        ids.add(item.strip())
    return frozenset(ids)


def _load_policy(policy: object) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    if not isinstance(policy, Mapping):
        raise PolicyError(f"policy must be a mapping, got {type(policy).__name__}")
    unknown = set(policy) - {"allow", "deny", "copyleft"}
    if unknown:
        raise PolicyError(f"unknown policy key(s): {', '.join(sorted(map(str, unknown)))}")
    allow = _id_set(policy, "allow")
    deny = _id_set(policy, "deny")
    copyleft = _id_set(policy, "copyleft")
    overlap = sorted((allow & deny) | (allow & copyleft) | (deny & copyleft))
    if overlap:
        raise PolicyError(f"license id(s) listed in more than one policy list: {', '.join(overlap)}")
    return allow, deny, copyleft


def _license_rank(license_id: str, allow: frozenset[str], copyleft: frozenset[str]) -> int:
    # Anything not explicitly allowed or copyleft is denied (fail-closed).
    if license_id in allow:
        return _RANK[ALLOWED]
    if license_id in copyleft:
        return _RANK[REVIEW]
    return _RANK[DENIED]


def _rank(node: Node, allow: frozenset[str], copyleft: frozenset[str]) -> int:
    # OR picks the best operand, AND needs the worst one.  A WITH exception
    # does not change the license's classification.
    if isinstance(node, LicenseNode):
        return _license_rank(node.license_id, allow, copyleft)
    if isinstance(node, WithNode):
        return _license_rank(node.license.license_id, allow, copyleft)
    ranks = [_rank(operand, allow, copyleft) for operand in node.operands]
    return min(ranks) if isinstance(node, OrNode) else max(ranks)


def _status_for(rank: int) -> str:
    return {value: key for key, value in _RANK.items()}[rank]


def evaluate_expression(expression: object, policy: object) -> str:
    """Return the policy status (:data:`ALLOWED`, :data:`REVIEW`, :data:`DENIED`) of an expression.

    Raises:
        SpdxSyntaxError: When the expression is malformed.
        PolicyError: When the policy is malformed.
    """
    allow, _deny, copyleft = _load_policy(policy)
    return _status_for(_rank(parse_expression(expression), allow, copyleft))


def _component_name(component: Mapping[str, Any], index: int) -> str:
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PolicyError(f"components[{index}].name must be a non-empty string")
    return name.strip()


def evaluate_gate(components: object, policy: object) -> list[ComponentDecision]:
    """Return one decision per component, in inventory order.

    Each component is a mapping with a non-empty string ``name`` and a
    string ``license`` expression.  A component whose expression is
    ``DENIED`` or ``REVIEW`` gets that status and a message naming the
    reason.  The gate passes when every decision is :data:`ALLOWED`.

    Raises:
        PolicyError: When ``components`` is not a list or tuple, a component
            is not a mapping or has a bad name or license, or the policy is malformed.
        SpdxSyntaxError: When a component's license expression is malformed.
    """
    if not isinstance(components, (list, tuple)):
        raise PolicyError(f"components must be a list or tuple, got {type(components).__name__}")
    allow, deny, copyleft = _load_policy(policy)
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise PolicyError(f"components[{index}] must be a mapping")
        name = _component_name(component, index)
        expression = component.get("license")
        if not isinstance(expression, str):
            raise PolicyError(f"components[{index}].license must be a string")
        # Parse errors propagate as SpdxSyntaxError: a malformed expression fails the gate.
        node = parse_expression(expression)
        status = _status_for(_rank(node, allow, copyleft))
        decisions.append(ComponentDecision(name, expression.strip(), status, _message(status, node, deny)))
    return decisions


def _message(status: str, node: Node, deny: frozenset[str]) -> str:
    if status == ALLOWED:
        return "satisfiable with allowed licenses"
    if status == REVIEW:
        return "needs copyleft review"
    denied = sorted(_license_ids(node) & deny)
    if denied:
        return f"denied license(s): {', '.join(denied)}"
    return "no allowed license satisfies the expression"


def _license_ids(node: Node) -> set[str]:
    if isinstance(node, LicenseNode):
        return {node.license_id}
    if isinstance(node, WithNode):
        return {node.license.license_id}
    ids: set[str] = set()
    for operand in node.operands:
        ids |= _license_ids(operand)
    return ids
