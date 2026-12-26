"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parseExpression` turns an SPDX expression such
as ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a tree
using a recursive-descent parser.  Operator precedence is ``WITH`` binds to a
single license id, ``AND`` binds tighter than ``OR``, and parentheses group.
Operators are case-sensitive as in SPDX; anything malformed raises
:class:`SpdxSyntaxError`.

:func:`evaluatePolicy` takes a component inventory (a list of mappings with a
non-empty string ``name`` and a non-empty string ``license``) and a policy
mapping with optional keys:

- ``allow``: license ids that are acceptable.
- ``deny``: license ids that are never acceptable.
- ``copyleft_review``: license ids that need human review.

Each component receives a :class:`ComponentDecision` whose ``status`` is one of
:data:`STATUSES`.  A compound expression is evaluated against the policy: an
``AND`` is allowed only when both sides are allowed; an ``OR`` is allowed when
either side is allowed.  A ``WITH`` term is judged by its license id.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Union

__all__ = [
    "ALLOW",
    "COPYLEFT_REVIEW",
    "DENY",
    "STATUSES",
    "ComponentDecision",
    "LicenseExpression",
    "SpdxSyntaxError",
    "WithExpression",
    "BinaryExpression",
    "evaluatePolicy",
    "parseExpression",
]

ALLOW = "allow"
DENY = "deny"
COPYLEFT_REVIEW = "copyleft_review"
STATUSES: tuple[str, ...] = (ALLOW, DENY, COPYLEFT_REVIEW)


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators and bad policies."""


@dataclass(frozen=True)
class LicenseExpression:
    """A single license id, e.g. ``MIT``."""

    license_id: str


@dataclass(frozen=True)
class WithExpression:
    """A license id qualified by an exception, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license_id: str
    exception_id: str


@dataclass(frozen=True)
class BinaryExpression:
    """An ``AND`` or ``OR`` of two sub-expressions."""

    operator: str
    left: "Node"
    right: "Node"


Node = Union[LicenseExpression, WithExpression, BinaryExpression]

_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+\-]+)")
_ID_RE = re.compile(r"^[A-Za-z0-9.\-]+(\+)?$")
_RESERVED = ("AND", "OR", "WITH")


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character {stripped[position]!r} at offset {position}")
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

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek() == "OR":
            self._take()
            node = BinaryExpression("OR", node, self._and())
        return node

    def _and(self) -> Node:
        node = self._primary()
        while self._peek() == "AND":
            self._take()
            node = BinaryExpression("AND", node, self._primary())
        return node

    def _primary(self) -> Node:
        token = self._take()
        if token == "(":
            node = self._or()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._take()
            return node
        if token in (")", *_RESERVED):
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._text!r}")
        if not _ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r}")
        if self._peek() == "WITH":
            self._take()
            exception = self._take()
            if exception in (")", "(", *_RESERVED) or not _ID_RE.match(exception) or exception.endswith("+"):
                raise SpdxSyntaxError(f"invalid exception id {exception!r} in {self._text!r}")
            return WithExpression(token, exception)
        return LicenseExpression(token)


def parseExpression(text: object) -> Node:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: When ``text`` is not a non-empty string or is malformed.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens, text.strip()).parse()


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``status`` is one of :data:`STATUSES`; ``reason`` names the license id that
    decided it (or explains the outcome).
    """

    name: str
    license: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_policy(policy: object) -> tuple[set[str], set[str], set[str]]:
    if not isinstance(policy, Mapping):
        raise SpdxSyntaxError(f"policy must be a mapping, got {type(policy).__name__}")
    unknown = set(policy) - {"allow", "deny", "copyleft_review"}
    if unknown:
        raise SpdxSyntaxError(f"unknown policy keys: {', '.join(sorted(map(str, unknown)))}")
    sets: list[set[str]] = []
    for key in ("allow", "deny", "copyleft_review"):
        values = policy.get(key, ())
        if not isinstance(values, (list, tuple, set, frozenset)):
            raise SpdxSyntaxError(f"policy {key!r} must be a list of license ids")
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise SpdxSyntaxError(f"policy {key!r} contains an invalid license id {value!r}")
        sets.append({value.strip() for value in values})
    allow, deny, review = sets
    overlap = (allow & deny) | (allow & review) | (deny & review)
    if overlap:
        raise SpdxSyntaxError(f"license ids appear in more than one policy list: {sorted(overlap)}")
    return allow, deny, review


def _judge(node: Node, allow: set[str], deny: set[str], review: set[str]) -> tuple[str, str]:
    """Return ``(status, reason)`` for an expression tree."""
    if isinstance(node, LicenseExpression):
        return _judge_id(node.license_id, allow, deny, review)
    if isinstance(node, WithExpression):
        return _judge_id(node.license_id, allow, deny, review)
    left_status, left_reason = _judge(node.left, allow, deny, review)
    right_status, right_reason = _judge(node.right, allow, deny, review)
    if node.operator == "AND":
        if DENY in (left_status, right_status):
            return DENY, left_reason if left_status == DENY else right_reason
        if COPYLEFT_REVIEW in (left_status, right_status):
            return COPYLEFT_REVIEW, left_reason if left_status == COPYLEFT_REVIEW else right_reason
        return ALLOW, f"{left_reason} AND {right_reason}"
    # OR: the most permissive side wins.
    if ALLOW in (left_status, right_status):
        return ALLOW, left_reason if left_status == ALLOW else right_reason
    if COPYLEFT_REVIEW in (left_status, right_status):
        return COPYLEFT_REVIEW, left_reason if left_status == COPYLEFT_REVIEW else right_reason
    return DENY, f"{left_reason} OR {right_reason}"


def _judge_id(license_id: str, allow: set[str], deny: set[str], review: set[str]) -> tuple[str, str]:
    if license_id in deny:
        return DENY, f"{license_id} is denied"
    if license_id in review:
        return COPYLEFT_REVIEW, f"{license_id} needs copyleft review"
    if license_id in allow:
        return ALLOW, f"{license_id} is allowed"
    return DENY, f"{license_id} is not in the allowlist"


def _validate_component(index: int, component: object) -> tuple[str, str]:
    field = f"components[{index}]"
    if not isinstance(component, Mapping):
        raise SpdxSyntaxError(f"{field} must be a mapping")
    name = component.get("name")
    license_text = component.get("license")
    if not isinstance(name, str) or not name.strip():
        raise SpdxSyntaxError(f"{field}.name must be a non-empty string")
    if not isinstance(license_text, str) or not license_text.strip():
        raise SpdxSyntaxError(f"{field}.license must be a non-empty string")
    return name.strip(), license_text.strip()


def evaluatePolicy(components: object, policy: object) -> list[ComponentDecision]:
    """Decide every component of ``components`` against ``policy``.

    An expression whose outcome is ``deny`` yields ``deny``; otherwise a
    ``copyleft_review`` outcome yields ``copyleft_review``; otherwise ``allow``.
    Decisions keep the input order.

    Raises:
        SpdxSyntaxError: When a component, its license expression or the policy is malformed.
        TypeError: When ``components`` is not a list or tuple.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allow, deny, review = _validate_policy(policy)
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name, license_text = _validate_component(index, component)
        tree = parseExpression(license_text)
        status, reason = _judge(tree, allow, deny, review)
        decisions.append(ComponentDecision(name, license_text, status, reason))
    return decisions


def gateFailures(decisions: list[ComponentDecision]) -> list[ComponentDecision]:
    """Return the decisions that are not ``allow``, keeping their order."""
    return [decision for decision in decisions if decision.status != ALLOW]
