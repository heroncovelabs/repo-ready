"""Evaluate SPDX license expressions and gate dependency licenses by policy.

Pure standard library.

Expressions are parsed by a recursive-descent parser with this grammar
(``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id | "(" expression ")"

Keywords ``AND``, ``OR`` and ``WITH`` are case-sensitive, as in the SPDX
specification.  Any malformed text raises :class:`SpdxSyntaxError`; unknown
tokens are never guessed at (fail-closed).

:func:`evaluate_component` and :func:`evaluate_inventory` apply an
allowlist, denylist and copyleft-review policy to parsed expressions.  An
expression is evaluated against a license-id set: a license id is treated
as *allowed* when it is in the allowlist, *denied* when in the denylist and
*copyleft* when in the copyleft set.  ``OR`` is satisfied when any branch is
satisfied; ``AND`` requires all branches.  A ``WITH`` clause is judged by its
base license id only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "SpdxSyntaxError",
    "SpdxExpression",
    "LicenseLeaf",
    "LicenseWith",
    "LicenseAnd",
    "LicenseOr",
    "ComponentDecision",
    "parse_spdx",
    "license_ids",
    "evaluate_component",
    "evaluate_inventory",
]

#: Per-component decisions, in increasing severity order.
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(
    r"\s*(?:(\()|(\))|([A-Za-z0-9.+\-:]+(?:-only|-or-later)?))"
)
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+\-:]*$")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseLeaf:
    """A single license identifier, such as ``MIT`` or ``GPL-2.0-only``."""

    license_id: str


@dataclass(frozen=True)
class LicenseWith:
    """A license with an exception, such as ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: "SpdxExpression"
    exception: str


@dataclass(frozen=True)
class LicenseAnd:
    """Conjunction of two or more operands."""

    operands: tuple["SpdxExpression", ...]


@dataclass(frozen=True)
class LicenseOr:
    """Disjunction of two or more operands."""

    operands: tuple["SpdxExpression", ...]


SpdxExpression = LicenseLeaf | LicenseWith | LicenseAnd | LicenseOr


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``decision`` is :data:`ALLOW`, :data:`REVIEW` or :data:`DENY`.  ``reasons``
    lists the license ids that drove a non-allow decision, in expression order.
    """

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into tokens; any unrecognised character is a syntax error."""
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(f"unexpected character {stripped[pos:pos + 1]!r} at position {pos}")
        tokens.append(match.group(match.lastindex))
        pos = match.end()
    return tokens


class _Parser:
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

    def parse(self) -> SpdxExpression:
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._text!r}")
        return node

    def _or_expr(self) -> SpdxExpression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else LicenseOr(tuple(operands))

    def _and_expr(self) -> SpdxExpression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else LicenseAnd(tuple(operands))

    def _with_expr(self) -> SpdxExpression:
        node = self._primary()
        if self._peek() == "WITH":
            self._next()
            exception = self._next()
            if exception in ("(", ")") or exception in _OPERATORS:
                raise SpdxSyntaxError(f"expected exception id after WITH in {self._text!r}")
            if not _ID_RE.match(exception):
                raise SpdxSyntaxError(f"invalid exception id {exception!r}")
            return LicenseWith(node, exception)
        return node

    def _primary(self) -> SpdxExpression:
        token = self._next()
        if token == "(":
            node = self._or_expr()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._next()
            return node
        if token == ")":
            raise SpdxSyntaxError(f"unexpected ')' in {self._text!r}")
        if token in _OPERATORS:
            raise SpdxSyntaxError(f"operator {token!r} is missing its left operand in {self._text!r}")
        if not _ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r}")
        return LicenseLeaf(token)


def parse_spdx(text: object) -> SpdxExpression:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: When ``text`` is not a string, is empty or blank, or
            is malformed (unbalanced parentheses, dangling or unknown
            operators, a missing ``WITH`` exception, or stray characters).
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text.strip())
    return _Parser(tokens, text.strip()).parse()


def license_ids(node: SpdxExpression) -> tuple[str, ...]:
    """Return the base license ids of ``node`` in expression order, without duplicates."""
    found: list[str] = []

    def walk(current: SpdxExpression) -> None:
        if isinstance(current, LicenseLeaf):
            if current.license_id not in found:
                found.append(current.license_id)
        elif isinstance(current, LicenseWith):
            walk(current.license)
        else:
            for operand in current.operands:
                walk(operand)

    walk(node)
    return tuple(found)


def _policy_sets(
    allowlist: Iterable[str], denylist: Iterable[str], copyleft: Iterable[str]
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Validate and freeze the three policy id collections."""
    result = []
    for name, values in (("allowlist", allowlist), ("denylist", denylist), ("copyleft", copyleft)):
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise TypeError(f"{name} must be an iterable of license ids, not {type(values).__name__}")
        ids = set()
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise SpdxSyntaxError(f"{name} entries must be non-empty strings, got {value!r}")
            ids.add(value.strip())
        result.append(frozenset(ids))
    return result[0], result[1], result[2]


def _leaf_decision(
    license_id: str, allowed: frozenset[str], denied: frozenset[str], copyleft: frozenset[str]
) -> str:
    # Deny wins over allow when a license id appears in both lists.
    if license_id in denied:
        return DENY
    if license_id in copyleft:
        return REVIEW
    if license_id in allowed:
        return ALLOW
    # Unlisted licenses are not guessed at: they need a human review.
    return REVIEW


def _node_decision(
    node: SpdxExpression, allowed: frozenset[str], denied: frozenset[str], copyleft: frozenset[str]
) -> str:
    """Severity of ``node``: OR takes the mildest branch, AND the most severe."""
    if isinstance(node, LicenseLeaf):
        return _leaf_decision(node.license_id, allowed, denied, copyleft)
    if isinstance(node, LicenseWith):
        # The exception is not judged; only the base license is.
        return _node_decision(node.license, allowed, denied, copyleft)
    levels = [_node_decision(operand, allowed, denied, copyleft) for operand in node.operands]
    if isinstance(node, LicenseOr):
        return min(levels, key=DECISIONS.index)
    return max(levels, key=DECISIONS.index)


def evaluate_component(
    name: str,
    expression: str,
    allowlist: Iterable[str],
    denylist: Iterable[str],
    copyleft: Iterable[str],
) -> ComponentDecision:
    """Apply the license policy to one component's SPDX ``expression``.

    Returns :data:`ALLOW` when the expression is satisfied by allowed licenses,
    :data:`REVIEW` when the best option needs human review (copyleft or
    unlisted licenses), and :data:`DENY` when every option is denied.
    ``reasons`` lists the non-allowed license ids in expression order.

    Raises:
        SpdxSyntaxError: When ``expression`` is malformed or a policy entry is blank.
        TypeError: When a policy collection is not an iterable of ids.
        ValueError: When ``name`` is not a non-empty string.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    allowed, denied, copy = _policy_sets(allowlist, denylist, copyleft)
    node = parse_spdx(expression)
    decision = _node_decision(node, allowed, denied, copy)
    reasons = tuple(
        lid for lid in license_ids(node) if _leaf_decision(lid, allowed, denied, copy) != ALLOW
    )
    return ComponentDecision(name.strip(), expression.strip(), decision, reasons)


def evaluate_inventory(
    components: object,
    allowlist: Iterable[str],
    denylist: Iterable[str],
    copyleft: Iterable[str],
) -> list[ComponentDecision]:
    """Evaluate every component mapping (with ``name`` and ``expression``) in order.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a policy
            collection is not iterable.
        ValueError: When a component is not a mapping or lacks a valid name.
        SpdxSyntaxError: When a component's expression is malformed.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    # Freeze the policy once: a one-shot iterable must not be consumed per component.
    allowed, denied, copy = _policy_sets(allowlist, denylist, copyleft)
    results: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise ValueError(f"components[{index}] must be a mapping")
        name = component.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        results.append(
            evaluate_component(name, component.get("expression"), allowed, denied, copy)
        )
    return results
