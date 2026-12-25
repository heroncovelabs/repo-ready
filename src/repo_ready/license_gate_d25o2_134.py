"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX license expression such as
  ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a tree.
  Operators are case-sensitive ``AND``, ``OR`` and ``WITH`` (SPDX spelling);
  ``AND`` binds tighter than ``OR`` and ``WITH`` binds to a single license
  identifier.  Malformed input and unknown operators raise
  :class:`SpdxSyntaxError` (fail-closed).
- :func:`evaluate_gate` takes a component inventory (a list of mappings with a
  non-empty string ``name`` and a non-empty string ``license``) and a policy
  mapping with the optional keys ``allow`` (license ids that are permitted),
  ``deny`` (license ids that are forbidden) and ``copyleft_review`` (license
  ids that need human review).  Each component gets one
  :class:`ComponentDecision` whose ``status`` is one of :data:`STATUSES`.

Decision rules for an expression are evaluated with the usual SPDX semantics
of an "or later choice": ``A OR B`` is satisfied when any branch is
satisfied, ``A AND B`` needs both.  A license id is ``allowed`` when it is in
``allow``, ``denied`` when it is in ``deny``; any other id is ``unlisted``.
Copyleft-review ids are reported with status ``review`` when the expression
cannot be cleared otherwise.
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
    "ComponentDecision",
    "SpdxSyntaxError",
    "evaluate_expression",
    "evaluate_gate",
    "parse_expression",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"
UNLISTED = "unlisted"
STATUSES: tuple[str, ...] = (ALLOWED, DENIED, REVIEW, UNLISTED)

_OPERATORS = ("AND", "OR", "WITH")
# An SPDX license id: letters, digits, dot, dash, plus; or LicenseRef-/DocumentRef- forms.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+:]*$")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[^\s()]+)")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally qualified by ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class Compound:
    """A binary ``AND`` or ``OR`` node."""

    operator: str
    left: "Node"
    right: "Node"


Node = Union[License, Compound]


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component."""

    name: str
    license: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character at position {position}")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser.

    Grammar (AND binds tighter than OR)::

        expr     := and_expr ( "OR" and_expr )*
        and_expr := primary ( "AND" primary )*
        primary  := "(" expr ")" | simple ( "WITH" exception )?
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._expr()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r}")
        return node

    def _expr(self) -> Node:
        node = self._and()
        while self._peek() == "OR":
            self._advance()
            node = Compound("OR", node, self._and())
        return node

    def _and(self) -> Node:
        node = self._primary()
        while self._peek() == "AND":
            self._advance()
            node = Compound("AND", node, self._primary())
        return node

    def _primary(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expr()
            if self._peek() != ")":
                raise SpdxSyntaxError("missing closing parenthesis")
            self._advance()
            return node
        if token in (")",) + _OPERATORS:
            raise SpdxSyntaxError(f"unexpected token {token!r}")
        if not _ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license identifier {token!r}")
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in ("(", ")") or exception in _OPERATORS or not _ID_RE.match(exception):
                raise SpdxSyntaxError(f"invalid exception identifier {exception!r}")
            return License(token, exception)
        return License(token)


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into a tree of :class:`License` and :class:`Compound`.

    Raises:
        SpdxSyntaxError: For non-string or blank input, unbalanced parentheses,
            dangling or unknown operators, or invalid identifiers.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(_tokenize(text)).parse()


def _leaves(node: Node) -> list[License]:
    if isinstance(node, License):
        return [node]
    return _leaves(node.left) + _leaves(node.right)


def _is_satisfied(node: Node, allow: frozenset[str], deny: frozenset[str]) -> bool:
    if isinstance(node, License):
        return node.license_id in allow and node.license_id not in deny
    left = _is_satisfied(node.left, allow, deny)
    right = _is_satisfied(node.right, allow, deny)
    return (left and right) if node.operator == "AND" else (left or right)


def evaluate_expression(text: str, policy: Mapping[str, Any]) -> str:
    """Return ``ALLOWED``, ``DENIED``, ``REVIEW`` or ``UNLISTED`` for an expression.

    The expression is ``DENIED`` when no choice is allowed and some leaf is
    denied; ``ALLOWED`` when a choice made only of allowed ids exists;
    otherwise ``REVIEW`` when a copyleft-review id is involved, else ``UNLISTED``.
    """
    node = parse_expression(text)
    policy = _check_policy(policy)
    allow, deny, review = policy["allow"], policy["deny"], policy["copyleft_review"]
    if _is_satisfied(node, allow, deny):
        return ALLOWED
    leaves = _leaves(node)
    if any(leaf.license_id in review for leaf in leaves):
        return REVIEW
    if any(leaf.license_id in deny for leaf in leaves):
        return DENIED
    return UNLISTED


def _check_policy(policy: object) -> dict[str, frozenset[str]]:
    if not isinstance(policy, Mapping):
        raise SpdxSyntaxError(f"policy must be a mapping, got {type(policy).__name__}")
    result: dict[str, frozenset[str]] = {}
    for key in ("allow", "deny", "copyleft_review"):
        value = policy.get(key, ())
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, set, frozenset)):
            raise SpdxSyntaxError(f"policy {key!r} must be a list of license ids")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise SpdxSyntaxError(f"policy {key!r} must contain only non-empty strings")
        result[key] = frozenset(item.strip() for item in value)
    return result


def _component_fields(component: object, index: int) -> tuple[str, str]:
    field = f"components[{index}]"
    if not isinstance(component, Mapping):
        raise SpdxSyntaxError(f"{field} must be a mapping")
    name = component.get("name")
    license_expr = component.get("license")
    if not isinstance(name, str) or not name.strip():
        raise SpdxSyntaxError(f"{field}.name must be a non-empty string")
    if not isinstance(license_expr, str) or not license_expr.strip():
        raise SpdxSyntaxError(f"{field}.license must be a non-empty string")
    return name.strip(), license_expr.strip()


def evaluate_gate(components: object, policy: Mapping[str, Any]) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    ``components`` is a list or tuple of mappings with a non-empty ``name`` and a
    non-empty SPDX ``license`` expression.  ``policy`` takes the optional lists
    ``allow``, ``deny`` and ``copyleft_review``.

    Raises:
        SpdxSyntaxError: When ``components`` is not a list or tuple, a component
            is malformed, a license expression is malformed or the policy is invalid.
    """
    if not isinstance(components, (list, tuple)):
        raise SpdxSyntaxError(f"components must be a list or tuple, got {type(components).__name__}")
    checked = _check_policy(policy)
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name, license_expr = _component_fields(component, index)
        status = evaluate_expression(license_expr, checked)
        decisions.append(ComponentDecision(name, license_expr, status, _reason(status, license_expr)))
    return decisions


def _reason(status: str, license_expr: str) -> str:
    messages = {
        ALLOWED: f"license {license_expr!r} satisfies the allowlist",
        DENIED: f"license {license_expr!r} is on the denylist",
        REVIEW: f"license {license_expr!r} needs copyleft review",
        UNLISTED: f"license {license_expr!r} is not on the allowlist",
    }
    return messages[status]
