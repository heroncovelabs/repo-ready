"""SPDX license expression evaluator and repository license policy gate.

Pure standard library.

:func:`parseExpression` turns an SPDX license expression such as
``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a tree of
:class:`LicenseRef`, :class:`WithException`, :class:`AndNode` and
:class:`OrNode` nodes using a recursive-descent parser.  Operator precedence
follows SPDX: ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators
are matched case-sensitively, as the SPDX specification requires.  Anything
malformed raises :class:`LicenseExpressionError` (fail-closed).

:func:`evaluatePolicy` takes a component inventory (a list or tuple of
mappings with a non-empty string ``name`` and a non-empty string ``license``
expression) and a :class:`LicensePolicy`.  Each component receives a
:class:`ComponentDecision` with a ``status`` of :data:`ALLOW`, :data:`DENY`
or :data:`REVIEW`:

- ``DENY`` when the expression cannot be satisfied by any allowed choice, or
  when it is forced to use a denied license.
- ``REVIEW`` when the expression is satisfiable only through copyleft
  licenses listed in ``copyleft``, or when it has no allowed alternative but
  needs manual review.
- ``ALLOW`` otherwise.

An ``OR`` choice is satisfiable when at least one branch is satisfiable; an
``AND`` requires every branch.  ``WITH`` exceptions are kept in the license
identifier as ``"<license> WITH <exception>"`` and are compared as a whole.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseRef",
    "OrNode",
    "WithException",
    "evaluateExpression",
    "evaluatePolicy",
    "parseExpression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators and bad policies."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str

    def to_text(self) -> str:
        return self.identifier


@dataclass(frozen=True)
class WithException:
    """``license WITH exception``; ``license`` is a :class:`LicenseRef`."""

    license: LicenseRef
    exception: str

    def to_text(self) -> str:
        return f"{self.license.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndNode:
    """Conjunction: every operand must hold."""

    operands: tuple[Any, ...]

    def to_text(self) -> str:
        return "(" + " AND ".join(operand.to_text() for operand in self.operands) + ")"


@dataclass(frozen=True)
class OrNode:
    """Disjunction: at least one operand must hold."""

    operands: tuple[Any, ...]

    def to_text(self) -> str:
        return "(" + " OR ".join(operand.to_text() for operand in self.operands) + ")"


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------
#
# Grammar (SPDX precedence, lowest first):
#   expr    := and_expr ( "OR" and_expr )*
#   and_expr:= with_expr ( "AND" with_expr )*
#   with_expr := atom ( "WITH" EXCEPTION )?
#   atom    := LICENSE_ID | "(" expr ")"
#
# A ``WITH`` may only follow a license identifier, not a parenthesised group.


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            tokens.append("".join(current))
            current.clear()

    for char in text:
        if char in "()":
            flush()
            tokens.append(char)
        elif char.isspace():
            flush()
        else:
            current.append(char)
    flush()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in expression {self._text!r}")

    def parse(self) -> Any:
        if not self._tokens:
            raise self._fail("empty expression")
        node = self._parse_or()
        if self._peek() is not None:
            token = self._peek()
            if token == ")":
                raise self._fail("unbalanced ')'")
            raise self._fail(f"unexpected token {token!r}")
        return node

    def _parse_or(self) -> Any:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _parse_and(self) -> Any:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _parse_with(self) -> Any:
        node = self._parse_atom()
        if self._peek() == "WITH":
            if not isinstance(node, LicenseRef):
                raise self._fail("WITH must follow a license identifier")
            self._advance()
            exception = self._peek()
            if exception is None or not _is_identifier(exception):
                raise self._fail("WITH must be followed by an exception identifier")
            self._advance()
            node = WithException(node, exception)
        return node

    def _parse_atom(self) -> Any:
        token = self._peek()
        if token is None:
            raise self._fail("unexpected end of expression")
        if token == "(":
            self._advance()
            if self._peek() == ")":
                raise self._fail("empty parentheses")
            node = self._parse_or()
            if self._peek() != ")":
                raise self._fail("missing ')'")
            self._advance()
            return node
        if token == ")":
            raise self._fail("unexpected ')'")
        if token in _OPERATORS:
            raise self._fail(f"operator {token!r} is missing an operand")
        if not _is_identifier(token):
            raise self._fail(f"invalid license identifier {token!r}")
        self._advance()
        return LicenseRef(token)


def _is_identifier(token: str) -> bool:
    """SPDX idstring: letters, digits, ``.``, ``-`` and ``+``; not an operator."""
    if token in _OPERATORS or not token:
        return False
    return all(char.isascii() and (char.isalnum() or char in ".-+:") for char in token)


def parseExpression(text: object) -> Any:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        LicenseExpressionError: For non-string or blank input, unbalanced
            parentheses, empty groups, operators without operands, unknown
            operators, or invalid identifiers.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise LicenseExpressionError("empty expression")
    return _Parser(text).parse()


def evaluateExpression(node: Any, allowed: frozenset[str] | set[str]) -> bool:
    """Return whether ``node`` is satisfied when only ``allowed`` licenses are usable.

    A :class:`LicenseRef` holds when its identifier is allowed; a
    :class:`WithException` holds when its ``"<id> WITH <exception>"`` text is
    allowed.  ``AND`` needs every operand, ``OR`` needs at least one.
    """
    if isinstance(node, LicenseRef):
        return node.identifier in allowed
    if isinstance(node, WithException):
        return node.to_text() in allowed or node.license.identifier in allowed
    if isinstance(node, AndNode):
        return all(evaluateExpression(operand, allowed) for operand in node.operands)
    if isinstance(node, OrNode):
        return any(evaluateExpression(operand, allowed) for operand in node.operands)
    raise LicenseExpressionError(f"unknown expression node {type(node).__name__}")


# ---------------------------------------------------------------------------
# Policy gate
# ---------------------------------------------------------------------------
#
# Each leaf license is rated ALLOW, REVIEW or DENY.  Ratings combine like the
# logic they come from: OR takes the most permissive branch (a choice), AND
# takes the most restrictive one (all obligations apply).  Unknown licenses
# are DENY, so an empty allowlist fails closed.

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


def _validate_names(value: object, name: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (set, frozenset, list, tuple)):
        raise LicenseExpressionError(f"{name} must be a set, frozenset, list or tuple of strings")
    names = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise LicenseExpressionError(f"{name} entries must be non-empty strings, got {item!r}")
        names.add(item.strip())
    return frozenset(names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license identifiers.

    ``denylist`` wins over ``allowlist``; ``copyleft`` licenses need review
    even when they are allowlisted.  A license in none of the lists is denied.
    Entries may be ``"<id>"`` or ``"<id> WITH <exception>"``.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _validate_names(self.allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _validate_names(self.denylist, "denylist"))
        object.__setattr__(self, "copyleft", _validate_names(self.copyleft, "copyleft"))

    def rate(self, leaf: Any) -> str:
        """Rate one leaf (:class:`LicenseRef` or :class:`WithException`)."""
        keys = {leaf.to_text()}
        base = leaf.license.identifier if isinstance(leaf, WithException) else leaf.identifier
        keys.add(base)
        if keys & self.denylist:
            return DENY
        if keys & self.copyleft:
            return REVIEW
        if keys & self.allowlist:
            return ALLOW
        return DENY

    def rate_node(self, node: Any) -> str:
        """Rate a whole expression tree."""
        if isinstance(node, (LicenseRef, WithException)):
            return self.rate(node)
        ratings = [self.rate_node(operand) for operand in node.operands]
        if isinstance(node, OrNode):
            return min(ratings, key=_RANK.__getitem__)
        if isinstance(node, AndNode):
            return max(ratings, key=_RANK.__getitem__)
        raise LicenseExpressionError(f"unknown expression node {type(node).__name__}")


@dataclass(frozen=True)
class ComponentDecision:
    """Gate outcome for one component.

    ``status`` is :data:`ALLOW`, :data:`REVIEW` or :data:`DENY`.  ``message``
    explains the decision; for a malformed expression it carries the parse
    error and the status is :data:`DENY`.
    """

    name: str
    license: str
    status: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "license": self.license, "status": self.status, "message": self.message}


def _component_fields(component: object, index: int) -> tuple[str, str]:
    field_name = f"components[{index}]"
    if not isinstance(component, Mapping):
        raise LicenseExpressionError(f"{field_name} must be a mapping")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise LicenseExpressionError(f"{field_name}.name must be a non-empty string")
    license_text = component.get("license")
    if not isinstance(license_text, str) or not license_text.strip():
        raise LicenseExpressionError(f"{field_name}.license must be a non-empty string")
    return name.strip(), license_text.strip()


def evaluatePolicy(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy``
            is not a :class:`LicensePolicy`.
        LicenseExpressionError: When a component is not a mapping or lacks a
            non-empty ``name`` or ``license``.  A malformed SPDX expression is
            not an error here: that component is denied with the parse message.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError(f"policy must be a LicensePolicy, got {type(policy).__name__}")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        name, license_text = _component_fields(component, index)
        try:
            tree = parseExpression(license_text)
        except LicenseExpressionError as error:
            decisions.append(ComponentDecision(name, license_text, DENY, str(error)))
            continue
        status = policy.rate_node(tree)
        if status == ALLOW:
            message = "all licenses are allowlisted"
        elif status == REVIEW:
            message = "copyleft license requires review"
        else:
            message = "expression cannot be satisfied by allowlisted licenses"
        decisions.append(ComponentDecision(name, license_text, status, message))
    return decisions
