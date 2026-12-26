"""Evaluate SPDX license expressions and gate a dependency inventory on licenses.

Pure standard library.  Two layers:

- :func:`parse_expression` turns an SPDX expression such as
  ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into an AST
  using a recursive-descent parser.  Precedence, lowest first: ``OR``, ``AND``,
  ``WITH`` (binds to a single license id).  Operators are case-sensitive
  keywords, as SPDX requires.  Any malformed input raises
  :class:`SpdxSyntaxError`; unknown operators are rejected the same way
  (fail-closed), because an unrecognised token is never silently treated as a
  license id.
- :func:`evaluate_gate` checks each component's declared license expression
  against an allowlist, a denylist and a copyleft-review list, producing one
  :class:`ComponentDecision` per component in input order.

Policy semantics for a component's expression:

- denylist: an expression is *denied* when it cannot be satisfied without a
  denied license.  For ``A AND B`` any denied operand denies it; for ``A OR B``
  both operands must be denied.  ``WITH`` denies when its license id is denied.
- allowlist: an expression is *allowed* when it can be satisfied using only
  allowed licenses (``OR`` needs one allowed operand, ``AND`` needs all).  An
  empty allowlist means "no allowlist is enforced".
- copyleft review: a component whose expression mentions any copyleft-review
  license needs human review, unless its decision is already ``deny``.

Decisions are ``allow``, ``review`` or ``deny``; ``deny`` wins over ``review``,
which wins over ``allow``.  A component is ``deny`` when the denylist rejects
it or the allowlist cannot be satisfied.  Malformed component records raise
:class:`PolicyError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "OrNode",
    "PolicyError",
    "SpdxSyntaxError",
    "evaluate_gate",
    "evaluate_expression",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_ID_RE = re.compile(r"^[A-Za-z0-9.\-+]+(?::[A-Za-z0-9.\-+]+)?$")
_KEYWORDS = {"AND", "OR", "WITH"}


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


class PolicyError(ValueError):
    """Raised for malformed policy input or component records."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    """Conjunction of two or more operands."""

    operands: tuple["ExpressionNode", ...]


@dataclass(frozen=True)
class OrNode:
    """Disjunction of two or more operands."""

    operands: tuple["ExpressionNode", ...]


ExpressionNode = Union[LicenseNode, AndNode, OrNode]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char.isspace():
            index += 1
        elif char in "()":
            tokens.append(char)
            index += 1
        else:
            start = index
            while index < length and not text[index].isspace() and text[index] not in "()":
                index += 1
            tokens.append(text[start:index])
    return tokens


class _Parser:
    """Recursive-descent parser over the token list.

    Grammar::

        expr     := and_expr ("OR" and_expr)*
        and_expr := with_expr ("AND" with_expr)*
        with_expr := atom ("WITH" id)?
        atom     := "(" expr ")" | id
    """

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> SpdxSyntaxError:
        return SpdxSyntaxError(f"{message} in expression {self._text!r}")

    def parse(self) -> ExpressionNode:
        node = self._expr()
        if self._peek() is not None:
            raise self._fail(f"unexpected token {self._peek()!r}")
        return node

    def _expr(self) -> ExpressionNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> ExpressionNode:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _with_expr(self) -> ExpressionNode:
        atom = self._atom()
        if self._peek() == "WITH":
            self._advance()
            exception = self._identifier("exception id")
            if not isinstance(atom, LicenseNode) or atom.exception is not None:
                raise self._fail("WITH must follow a single license id")
            return LicenseNode(atom.license_id, exception)
        return atom

    def _atom(self) -> ExpressionNode:
        token = self._peek()
        if token is None:
            raise self._fail("expected a license id or '(' but reached end of expression")
        if token == "(":
            self._advance()
            if self._peek() in (None, ")"):
                raise self._fail("empty parentheses")
            node = self._expr()
            if self._peek() != ")":
                raise self._fail("missing ')'")
            self._advance()
            return node
        if token in _KEYWORDS:
            raise self._fail(f"unexpected operator {token!r}")
        if token == ")":
            raise self._fail("unexpected ')'")
        return LicenseNode(self._identifier("license id"))

    def _identifier(self, what: str) -> str:
        token = self._peek()
        if token is None or token in ("(", ")") or token in _KEYWORDS:
            raise self._fail(f"expected {what}")
        self._advance()
        if not _ID_RE.match(token):
            raise self._fail(f"invalid {what} {token!r}")
        return token


def parse_expression(text: str) -> ExpressionNode:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: For empty, malformed or unknown-operator input.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression is empty")
    return _Parser(tokens, text).parse()


def _denied(node: ExpressionNode, denied: frozenset[str]) -> bool:
    """True when ``node`` cannot be satisfied without using a denied license.

    ``AND`` needs every operand, so one denied operand is enough to deny it.
    ``OR`` needs one operand, so all operands must be denied.
    """
    if isinstance(node, LicenseNode):
        return node.license_id in denied
    if isinstance(node, AndNode):
        return any(_denied(child, denied) for child in node.operands)
    return all(_denied(child, denied) for child in node.operands)


def _allowed(node: ExpressionNode, allowed: frozenset[str]) -> bool:
    """True when ``node`` can be satisfied using only allowed licenses."""
    if isinstance(node, LicenseNode):
        return node.license_id in allowed
    if isinstance(node, AndNode):
        return all(_allowed(child, allowed) for child in node.operands)
    return any(_allowed(child, allowed) for child in node.operands)


def _license_ids(node: ExpressionNode) -> set[str]:
    if isinstance(node, LicenseNode):
        return {node.license_id}
    ids: set[str] = set()
    for child in node.operands:
        ids |= _license_ids(child)
    return ids


def _policy_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise PolicyError(f"{name} must be a collection of license ids")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise PolicyError(f"{name} entries must be non-empty strings, got {value!r}")
        result.add(value.strip())
    return frozenset(result)


@dataclass(frozen=True)
class ComponentDecision:
    """Gate outcome for one component.

    ``decision`` is :data:`ALLOW`, :data:`REVIEW` or :data:`DENY`; ``reasons``
    lists every rule that contributed, in a fixed order.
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


def evaluate_expression(
    expression: str,
    allow: Iterable[str] = (),
    deny: Iterable[str] = (),
    copyleft: Iterable[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for one SPDX expression under the policy.

    An empty ``allow`` means no allowlist is enforced.

    Raises:
        SpdxSyntaxError: When the expression is malformed.
        PolicyError: When a policy collection holds blank or non-string values.
    """
    node = parse_expression(expression)
    allowed = _policy_set(allow, "allow")
    denied = _policy_set(deny, "deny")
    review_ids = _policy_set(copyleft, "copyleft")

    reasons: list[str] = []
    decision = ALLOW
    if denied and _denied(node, denied):
        reasons.append("denylisted")
        decision = DENY
    if allowed and not _allowed(node, allowed):
        reasons.append("not allowlisted")
        decision = DENY
    if decision != DENY and review_ids & _license_ids(node):
        reasons.append("copyleft review required")
        decision = REVIEW
    return decision, tuple(reasons)


def evaluate_gate(
    components: Iterable[Mapping[str, Any]],
    allow: Iterable[str] = (),
    deny: Iterable[str] = (),
    copyleft: Iterable[str] = (),
) -> list[ComponentDecision]:
    """Evaluate each component record and return decisions in input order.

    Each component is a mapping with a non-empty string ``name`` and a
    non-empty string ``license`` holding an SPDX expression.

    Raises:
        PolicyError: For a malformed component record or policy collection.
        SpdxSyntaxError: For a component whose expression is malformed
            (fail-closed; the gate never guesses a license).
    """
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise PolicyError("components must be an iterable of mappings")
    # Materialise the policy collections once so one-shot iterables (generators)
    # are not exhausted by the first component.
    allow = tuple(allow)
    deny = tuple(deny)
    copyleft = tuple(copyleft)
    results: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise PolicyError(f"components[{index}] must be a mapping")
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            raise PolicyError(f"components[{index}].name must be a non-empty string")
        if not isinstance(expression, str) or not expression.strip():
            raise PolicyError(f"components[{index}].license must be a non-empty string")
        decision, reasons = evaluate_expression(expression, allow, deny, copyleft)
        results.append(
            ComponentDecision(name.strip(), expression.strip(), decision, reasons)
        )
    return results
