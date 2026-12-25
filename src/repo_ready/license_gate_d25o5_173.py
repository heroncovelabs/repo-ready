"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression such
as ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into an
immutable tree using a recursive-descent parser.  Operator precedence follows
SPDX: ``WITH`` binds tightest (it attaches to a single license id), then
``AND``, then ``OR``.  Malformed input and unknown operators raise
:class:`SpdxSyntaxError`; the parser never guesses.

:func:`evaluate_component` and :func:`evaluate_inventory` apply a
:class:`LicensePolicy` to component records.  Each component is a mapping with a
non-empty string ``name`` and a non-empty string ``license`` expression.  A
component is ``allowed`` only when its expression can be satisfied using
allowed licenses, ``denied`` when it contains a denied license it cannot avoid,
and ``review`` when it uses copyleft licenses that need human review, or when
the expression cannot be decided.  Fail-closed: anything unknown is not allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOWED",
    "DENIED",
    "REVIEW",
    "SpdxSyntaxError",
    "LicenseNode",
    "LicenseId",
    "Compound",
    "LicensePolicy",
    "ComponentDecision",
    "parse_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*(?::[A-Za-z0-9.\-+]+)?$")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad policy input."""


@dataclass(frozen=True)
class LicenseId:
    """A single license identifier, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class Compound:
    """An ``AND`` or ``OR`` node over two or more operands."""

    operator: str
    operands: tuple["LicenseNode", ...]


LicenseNode = LicenseId | Compound


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    return tokens


def _is_operator_token(token: str) -> bool:
    return token in _OPERATORS


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr -> with_expr -> atom."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression in {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> LicenseNode:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._or_expr()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r} in {self._text!r}")
        return node

    def _or_expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Compound("OR", tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else Compound("AND", tuple(operands))

    def _with_expr(self) -> LicenseNode:
        node = self._atom()
        if self._peek() == "WITH":
            if not isinstance(node, LicenseId) or node.exception is not None:
                raise SpdxSyntaxError(f"WITH must follow a single license id in {self._text!r}")
            self._advance()
            exception = self._advance()
            if exception == "(" or _is_operator_token(exception) or exception == ")":
                raise SpdxSyntaxError(f"expected exception id after WITH in {self._text!r}")
            node = LicenseId(node.identifier, exception)
        return node

    def _atom(self) -> LicenseNode:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing closing parenthesis in {self._text!r}")
            self._advance()
            return node
        if token == ")" or _is_operator_token(token):
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._text!r}")
        if not _ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r} in {self._text!r}")
        return LicenseId(token)


def parse_expression(text: object) -> LicenseNode:
    """Parse an SPDX license expression into a :class:`LicenseId`/:class:`Compound` tree.

    Raises:
        SpdxSyntaxError: For non-string or blank input, unbalanced parentheses,
            dangling or unknown operators, or malformed identifiers.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("empty license expression")
    return _Parser(text).parse()


def _normalise_ids(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of license ids, not {type(values).__name__}")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not _ID_RE.match(value.strip()):
            raise SpdxSyntaxError(f"{name} contains an invalid license id: {value!r}")
        result.add(value.strip())
    return frozenset(result)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review set of SPDX license ids.

    Decision order for one license id (fail-closed):
    denylist -> DENIED; copyleft review -> REVIEW; allowlist -> ALLOWED;
    anything else is unknown and goes to REVIEW.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise_ids(self.allowed, "allowed"))
        object.__setattr__(self, "denied", _normalise_ids(self.denied, "denied"))
        object.__setattr__(self, "copyleft_review", _normalise_ids(self.copyleft_review, "copyleft_review"))
        overlap = sorted((self.allowed & self.denied) | (self.allowed & self.copyleft_review))
        if overlap:
            raise SpdxSyntaxError(f"license ids listed as both allowed and denied/review: {overlap}")

    def classify(self, identifier: str) -> str:
        if identifier in self.denied:
            return DENIED
        if identifier in self.copyleft_review:
            return REVIEW
        if identifier in self.allowed:
            return ALLOWED
        return REVIEW


def _evaluate_node(node: LicenseNode, policy: LicensePolicy) -> str:
    if isinstance(node, LicenseId):
        # A WITH exception does not change the decision of the base license.
        return policy.classify(node.identifier)
    outcomes = [_evaluate_node(operand, policy) for operand in node.operands]
    if node.operator == "AND":
        # Every operand must be usable: any denial wins, then any review.
        if DENIED in outcomes:
            return DENIED
        if REVIEW in outcomes:
            return REVIEW
        return ALLOWED
    # OR: the consumer may pick any operand, so the best outcome wins.
    if ALLOWED in outcomes:
        return ALLOWED
    if REVIEW in outcomes:
        return REVIEW
    return DENIED


@dataclass(frozen=True)
class ComponentDecision:
    """Gate decision for one component: ``decision`` is ALLOWED, DENIED or REVIEW."""

    name: str
    license: str
    decision: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "license": self.license, "decision": self.decision}


def evaluate_component(component: object, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one ``{"name": str, "license": str}`` component against ``policy``.

    Raises:
        TypeError: When ``component`` is not a mapping or ``policy`` is not a LicensePolicy.
        SpdxSyntaxError: When the name is blank or the license expression is malformed.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if not isinstance(component, Mapping):
        raise TypeError(f"component must be a mapping, got {type(component).__name__}")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SpdxSyntaxError("component name must be a non-empty string")
    expression = component.get("license")
    node = parse_expression(expression)
    return ComponentDecision(name.strip(), expression.strip(), _evaluate_node(node, policy))


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Evaluate every component in order; an empty inventory yields an empty list.

    Raises:
        TypeError: When ``components`` is not a list or tuple.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    return [evaluate_component(component, policy) for component in components]


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """Return True only when every decision is ALLOWED (an empty inventory passes)."""
    return all(decision.decision == ALLOWED for decision in decisions)
