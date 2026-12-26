"""SPDX license expression evaluator and repository dependency license policy gate.

Pure standard library.

:func:`parseSpdxExpression` turns an SPDX license expression into a tree of
:class:`LicenseRef`, :class:`WithException`, :class:`AndExpr` and
:class:`OrExpr` nodes using a recursive-descent parser.  Operator precedence is
``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``; parentheses
override precedence.  Operators are case-sensitive (``AND``, ``OR``, ``WITH``),
as the SPDX specification requires.  Any malformed expression, unknown operator
or unbalanced parenthesis raises :class:`SpdxSyntaxError` (fail-closed).

:func:`evaluatePolicy` checks a component inventory against an allowlist, a
denylist and a copyleft-review list.  Each component receives a
:class:`ComponentDecision` with ``status`` set to one of :data:`STATUSES`.
Given a list of components (each a mapping with a non-empty string ``name``
and a string ``license`` expression), the decision is:

- ``"malformed"`` when the license expression cannot be parsed;
- ``"denied"`` when the expression cannot be satisfied without using a denied
  license (an ``AND`` needs every operand allowed, an ``OR`` needs one allowed);
- ``"review"`` when the expression is allowed but needs copyleft review;
- ``"allowed"`` otherwise.

Licenses are matched case-sensitively against the policy lists, after the
optional ``WITH`` exception is dropped for allowlist/denylist matching.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOWED",
    "DENIED",
    "MALFORMED",
    "REVIEW",
    "STATUSES",
    "AndExpr",
    "ComponentDecision",
    "LicenseRef",
    "OrExpr",
    "Policy",
    "SpdxSyntaxError",
    "WithException",
    "evaluateComponents",
    "evaluateLicense",
    "parseSpdxExpression",
]

ALLOWED = "allowed"
REVIEW = "review"
DENIED = "denied"
MALFORMED = "malformed"
STATUSES: tuple[str, ...] = (ALLOWED, REVIEW, DENIED, MALFORMED)


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier such as ``MIT`` or ``LicenseRef-Custom``."""

    identifier: str


@dataclass(frozen=True)
class WithException:
    """A license qualified by an exception, as in ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: LicenseRef
    exception: str


@dataclass(frozen=True)
class AndExpr:
    """Conjunction of two or more operands."""

    operands: tuple["Node", ...]


@dataclass(frozen=True)
class OrExpr:
    """Disjunction of two or more operands."""

    operands: tuple["Node", ...]


Node = Union[LicenseRef, WithException, AndExpr, OrExpr]

_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+\-]+(?::[A-Za-z0-9.+\-/]+)?)")
_LICENSE_ID_RE = re.compile(r"^[A-Za-z0-9.+\-]+$")
_EXCEPTION_ID_RE = re.compile(r"^[A-Za-z0-9.+\-]+$")
_OPERATORS = ("AND", "OR", "WITH")
_RESERVED = {"AND", "OR", "WITH"}


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        if stripped[position].isspace():
            position += 1
            continue
        match = _TOKEN_RE.match(stripped, position)
        if match is None or match.end() == position:
            raise SpdxSyntaxError(f"unexpected character {stripped[position]!r} at offset {position}")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr ('OR' and_expr)*, and -> with ('AND' with)*."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Node:
        node = self._or_expr()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r}")
        return node

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._advance()
            token = self._advance()
            if token in _RESERVED or token in ("(", ")") or not _EXCEPTION_ID_RE.match(token):
                raise SpdxSyntaxError(f"invalid license exception {token!r}")
            if not isinstance(node, LicenseRef):
                raise SpdxSyntaxError("WITH may only qualify a single license identifier")
            return WithException(node, token)
        return node

    def _primary(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._advance() != ")":
                raise SpdxSyntaxError("expected ')' to close '('")
            return node
        if token in _RESERVED:
            raise SpdxSyntaxError(f"operator {token!r} used where a license is expected")
        if token == ")":
            raise SpdxSyntaxError("unexpected ')'")
        if not _LICENSE_ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license identifier {token!r}")
        return LicenseRef(token)


def parseSpdxExpression(text: object) -> Node:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: For empty, malformed or unbalanced expressions and for
            unknown operators (any word other than AND, OR or WITH in operator
            position).
        TypeError: When ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression is empty")
    tokens = _tokenize(text)
    # Unknown operators such as "XOR" or "and" are rejected by the parser,
    # because a bare word in operator position is never a valid continuation.
    return _Parser(tokens).parse()


@dataclass(frozen=True)
class Policy:
    """Allowlist, denylist and copyleft-review license identifiers.

    A license is ``denied`` when it is in ``denylist``, or when it is missing
    from a non-empty ``allowlist`` (fail-closed).  A license in ``review`` gets
    ``review`` instead of ``allowed``, even when it is not in the allowlist.
    Matching is case-sensitive.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "review"):
            object.__setattr__(self, name, _normalise_ids(getattr(self, name), name))


def _normalise_ids(value: object, name: str) -> frozenset[str]:
    if isinstance(value, str) or not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"{name} must be a list, tuple, set or frozenset of strings")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} entries must be strings, got {type(item).__name__}")
        if not item.strip():
            raise ValueError(f"{name} entries must be non-blank")
        result.add(item.strip())
    return frozenset(result)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component.  ``status`` is one of :data:`STATUSES`."""

    name: str
    license: str
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _leaf_status(identifier: str, policy: Policy) -> str:
    if identifier in policy.denylist:
        return DENIED
    # A review-listed license is an explicit policy entry that needs human
    # review; it is not rejected for being absent from the allowlist.
    if identifier in policy.review:
        return REVIEW
    if policy.allowlist and identifier not in policy.allowlist:
        return DENIED
    return ALLOWED


def evaluateLicense(node: Node, policy: Policy) -> str:
    """Return the status of a parsed expression under ``policy``.

    AND needs every operand to pass (any denied operand denies it; otherwise a
    review operand makes it review).  OR needs one operand to pass (allowed beats
    review beats denied).  WITH is judged by its license; the exception is not
    checked against the policy lists.
    """
    if isinstance(node, LicenseRef):
        return _leaf_status(node.identifier, policy)
    if isinstance(node, WithException):
        return _leaf_status(node.license.identifier, policy)
    statuses = [evaluateLicense(operand, policy) for operand in node.operands]
    if isinstance(node, AndExpr):
        if DENIED in statuses:
            return DENIED
        return REVIEW if REVIEW in statuses else ALLOWED
    if isinstance(node, OrExpr):
        if ALLOWED in statuses:
            return ALLOWED
        return REVIEW if REVIEW in statuses else DENIED
    raise TypeError(f"unknown expression node {type(node).__name__}")


def evaluateComponents(components: object, policy: Policy) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` expression.  Components that are not mappings, lack a valid name
    or license, or carry an unparseable expression get status ``malformed``.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy`` is
            not a :class:`Policy`.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, Policy):
        raise TypeError(f"policy must be a Policy, got {type(policy).__name__}")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(ComponentDecision(f"components[{index}]", "", MALFORMED, "component must be a mapping"))
            continue
        name = component.get("name")
        expression = component.get("license")
        label = name.strip() if isinstance(name, str) else f"components[{index}]"
        if not isinstance(name, str) or not name.strip():
            decisions.append(ComponentDecision(label, "", MALFORMED, "name must be a non-empty string"))
            continue
        if not isinstance(expression, str):
            decisions.append(ComponentDecision(label, "", MALFORMED, "license must be a string"))
            continue
        try:
            node = parseSpdxExpression(expression)
        except SpdxSyntaxError as error:
            decisions.append(ComponentDecision(label, expression, MALFORMED, str(error)))
            continue
        status = evaluateLicense(node, policy)
        decisions.append(ComponentDecision(label, expression, status, f"license {expression!r} is {status}"))
    return decisions
