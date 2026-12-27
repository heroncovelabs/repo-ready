"""SPDX license expression evaluator and repository dependency license gate.

Pure standard library.  :func:`parseSpdxExpression` turns an SPDX license
expression into a tree using a recursive-descent parser with the grammar::

    expression := or_expr
    or_expr    := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := atom ( "WITH" exception_id )?
    atom       := license_id | "(" expression ")"

``AND`` binds tighter than ``OR``.  Operators are case-sensitive (SPDX
requires upper case).  Any other token, an unbalanced parenthesis, a missing
operand or an empty expression raises :class:`SpdxSyntaxError`, so malformed
input fails closed.

:func:`evaluateComponents` checks a component inventory against three
policies (allowlist, denylist, copyleft review) and returns one
:class:`ComponentDecision` per component, in input order.  A component
that cannot be evaluated is denied; it is never silently passed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "COPYLEFT_LICENSES",
    "ComponentDecision",
    "SpdxSyntaxError",
    "SpdxNode",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "WithNode",
    "evaluateComponents",
    "evaluateExpression",
    "parseSpdxExpression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

#: License identifiers treated as copyleft when no explicit list is given.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-1.0-only",
        "GPL-1.0-or-later",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EPL-2.0",
    }
)

_ID_PATTERN = re.compile(r"^(?:LicenseRef-[A-Za-z0-9.\-]+|[A-Za-z0-9.\-]+\+?)$")
_TOKEN_PATTERN = re.compile(r"\(|\)|[^\s()]+")
_OPERATORS = frozenset({"AND", "OR", "WITH"})


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license or exception identifier."""

    identifier: str

    def licenses(self) -> frozenset[str]:
        return frozenset({self.identifier})


@dataclass(frozen=True)
class WithNode:
    """A license qualified by an exception: ``license WITH exception``."""

    license: LicenseRef
    exception: str

    def licenses(self) -> frozenset[str]:
        return self.license.licenses()


@dataclass(frozen=True)
class AndNode:
    """Conjunction of two or more operands."""

    operands: tuple["SpdxNode", ...]

    def licenses(self) -> frozenset[str]:
        result: frozenset[str] = frozenset()
        for operand in self.operands:
            result |= operand.licenses()
        return result


@dataclass(frozen=True)
class OrNode:
    """Disjunction of two or more operands."""

    operands: tuple["SpdxNode", ...]

    def licenses(self) -> frozenset[str]:
        result: frozenset[str] = frozenset()
        for operand in self.operands:
            result |= operand.licenses()
        return result


SpdxNode = Union[LicenseRef, WithNode, AndNode, OrNode]


def _tokenize(expression: str) -> list[str]:
    tokens = _TOKEN_PATTERN.findall(expression)
    return tokens


class _Parser:
    """Recursive-descent parser over the token list."""

    def __init__(self, tokens: list[str], source: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source = source

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> SpdxSyntaxError:
        return SpdxSyntaxError(f"{message} in SPDX expression {self._source!r}")

    def parse(self) -> SpdxNode:
        node = self._or_expr()
        if self._peek() is not None:
            token = self._peek()
            if token == ")":
                raise self._fail("unbalanced ')'")
            raise self._fail(f"unexpected token {token!r}")
        return node

    def _or_expr(self) -> SpdxNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> SpdxNode:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _with_expr(self) -> SpdxNode:
        atom = self._atom()
        if self._peek() == "WITH":
            self._advance()
            exception = self._peek()
            if exception is None or exception in _OPERATORS or exception in ("(", ")"):
                raise self._fail("WITH must be followed by an exception identifier")
            self._advance()
            if not isinstance(atom, LicenseRef):
                raise self._fail("WITH may only qualify a single license identifier")
            return WithNode(atom, _checked_id(exception, self._source, "exception"))
        return atom

    def _atom(self) -> SpdxNode:
        token = self._peek()
        if token is None:
            raise self._fail("expression ends where a license was expected")
        if token == "(":
            self._advance()
            if self._peek() == ")":
                raise self._fail("empty parentheses")
            node = self._or_expr()
            if self._peek() != ")":
                raise self._fail("missing ')'")
            self._advance()
            return node
        if token in _OPERATORS:
            raise self._fail(f"operator {token!r} is missing a left operand")
        if token == ")":
            raise self._fail("unexpected ')'")
        self._advance()
        return LicenseRef(_checked_id(token, self._source, "license"))


def _checked_id(token: str, source: str, kind: str) -> str:
    if not _ID_PATTERN.match(token):
        raise SpdxSyntaxError(f"invalid {kind} identifier {token!r} in SPDX expression {source!r}")
    return token


def parseSpdxExpression(expression: object) -> SpdxNode:
    """Parse an SPDX license expression into an expression tree.

    Raises:
        SpdxSyntaxError: For a non-string, an empty or blank expression, an
            unknown operator, an invalid identifier, unbalanced parentheses,
            a missing operand, or a WITH clause that is malformed.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(expression).__name__}")
    if not expression.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(expression)
    # Tokens that look like operators in lower case are rejected by the
    # identifier check below, since SPDX operators are upper case only.
    return _Parser(tokens, expression).parse()


def evaluateExpression(node: SpdxNode, allowed: object) -> bool:
    """Return True when ``node`` is satisfied by the set of allowed licenses.

    ``LicenseRef`` is satisfied when its identifier is allowed; ``WithNode``
    when its license is allowed; ``AndNode`` when every operand is satisfied;
    ``OrNode`` when any operand is satisfied.
    """
    if isinstance(allowed, (str, bytes)) or not isinstance(allowed, (set, frozenset, list, tuple)):
        raise SpdxSyntaxError("allowed must be a collection of license identifiers")
    allowed_set = frozenset(allowed)
    return _satisfied(node, allowed_set)


def _satisfied(node: SpdxNode, allowed: frozenset[str]) -> bool:
    if isinstance(node, LicenseRef):
        return node.identifier in allowed
    if isinstance(node, WithNode):
        return node.license.identifier in allowed
    if isinstance(node, AndNode):
        return all(_satisfied(operand, allowed) for operand in node.operands)
    if isinstance(node, OrNode):
        return any(_satisfied(operand, allowed) for operand in node.operands)
    raise SpdxSyntaxError(f"unknown expression node {type(node).__name__}")



def _license_ids(node: SpdxNode) -> frozenset[str]:
    return node.licenses()


def _as_id_set(value: object, name: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(value, (set, frozenset, list, tuple)):
        raise TypeError(f"{name} must be a set, frozenset, list or tuple of license identifiers")
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise TypeError(f"{name} entries must be non-empty strings")
    return frozenset(item.strip() for item in value)


@dataclass(frozen=True)
class ComponentDecision:
    """Gate decision for one component.

    ``decision`` is :data:`ALLOW`, :data:`DENY` or :data:`REVIEW`; ``reasons``
    lists every policy that produced it, in evaluation order.
    """

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decide_component(
    name: str,
    expression: str,
    allowlist: frozenset[str] | None,
    denylist: frozenset[str],
    copyleft: frozenset[str] | None,
) -> ComponentDecision:
    """Apply the policies to one parsed expression, failing closed on errors."""
    try:
        node = parseSpdxExpression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, expression, DENY, (f"invalid license expression: {error}",))

    licenses = _license_ids(node)
    reasons: list[str] = []

    # Denylist: the expression is blocked when it cannot be satisfied
    # without using a denied license (OR alternatives may still rescue it).
    if denylist and not evaluateExpression(node, licenses - denylist):
        blocked = sorted(licenses & denylist)
        return ComponentDecision(name, expression, DENY, (f"denied license(s): {', '.join(blocked)}",))

    # Allowlist: the expression must be satisfiable by allowed licenses only.
    if allowlist is not None and not evaluateExpression(node, allowlist):
        return ComponentDecision(
            name, expression, DENY, ("license expression is not satisfiable by the allowlist",)
        )

    # Copyleft review: needs human review when no alternative avoids copyleft.
    if copyleft and not evaluateExpression(node, licenses - copyleft):
        reasons.append("copyleft license requires review")
        return ComponentDecision(name, expression, REVIEW, tuple(reasons))

    return ComponentDecision(name, expression, ALLOW, tuple(reasons))


def evaluateComponents(
    components: object,
    allowlist: object = None,
    denylist: object = None,
    copyleft_review: bool = True,
    copyleft: object = None,
) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` holding an SPDX expression.  A component that is malformed or
    whose expression does not parse is returned as :data:`DENY`.

    ``allowlist`` (optional): when given, a component's expression must be
    satisfiable using only these identifiers.
    ``denylist`` (optional): a component whose expression cannot be satisfied
    without a denied identifier is :data:`DENY`.
    ``copyleft_review``: when True, a component that needs a copyleft license
    (from ``copyleft``, default :data:`COPYLEFT_LICENSES`) is :data:`REVIEW`.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or an
            allowlist, denylist or copyleft collection is malformed.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allow_set = None if allowlist is None else _as_id_set(allowlist, "allowlist")
    deny_set = _as_id_set(denylist, "denylist")
    if not isinstance(copyleft_review, bool):
        raise TypeError("copyleft_review must be a boolean")
    copyleft_set: frozenset[str] | None = None
    if copyleft_review:
        copyleft_set = COPYLEFT_LICENSES if copyleft is None else _as_id_set(copyleft, "copyleft")

    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(f"components[{index}]", "", DENY, ("component must be a mapping",))
            )
            continue
        name = component.get("name")
        expression = component.get("license")
        if not isinstance(name, str) or not name.strip():
            decisions.append(
                ComponentDecision(f"components[{index}]", str(expression), DENY, ("name must be a non-empty string",))
            )
            continue
        if not isinstance(expression, str):
            decisions.append(ComponentDecision(name, str(expression), DENY, ("license must be a string",)))
            continue
        decisions.append(_decide_component(name, expression, allow_set, deny_set, copyleft_set))
    return decisions
