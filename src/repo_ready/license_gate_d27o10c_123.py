"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parseSpdxExpression` turns an SPDX license
expression into an AST with a recursive-descent parser.  Supported grammar
(``AND`` binds tighter than ``OR``, parentheses group, ``WITH`` attaches an
exception to a single license id)::

    expression := or_expr
    or_expr    := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]
    license    := idstring [ "+" ]

Operators are case-sensitive, as the SPDX specification requires.  Any
malformed expression, unbalanced parenthesis, empty input or unknown operator
raises :class:`SpdxSyntaxError` (fail-closed).

:func:`evaluateSpdxExpression` decides an expression against a set of
allowed license ids, while :func:`evaluateComponentPolicy` evaluates a
component inventory against three policies:

- ``allowlist``: a component passes when its expression is satisfied by
  the allowed ids;
- ``denylist``: a component fails when its expression can only be satisfied
  by denied ids (a denied id that is not avoidable);
- ``copyleft``: a component is flagged for review when any license it names
  is a copyleft license.

Every component receives a :class:`ComponentDecision` with ``status`` in
:data:`STATUSES` and the list of ``reasons`` explaining it.  Malformed
component records are reported as ``invalid`` rather than passing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "COPYLEFT_LICENSES",
    "STATUS_BLOCKED",
    "STATUS_INVALID",
    "STATUS_PASS",
    "STATUS_REVIEW",
    "STATUSES",
    "ComponentDecision",
    "LicenseNode",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "SpdxSyntaxError",
    "WithNode",
    "evaluateComponentPolicy",
    "evaluateSpdxExpression",
    "licenseIds",
    "parseSpdxExpression",
]

STATUS_PASS = "pass"
STATUS_REVIEW = "review"
STATUS_BLOCKED = "blocked"
STATUS_INVALID = "invalid"
#: Component decision statuses.
STATUSES: tuple[str, ...] = (STATUS_PASS, STATUS_REVIEW, STATUS_BLOCKED, STATUS_INVALID)

#: License ids treated as copyleft by the copyleft-review policy.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-1.0",
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CDDL-1.0",
        "CDDL-1.1",
        "EPL-1.0",
        "EPL-2.0",
        "EUPL-1.2",
        "GPL-1.0",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.0",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-1.1",
        "MPL-2.0",
        "SSPL-1.0",
    }
)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9][A-Za-z0-9.\-+]*)")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*\+?$")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally carrying an exception via ``WITH``."""

    license_id: str
    exception: str | None = None

    def ids(self) -> frozenset[str]:
        return frozenset({self.license_id})


@dataclass(frozen=True)
class WithNode:
    """A license combined with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``)."""

    license: LicenseRef

    @property
    def license_id(self) -> str:
        return self.license.license_id

    @property
    def exception(self) -> str | None:
        return self.license.exception


@dataclass(frozen=True)
class AndNode:
    """Conjunction: every operand must be satisfied."""

    operands: tuple["LicenseNode", ...]


@dataclass(frozen=True)
class OrNode:
    """Disjunction: any operand may be chosen."""

    operands: tuple["LicenseNode", ...]


LicenseNode = Union[LicenseRef, WithNode, AndNode, OrNode]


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

    def parse(self) -> LicenseNode:
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r}")
        return node

    def _or_expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _primary(self) -> LicenseNode:
        token = self._advance()
        if token == "(":
            node = self._or_expr()
            if self._peek() != ")":
                raise SpdxSyntaxError("missing closing parenthesis")
            self._advance()
            return node
        if token == ")":
            raise SpdxSyntaxError("unexpected ')'")
        if token in _OPERATORS:
            raise SpdxSyntaxError(f"operator {token!r} is missing a license operand")
        if not _ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r}")
        if self._peek() == "WITH":
            self._advance()
            exception = self._peek()
            if exception is None or exception in _OPERATORS or exception in ("(", ")"):
                raise SpdxSyntaxError("WITH must be followed by an exception id")
            self._advance()
            if not _ID_RE.match(exception) or exception.endswith("+"):
                raise SpdxSyntaxError(f"invalid exception id {exception!r}")
            return WithNode(LicenseRef(token, exception))
        return LicenseRef(token)


def parseSpdxExpression(expression: object) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: For non-string, empty or malformed input, unknown
            operators, unbalanced parentheses or a dangling operator.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(expression).__name__}")
    if not expression.strip():
        raise SpdxSyntaxError("expression is empty")
    tokens = _tokenize(expression)
    if not tokens:
        raise SpdxSyntaxError("expression is empty")
    return _Parser(tokens).parse()


def licenseIds(node: LicenseNode) -> frozenset[str]:
    """Return every license id mentioned in ``node``."""
    if isinstance(node, (LicenseRef, WithNode)):
        return frozenset({node.license_id})
    result: frozenset[str] = frozenset()
    for operand in node.operands:
        result |= licenseIds(operand)
    return result


def _satisfied(node: LicenseNode, allowed: frozenset[str]) -> bool:
    if isinstance(node, (LicenseRef, WithNode)):
        return node.license_id in allowed
    if isinstance(node, AndNode):
        return all(_satisfied(operand, allowed) for operand in node.operands)
    return any(_satisfied(operand, allowed) for operand in node.operands)


def evaluateSpdxExpression(expression: object, allowed: object) -> bool:
    """Return True when ``expression`` can be satisfied using only ``allowed`` ids.

    ``OR`` needs one satisfiable operand, ``AND`` needs all of them.

    Raises:
        SpdxSyntaxError: When the expression is malformed.
        TypeError: When ``allowed`` is not a collection of strings.
    """
    node = parseSpdxExpression(expression)
    return _satisfied(node, _normalise_ids(allowed, "allowed"))


def _normalise_ids(values: object, name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (set, frozenset, list, tuple)):
        raise TypeError(f"{name} must be a set, frozenset, list or tuple of strings")
    result = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise TypeError(f"{name} entries must be non-empty strings")
        result.add(value.strip())
    return frozenset(result)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    expression: str
    status: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "status": self.status,
            "reasons": list(self.reasons),
        }


def _satisfiable_without(node: LicenseNode, denied: frozenset[str]) -> bool:
    """True when the expression can be satisfied choosing no denied id."""
    if isinstance(node, (LicenseRef, WithNode)):
        return node.license_id not in denied
    if isinstance(node, AndNode):
        return all(_satisfiable_without(operand, denied) for operand in node.operands)
    return any(_satisfiable_without(operand, denied) for operand in node.operands)


def _decide(name: str, expression: str, node: LicenseNode, policy: Mapping[str, frozenset[str]]) -> ComponentDecision:
    reasons: list[str] = []
    status = STATUS_PASS
    allowlist = policy.get("allowlist")
    denylist = policy.get("denylist", frozenset())
    if allowlist is not None and not _satisfied(node, allowlist):
        reasons.append("expression is not satisfied by the allowlist")
        status = STATUS_BLOCKED
    if denylist and not _satisfiable_without(node, denylist):
        reasons.append("every way to satisfy the expression uses a denied license")
        status = STATUS_BLOCKED
    copyleft = sorted(licenseIds(node) & COPYLEFT_LICENSES)
    if copyleft and status == STATUS_PASS:
        reasons.append("copyleft license requires review: " + ", ".join(copyleft))
        status = STATUS_REVIEW
    if status == STATUS_PASS:
        reasons.append("all policies satisfied")
    return ComponentDecision(name, expression, status, tuple(reasons))


def evaluateComponentPolicy(
    components: object,
    allowlist: object = None,
    denylist: object = None,
) -> list[ComponentDecision]:
    """Evaluate a component inventory against allow, deny and copyleft policies.

    ``components`` is a list or tuple of mappings, each with a non-empty string
    ``name`` and a non-empty string ``license`` expression.  ``allowlist`` (when
    given) is the set of license ids that are acceptable; ``denylist`` lists
    license ids that must not be used.  A component is:

    - ``blocked`` when its expression cannot be satisfied by the allowlist, or
      every choice needs a denied license;
    - ``review`` when it passes but names a copyleft license;
    - ``pass`` otherwise;
    - ``invalid`` when its record or expression is malformed (fail-closed).

    Raises:
        TypeError: When ``components``, ``allowlist`` or ``denylist`` has the
            wrong type.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allow = None if allowlist is None else _normalise_ids(allowlist, "allowlist")
    deny = frozenset() if denylist is None else _normalise_ids(denylist, "denylist")
    policy: dict[str, frozenset[str]] = {"denylist": deny}
    if allow is not None:
        policy["allowlist"] = allow
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(
                    f"components[{index}]", "", STATUS_INVALID, ("component must be a mapping",)
                )
            )
            continue
        name = component.get("name")
        expression = component.get("license")
        label = name.strip() if isinstance(name, str) and name.strip() else f"components[{index}]"
        if not isinstance(name, str) or not name.strip():
            decisions.append(
                ComponentDecision(label, str(expression), STATUS_INVALID, ("name must be a non-empty string",))
            )
            continue
        if not isinstance(expression, str):
            decisions.append(
                ComponentDecision(label, str(expression), STATUS_INVALID, ("license must be a string",))
            )
            continue
        try:
            node = parseSpdxExpression(expression)
        except SpdxSyntaxError as error:
            decisions.append(ComponentDecision(label, expression, STATUS_INVALID, (str(error),)))
            continue
        decisions.append(_decide(label, expression.strip(), node, policy))
    return decisions
