"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression into an AST using a
recursive-descent parser.  Grammar (``OR`` binds loosest, ``AND`` tighter,
``WITH`` binds a license id to an exception id and is tightest)::

    expression := and_expr ( "OR" and_expr )*
    and_expr    := primary ( "AND" primary )*
    primary     := "(" expression ")" | simple ( "WITH" exception_id )?
    simple      := license_id [ "+" ]

Operators are case-sensitive as in SPDX.  Anything that is not a valid
expression raises :class:`SpdxSyntaxError`; unknown operator-like words are
rejected rather than treated as license ids (fail-closed).

:func:`evaluate_inventory` applies a :class:`LicensePolicy` (allowlist,
denylist and copyleft-review sets) to a component inventory and returns one
:class:`ComponentDecision` per component.  A component is ``"allow"``,
``"deny"`` or ``"review"``.  Malformed inventory entries raise
:class:`InventoryError`.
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
    "ComponentDecision",
    "ComponentInput",
    "InventoryError",
    "LicensePolicy",
    "SpdxSyntaxError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
    "policy_from_mapping",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"
DECISIONS: tuple[str, ...] = (ALLOW, DENY, REVIEW)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\(|\)|\+|[A-Za-z0-9.\-:_]+")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, including unknown operators."""


class InventoryError(ValueError):
    """Raised for malformed policies or component inventories."""


@dataclass(frozen=True)
class LicenseRef:
    """A simple license id, optionally ``+`` (or-later) and ``WITH`` exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None


@dataclass(frozen=True)
class Compound:
    """``AND`` or ``OR`` of two or more operands."""

    operator: str
    operands: tuple[Any, ...]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.strip()
    while position < len(stripped):
        char = stripped[position]
        if char.isspace():
            position += 1
            continue
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character {char!r} at offset {position}")
        tokens.append(match.group(0))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Any:
        node = self._expression()
        if self._peek() is not None:
            raise SpdxSyntaxError(f"unexpected token {self._peek()!r}")
        return node

    def _expression(self) -> Any:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Compound("OR", tuple(operands))

    def _and_expr(self) -> Any:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else Compound("AND", tuple(operands))

    def _primary(self) -> Any:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                raise SpdxSyntaxError("expected ')'")
            return node
        return self._simple(token)

    def _simple(self, token: str) -> LicenseRef:
        if token in _OPERATORS or token in ("(", ")", "+"):
            raise SpdxSyntaxError(f"expected a license id, found {token!r}")
        license_id = token
        or_later = False
        if self._peek() == "+":
            self._next()
            or_later = True
        exception = None
        if self._peek() == "WITH":
            self._next()
            exc = self._next()
            if exc in _OPERATORS or exc in ("(", ")", "+"):
                raise SpdxSyntaxError(f"expected an exception id, found {exc!r}")
            exception = exc
            if self._peek() == "+":
                raise SpdxSyntaxError("'+' cannot follow a WITH exception")
        return LicenseRef(license_id, or_later, exception)


def parse_expression(text: object) -> Any:
    """Parse an SPDX license expression into an AST.

    Returns a :class:`LicenseRef` for a simple id, or a :class:`Compound`.

    Raises:
        SpdxSyntaxError: For non-string, empty, or malformed input, including
            unknown operators such as ``"MIT XOR Apache-2.0"``.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens).parse()


def evaluate_expression(node: Any, allowed: Iterable[str]) -> bool:
    """Return True when the expression is satisfied by the allowed license ids.

    A simple id is satisfied when it is in ``allowed``; ``X+`` is satisfied
    when ``X`` or any later version is allowed (the set is checked for ``X``
    only, so ``X+`` requires ``X``); ``X WITH E`` is satisfied when ``X`` is
    allowed (the exception is recorded but does not change satisfaction).
    ``AND`` needs every operand, ``OR`` needs any operand.
    """
    allowed_set = set(allowed)
    return _satisfied(node, allowed_set)


def _satisfied(node: Any, allowed: set[str]) -> bool:
    if isinstance(node, LicenseRef):
        return node.license_id in allowed
    if isinstance(node, Compound):
        results = (_satisfied(operand, allowed) for operand in node.operands)
        return all(results) if node.operator == "AND" else any(results)
    raise SpdxSyntaxError(f"unknown expression node {type(node).__name__}")


def _licenses_in(node: Any) -> set[str]:
    if isinstance(node, LicenseRef):
        return {node.license_id}
    found: set[str] = set()
    for operand in node.operands:
        found |= _licenses_in(operand)
    return found


@dataclass(frozen=True)
class LicensePolicy:
    """Sets of license ids: ``allow``, ``deny`` and ``review`` (copyleft)."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ComponentInput:
    """One inventory component: a non-empty ``name`` and an SPDX ``license`` expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component.

    ``decision`` is ``"allow"``, ``"deny"`` or ``"review"``; ``reason`` explains
    it; ``licenses`` lists the license ids the expression mentions, sorted.
    """

    name: str
    license: str
    decision: str
    reason: str
    licenses: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reason": self.reason,
            "licenses": list(self.licenses),
        }


def _id_set(value: object, name: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise InventoryError(f"{name} must be a list of license ids")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise InventoryError(f"{name} entries must be non-empty strings")
        result.add(item.strip())
    return frozenset(result)


def policy_from_mapping(data: object) -> LicensePolicy:
    """Build a :class:`LicensePolicy` from ``{"allow", "deny", "review"}`` lists.

    Missing keys mean empty sets.  Overlap between allow and deny is rejected
    because it makes the policy contradictory.

    Raises:
        InventoryError: When ``data`` is not a mapping, has unknown keys, or
            holds malformed or contradictory lists.
    """
    if not isinstance(data, Mapping):
        raise InventoryError("policy must be a mapping")
    unknown = set(data) - {"allow", "deny", "review"}
    if unknown:
        raise InventoryError(f"unknown policy keys: {', '.join(sorted(map(str, unknown)))}")
    policy = LicensePolicy(
        allow=_id_set(data.get("allow"), "allow"),
        deny=_id_set(data.get("deny"), "deny"),
        review=_id_set(data.get("review"), "review"),
    )
    overlap = policy.allow & policy.deny
    if overlap:
        raise InventoryError(f"license ids in both allow and deny: {', '.join(sorted(overlap))}")
    return policy


def _component(item: object, index: int) -> ComponentInput:
    field_name = f"components[{index}]"
    if not isinstance(item, Mapping):
        raise InventoryError(f"{field_name} must be a mapping")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise InventoryError(f"{field_name}.name must be a non-empty string")
    license_text = item.get("license")
    if not isinstance(license_text, str) or not license_text.strip():
        raise InventoryError(f"{field_name}.license must be a non-empty string")
    return ComponentInput(name.strip(), license_text.strip())


def _decide(name: str, license_text: str, policy: LicensePolicy) -> ComponentDecision:
    try:
        node = parse_expression(license_text)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, license_text, DENY, f"malformed license expression: {error}", ())
    licenses = tuple(sorted(_licenses_in(node)))
    # Fail-closed order: any denied id in the expression is a hard deny, then
    # the expression must be satisfiable by the allowlist, then copyleft review.
    denied = sorted(set(licenses) & policy.deny)
    if denied:
        return ComponentDecision(name, license_text, DENY, f"denied license: {', '.join(denied)}", licenses)
    # Review ids are not yet approved, so they count as acceptable only for the
    # satisfiability check; the expression still needs review when the
    # allowlist alone cannot satisfy it (e.g. "GPL" or "MIT AND GPL").
    if not evaluate_expression(node, policy.allow | policy.review):
        return ComponentDecision(name, license_text, DENY, "expression not satisfied by the allowlist", licenses)
    flagged = sorted(set(licenses) & policy.review)
    if flagged and not evaluate_expression(node, policy.allow):
        return ComponentDecision(
            name, license_text, REVIEW, f"copyleft review required: {', '.join(flagged)}", licenses
        )
    return ComponentDecision(name, license_text, ALLOW, "allowed by policy", licenses)


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Return one :class:`ComponentDecision` per component, in input order.

    A component is denied when its expression is malformed, mentions a denied
    id, or cannot be satisfied by the allowlist.  Otherwise it needs review
    when it mentions a review id, and is allowed when it passes all checks.

    Raises:
        InventoryError: When ``components`` is not a list or tuple, or any
            component is malformed, or ``policy`` is not a :class:`LicensePolicy`.
    """
    if not isinstance(policy, LicensePolicy):
        raise InventoryError("policy must be a LicensePolicy")
    if not isinstance(components, (list, tuple)):
        raise InventoryError("components must be a list or tuple")
    decisions: list[ComponentDecision] = []
    for index, item in enumerate(components):
        component = _component(item, index)
        decisions.append(_decide(component.name, component.license, policy))
    return decisions
