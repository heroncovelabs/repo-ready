"""Evaluate SPDX license expressions and gate dependency licenses by policy.

Pure standard library.

SPDX expression grammar (recursive descent, ``AND`` binds tighter than ``OR``)::

    expression := or_expr
    or_expr    := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]

Operators are case-sensitive keywords as written in the SPDX specification.
Anything that does not fit the grammar raises :class:`SpdxSyntaxError`
(fail-closed).  Unknown operators such as ``XOR`` are lexed as identifiers and
therefore fail the grammar as well.

:func:`evaluate_policy` checks a component inventory against an allowlist, a
denylist and a copyleft-review list.  Each component receives one
:class:`ComponentDecision` whose ``decision`` is one of :data:`DECISIONS`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "LicenseNode",
    "SpdxSyntaxError",
    "evaluate_expression",
    "evaluate_policy",
    "parse_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"
DECISIONS: tuple[str, ...] = (ALLOW, DENY, REVIEW)

_KEYWORDS = frozenset({"AND", "OR", "WITH"})
# Operators that other SPDX-like dialects use; rejected explicitly, never treated as ids.
_UNKNOWN_OPERATORS = frozenset({"XOR", "NOT", "NAND", "NOR", "IF", "ELSE"})
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+\-:]+)")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad input."""


@dataclass(frozen=True)
class LicenseNode:
    """A parsed expression node.

    ``kind`` is ``"license"``, ``"and"`` or ``"or"``.  A license node holds its
    identifier in ``license_id`` and an optional ``WITH`` exception id in
    ``exception``; compound nodes hold their operands in ``children``.
    """

    kind: str
    license_id: str | None = None
    exception: str | None = None
    children: tuple["LicenseNode", ...] = field(default_factory=tuple)

    def license_ids(self) -> tuple[str, ...]:
        """Return every license identifier in the tree, in source order."""
        if self.kind == "license":
            return (self.license_id,) if self.license_id is not None else ()
        ids: list[str] = []
        for child in self.children:
            ids.extend(child.license_ids())
        return tuple(ids)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None:
            raise SpdxSyntaxError(
                f"unexpected character {stripped[position:].lstrip()[:1]!r} at offset {position}"
            )
        tokens.append(match.group(1))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the token list produced by :func:`_tokenize`."""

    def __init__(self, tokens: list[str], source: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source = source

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._source!r}")
        self._pos += 1
        return token

    def parse(self) -> LicenseNode:
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} in {self._source!r}")
        return node

    def _or_expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._take()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else LicenseNode("or", children=tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._take()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else LicenseNode("and", children=tuple(operands))

    def _primary(self) -> LicenseNode:
        token = self._take()
        if token == "(":
            node = self._or_expr()
            if self._peek() != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._source!r}")
            self._take()
            if self._peek() == "WITH":
                raise SpdxSyntaxError("WITH may only follow a license identifier")
            return node
        if token in _KEYWORDS or token == ")":
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._source!r}")
        if token in _UNKNOWN_OPERATORS:
            raise SpdxSyntaxError(f"unknown operator {token!r} in {self._source!r}")
        if self._peek() == "WITH":
            self._take()
            exception = self._take()
            if exception in _KEYWORDS or exception in ("(", ")"):
                raise SpdxSyntaxError(f"invalid exception {exception!r} in {self._source!r}")
            return LicenseNode("license", license_id=token, exception=exception)
        return LicenseNode("license", license_id=token)


def parse_expression(expression: object) -> LicenseNode:
    """Parse an SPDX license expression into a :class:`LicenseNode` tree.

    Raises:
        SpdxSyntaxError: For non-string, empty or malformed input, or any
            operator outside ``AND``, ``OR`` and ``WITH``.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(expression).__name__}")
    if not expression.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(expression)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    return _Parser(tokens, expression).parse()


def _satisfied(node: LicenseNode, accept: "set[str] | frozenset[str]") -> bool:
    """Return True when ``node`` can be satisfied using only licenses in ``accept``.

    ``AND`` needs every operand, ``OR`` needs one.  A ``WITH`` exception does
    not change the license it qualifies, so only the license id is checked.
    """
    if node.kind == "license":
        return node.license_id in accept
    if node.kind == "and":
        return all(_satisfied(child, accept) for child in node.children)
    return any(_satisfied(child, accept) for child in node.children)


def _as_node(expression: "str | LicenseNode") -> LicenseNode:
    return expression if isinstance(expression, LicenseNode) else parse_expression(expression)


def evaluate_expression(expression: "str | LicenseNode", allowed: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfied by the licenses in ``allowed``.

    ``AND`` requires all operands to be allowed and ``OR`` requires at least
    one.  ``WITH`` exceptions are not checked against ``allowed``.

    Raises:
        SpdxSyntaxError: When ``expression`` is malformed.
        TypeError: When ``allowed`` is a bare string or not iterable.
    """
    if isinstance(allowed, str):
        raise TypeError("allowed must be an iterable of license ids, not a string")
    accept = frozenset(allowed)
    return _satisfied(_as_node(expression), accept)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component.

    ``decision`` is one of :data:`DECISIONS`.  ``reason`` explains it in one
    sentence; ``license`` is the expression as supplied.
    """

    name: str
    license: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reason": self.reason,
        }


def _id_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, str):
        raise TypeError(f"{name} must be an iterable of license ids, not a string")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {value!r}")
        result.add(value.strip())
    return frozenset(result)


def _decide(
    node: LicenseNode,
    allowlist: frozenset[str],
    denylist: frozenset[str],
    copyleft: frozenset[str],
) -> tuple[str, str]:
    # Order matters: a denied-only expression must be DENY even if it is also
    # not on the allowlist; a non-copyleft allowed path wins over copyleft.
    usable = frozenset(lic for lic in allowlist | copyleft if lic not in denylist)
    if not _satisfied(node, usable):
        if any(lic in denylist for lic in node.license_ids()):
            return DENY, "license expression can only be satisfied by denied licenses"
        return REVIEW, "license expression is not satisfied by the allowlist"
    if _satisfied(node, usable - copyleft):
        return ALLOW, "license expression is satisfied by allowed non-copyleft licenses"
    return REVIEW, "license expression requires a copyleft license; review needed"


def evaluate_policy(
    components: object,
    allowlist: Iterable[str],
    denylist: Iterable[str] = (),
    copyleft: Iterable[str] = (),
) -> list[ComponentDecision]:
    """Decide allow, deny or review for every component in ``components``.

    Each component is a mapping with a non-blank string ``name`` and a
    ``license`` SPDX expression.  A malformed expression fails closed: the
    component is denied with the parser's message as its reason.

    Rules, applied in order:

    - Denied when the expression cannot be satisfied without denylisted licenses.
    - Allowed when it is satisfied by allowlisted, non-copyleft licenses.
    - Review when it needs a copyleft license that is otherwise permitted.
    - Review when the allowlist does not satisfy the expression at all.

    Returns one :class:`ComponentDecision` per component, in input order.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a policy list
            is a bare string or not iterable.
        ValueError: When a component is not a mapping with a non-blank ``name``
            and string ``license``, or a policy entry is blank.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allow = _id_set(allowlist, "allowlist")
    deny = _id_set(denylist, "denylist")
    copy = _id_set(copyleft, "copyleft")
    results: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise ValueError(f"components[{index}] must be a mapping")
        name = component.get("name")
        license_text = component.get("license")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        if not isinstance(license_text, str):
            raise ValueError(f"components[{index}].license must be a string")
        try:
            node = parse_expression(license_text)
        except SpdxSyntaxError as error:
            results.append(ComponentDecision(name, license_text, DENY, f"malformed license: {error}"))
            continue
        decision, reason = _decide(node, allow, deny, copy)
        results.append(ComponentDecision(name, license_text, decision, reason))
    return results
