"""SPDX license expression evaluator and repository license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an immutable AST using a recursive-descent parser with the
usual precedence: ``WITH`` binds tightest, then ``AND``, then ``OR``;
parentheses group.  :func:`evaluate_expression` decides whether an expression
is acceptable given a set of allowed license identifiers.

:func:`evaluate_policy` checks a component inventory (a list of mappings with
a non-empty string ``name`` and a string ``license`` SPDX expression) against
an allowlist, a denylist and a set of copyleft licenses that need review.
Each component gets one :class:`ComponentDecision`.

Malformed expressions and unknown operators raise :class:`LicenseExpressionError`
(fail-closed): nothing is ever guessed.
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
    "COPYLEFT_LICENSES",
    "ComponentDecision",
    "LicenseExpressionError",
    "And",
    "Or",
    "With",
    "License",
    "evaluate_expression",
    "evaluate_policy",
    "parse_expression",
]

#: Per-component decisions, in increasing severity.
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Well-known copyleft SPDX identifiers that need human review by default.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CDDL-1.0",
        "EPL-1.0",
        "EPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EUPL-1.2",
    }
)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+\-]+)")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad policy input."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``+`` (or-later) suffix."""

    id: str

    def __str__(self) -> str:
        return self.id


@dataclass(frozen=True)
class With:
    """A license with an exception: ``license WITH exception``."""

    license: "Node"
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction of two or more sub-expressions."""

    operands: tuple["Node", ...]

    def __str__(self) -> str:
        return "(" + " AND ".join(str(item) for item in self.operands) + ")"


@dataclass(frozen=True)
class Or:
    """Disjunction of two or more sub-expressions."""

    operands: tuple["Node", ...]

    def __str__(self) -> str:
        return "(" + " OR ".join(str(item) for item in self.operands) + ")"


Node = Union[License, With, And, Or]


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component: ``decision`` is ALLOW, REVIEW or DENY."""

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
#
# Grammar (lowest precedence first):
#   expr    := and_expr ( "OR" and_expr )*
#   and_expr:= with_expr ( "AND" with_expr )*
#   with_expr := primary ( "WITH" IDENT )?
#   primary := IDENT | "(" expr ")"
# Operators are case-sensitive, as the SPDX specification requires.
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {stripped[pos:].lstrip()[:1]!r} at position {pos}"
            )
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("expression is empty")
        node = self._parse_or()
        if self._peek() is not None:
            raise LicenseExpressionError(
                f"unexpected token {self._peek()!r} in {self._text!r}"
            )
        return node

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._peek() == "WITH":
            self._advance()
            exception = self._advance()
            if exception in _OPERATORS or exception in ("(", ")"):
                raise LicenseExpressionError(f"expected exception id after WITH, got {exception!r}")
            if not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a license identifier")
            node = With(node, exception)
        return node

    def _parse_primary(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._parse_or()
            if self._peek() != ")":
                raise LicenseExpressionError(f"missing ')' in {self._text!r}")
            self._advance()
            return node
        if token in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} is missing a left operand")
        if token == ")":
            raise LicenseExpressionError(f"unexpected ')' in {self._text!r}")
        return License(token)


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises:
        LicenseExpressionError: When ``text`` is not a string, is empty, or is
            malformed (unbalanced parentheses, dangling or unknown operators,
            WITH without an exception, stray characters).
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise LicenseExpressionError("expression is empty")
    tokens = _tokenize(text)
    return _Parser(tokens, text).parse()


def _licenses_of(node: Node) -> Iterable[str]:
    """Yield the license ids named by the expression (ignoring exceptions)."""
    if isinstance(node, And) or isinstance(node, Or):
        for operand in node.operands:
            yield from _licenses_of(operand)
    elif isinstance(node, With):
        yield node.license.id
    else:
        yield node.id


def _satisfied(node: Node, allowed: frozenset[str]) -> bool:
    if isinstance(node, And):
        return all(_satisfied(operand, allowed) for operand in node.operands)
    if isinstance(node, Or):
        return any(_satisfied(operand, allowed) for operand in node.operands)
    if isinstance(node, With):
        return node.license.id in allowed
    return node.id in allowed


def evaluate_expression(text: object, allowed: Iterable[str]) -> bool:
    """Return True when the expression is satisfied by the ``allowed`` ids.

    A license is satisfied when its identifier is in ``allowed``; ``WITH``
    exceptions do not change that.  ``AND`` needs every operand, ``OR`` needs
    one.  ``allowed`` may be any iterable of strings.

    Raises:
        LicenseExpressionError: When the expression is malformed or ``allowed``
            is not an iterable of strings.
    """
    node = parse_expression(text)
    allowed_set = _to_id_set(allowed, "allowed")
    return _satisfied(node, allowed_set)


def _to_id_set(values: object, name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise LicenseExpressionError(f"{name} must be an iterable of license ids")
    result = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise LicenseExpressionError(f"{name} entries must be non-empty strings")
        result.add(value.strip())
    return frozenset(result)


def _component_name(component: Mapping[str, Any], index: int) -> str:
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise LicenseExpressionError(f"components[{index}].name must be a non-empty string")
    return name.strip()


def _component_license(component: Mapping[str, Any], index: int) -> str:
    text = component.get("license")
    if not isinstance(text, str):
        raise LicenseExpressionError(f"components[{index}].license must be an SPDX expression string")
    return text.strip()


def evaluate_policy(
    components: object,
    allowlist: Iterable[str],
    denylist: Iterable[str] = (),
    copyleft: Iterable[str] = COPYLEFT_LICENSES,
) -> list[ComponentDecision]:
    """Decide every component of an inventory against the license policy.

    ``components`` is a list or tuple of mappings, each with a non-empty string
    ``name`` and a string ``license`` SPDX expression.  The policy is applied
    in this order:

    - DENY when the expression cannot be satisfied using allowed licenses that
      are not denied, i.e. no allowed option exists.  Each denied license the
      expression names is listed in ``reasons``.
    - REVIEW when the expression is satisfiable but only by using a copyleft
      license (every satisfying option needs one).
    - ALLOW otherwise.  An ``OR`` with one non-copyleft option is ALLOW even
      when another option is copyleft, because the non-copyleft option can be
      chosen.

    Returns one :class:`ComponentDecision` per component, in input order.

    Raises:
        LicenseExpressionError: When ``components`` is not a list or tuple, a
            component is malformed, a license expression is malformed, or a
            policy set is not an iterable of non-empty strings.
    """
    if not isinstance(components, (list, tuple)):
        raise LicenseExpressionError("components must be a list or tuple")
    allowed = _to_id_set(allowlist, "allowlist")
    denied = _to_id_set(denylist, "denylist")
    copyleft_ids = _to_id_set(copyleft, "copyleft")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise LicenseExpressionError(f"components[{index}] must be a mapping")
        name = _component_name(component, index)
        text = _component_license(component, index)
        node = parse_expression(text)
        decisions.append(_decide_component(name, text, node, allowed, denied, copyleft_ids))
    return decisions


def _decide_component(
    name: str,
    text: str,
    node: Node,
    allowed: frozenset[str],
    denied: frozenset[str],
    copyleft: frozenset[str],
) -> ComponentDecision:
    usable = allowed - denied
    if not _satisfied(node, usable):
        reasons = [f"license {lic!r} is denied" for lic in sorted(set(_licenses_of(node))) if lic in denied]
        if not reasons:
            reasons = ["no allowed license option satisfies the expression"]
        return ComponentDecision(name, text, DENY, tuple(reasons))
    if _satisfied(node, usable - copyleft):
        return ComponentDecision(name, text, ALLOW)
    reasons = [
        f"copyleft license {lic!r} requires review"
        for lic in sorted(set(_licenses_of(node)))
        if lic in copyleft
    ]
    return ComponentDecision(name, text, REVIEW, tuple(reasons))
