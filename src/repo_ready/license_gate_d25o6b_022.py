"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an immutable tree using a recursive-descent parser with the
usual precedence: ``WITH`` binds tightest, then ``AND``, then ``OR``.
Parentheses group.  Malformed input and unknown operators raise
:class:`SpdxSyntaxError` (fail-closed).

:func:`evaluate_component` decides one component against a
:class:`LicensePolicy`; :func:`evaluate_inventory` does so for a list of
components.  Each decision is a :class:`ComponentDecision` with a ``verdict``
of :data:`ALLOWED`, :data:`DENIED` or :data:`REVIEW`.

Policy semantics, applied to the set of license ids a component's expression
can resolve to (the expression is judged by its license ids, ignoring
exceptions):

- An expression that names a denied license is denied.
- Otherwise, when an allowlist is configured and the expression cannot be
  satisfied by allowed licenses, the component is denied.
- Otherwise, when any license id needs copyleft review, the component is
  ``REVIEW``.
- Otherwise the component is ``ALLOWED``.

Evaluation of an expression with ``OR`` is satisfiable by any branch, with
``AND`` by all branches.  Unknown SPDX ids are not special-cased here; they
are only matched against the policy lists.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOWED",
    "DENIED",
    "REVIEW",
    "ComponentDecision",
    "LicensePolicy",
    "SpdxSyntaxError",
    "And",
    "License",
    "Or",
    "With",
    "evaluate_component",
    "evaluate_inventory",
    "license_ids",
    "parse_expression",
]

ALLOWED = "allowed"
DENIED = "denied"
REVIEW = "review"

#: Default copyleft licenses that need human review.
DEFAULT_COPYLEFT: frozenset[str] = frozenset(
    {
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EPL-2.0",
    }
)


class SpdxSyntaxError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license id, optionally carrying a ``WITH`` exception."""

    id: str
    exception: str | None = None


@dataclass(frozen=True)
class With:
    """``license WITH exception``; ``license`` is always a :class:`License`."""

    license: License
    exception: str


@dataclass(frozen=True)
class And:
    """Conjunction of two or more operands."""

    operands: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    """Disjunction of two or more operands."""

    operands: tuple["Node", ...]


Node = Union[License, With, And, Or]

_TOKEN_RE = re.compile(
    r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+]*(?::[A-Za-z0-9.\-]+)?))"
)


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into ``(``, ``)`` and word tokens; fail on anything else."""
    tokens: list[str] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None:
            raise SpdxSyntaxError(f"unexpected character {stripped[pos:].lstrip()[:1]!r} at {pos}")
        if match.group(1):
            tokens.append("(")
        elif match.group(2):
            tokens.append(")")
        else:
            tokens.append(match.group(3))
        pos = match.end()
    return tokens


_OPERATORS = frozenset({"AND", "OR", "WITH"})


class _Parser:
    """Recursive-descent parser: or_expr -> and_expr (OR and_expr)*, etc."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._or()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r}")
        return node

    def _or(self) -> Node:
        operands = [self._and()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and(self) -> Node:
        operands = [self._with()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._next()
            exception = self._next()
            if exception == "(" or exception == ")" or exception in _OPERATORS:
                raise SpdxSyntaxError(f"expected exception id after WITH, got {exception!r}")
            if not isinstance(node, License) or node.exception is not None:
                raise SpdxSyntaxError("WITH must follow a single license id")
            return With(node, exception)
        return node

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._or()
            closing = self._next()
            if closing != ")":
                raise SpdxSyntaxError(f"expected ')', got {closing!r}")
            return node
        if token == ")" or token in _OPERATORS:
            raise SpdxSyntaxError(f"unexpected token {token!r}")
        return License(token)


def parse_expression(text: object) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises:
        SpdxSyntaxError: For non-string, empty, malformed or unbalanced input,
            operators in the wrong place, or unknown operators such as ``NOT``.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    if not tokens:
        raise SpdxSyntaxError("expression must not be empty")
    for token in tokens:
        if token.upper() in _OPERATORS | {"NOT"} and token not in _OPERATORS:
            # Lower-case operators and NOT are not part of this grammar.
            raise SpdxSyntaxError(f"unknown operator {token!r}")
    return _Parser(tokens).parse()


def license_ids(node: Node) -> frozenset[str]:
    """Return every license id named anywhere in ``node`` (exceptions excluded)."""
    if isinstance(node, License):
        return frozenset({node.id})
    if isinstance(node, With):
        return license_ids(node.license)
    ids: set[str] = set()
    for operand in node.operands:
        ids |= license_ids(operand)
    return frozenset(ids)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review ids.

    ``allowlist`` of ``None`` means every license not denied is acceptable.
    """

    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = DEFAULT_COPYLEFT

    def __post_init__(self) -> None:
        if self.allowlist is not None and not isinstance(self.allowlist, frozenset):
            raise TypeError("allowlist must be a frozenset or None")
        if not isinstance(self.denylist, frozenset):
            raise TypeError("denylist must be a frozenset")
        if not isinstance(self.copyleft, frozenset):
            raise TypeError("copyleft must be a frozenset")


@dataclass(frozen=True)
class ComponentDecision:
    """Gate result for one component.

    ``licenses`` holds the sorted license ids named by the expression, and
    ``reason`` says why the verdict was reached.
    """

    name: str
    expression: str
    verdict: str
    reason: str
    licenses: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "verdict": self.verdict,
            "reason": self.reason,
            "licenses": list(self.licenses),
        }


def _satisfiable(node: Node, ok: "frozenset[str] | None", denied: frozenset[str]) -> bool:
    """Return True when the expression can be met with licenses that pass the test.

    A license passes when it is in ``ok`` (if ``ok`` is not None) and not in
    ``denied``.  OR needs one passing branch, AND needs all of them.
    """
    if isinstance(node, License):
        return node.id not in denied and (ok is None or node.id in ok)
    if isinstance(node, With):
        return _satisfiable(node.license, ok, denied)
    results = (_satisfiable(operand, ok, denied) for operand in node.operands)
    return any(results) if isinstance(node, Or) else all(results)


def evaluate_component(name: object, expression: object, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component from its SPDX ``expression``.

    Raises:
        ValueError: When ``name`` is not a non-empty string.
        TypeError: When ``policy`` is not a :class:`LicensePolicy`.
    A malformed expression does not raise: it yields a :data:`DENIED`
    decision (fail-closed) whose reason carries the syntax error.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    text = expression if isinstance(expression, str) else repr(expression)
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, text, DENIED, f"invalid expression: {error}")
    ids = tuple(sorted(license_ids(node)))
    if not _satisfiable(node, None, policy.denylist):
        return ComponentDecision(name, text, DENIED, "expression cannot be satisfied without a denylisted license", ids)
    if policy.allowlist is not None and not _satisfiable(node, policy.allowlist, policy.denylist):
        return ComponentDecision(name, text, DENIED, "expression is not satisfiable by the allowlist", ids)
    flagged = sorted(set(ids) & policy.copyleft)
    if flagged:
        return ComponentDecision(name, text, REVIEW, f"copyleft license needs review: {', '.join(flagged)}", ids)
    return ComponentDecision(name, text, ALLOWED, "all licenses permitted", ids)


def evaluate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Decide every component of ``components``, keeping input order.

    Each component is a mapping with a ``name`` and a ``license`` expression.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or a component
            is not a mapping.
        ValueError: When a component lacks a valid ``name``.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise TypeError(f"components[{index}] must be a mapping")
        decisions.append(evaluate_component(component.get("name"), component.get("license"), policy))
    return decisions
