"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_spdx` turns an SPDX license expression
into a tree using a recursive-descent parser with the grammar::

    expression  := and_expr ( "OR" and_expr )*
    and_expr    := primary ( "AND" primary )*
    primary     := "(" expression ")" | simple
    simple      := ID [ "+" ] [ "WITH" ID ]

``AND`` binds tighter than ``OR``; ``WITH`` binds to a single license only.
Operators are upper-case, as in the SPDX specification.

Malformed expressions raise :class:`SPDXSyntaxError`; a word in operator
position that is not ``AND``, ``OR`` or ``WITH`` raises
:class:`UnknownOperatorError`.  Callers never receive a partial result, so the
gate fails closed.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to component
records (mappings with ``name``, optional ``version`` and ``license``) and
returns one :class:`ComponentDecision` per component with decision
``"allow"``, ``"deny"`` or ``"review"`` and a human-readable reason.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "License",
    "LicensePolicy",
    "Or",
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "gate_passes",
    "is_copyleft",
    "license_ids",
    "parse_spdx",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

#: Case-insensitive prefixes of licenses that require copyleft review.
COPYLEFT_PREFIXES = (
    "agpl", "cc-by-sa", "cddl", "cpl", "epl", "eupl", "gpl", "lgpl", "mpl",
    "osl", "sspl",
)

_OPERATORS = ("AND", "OR", "WITH")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:_]*")
_SPACE_RE = re.compile(r"\s*")


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX expressions (fail-closed)."""


class UnknownOperatorError(SPDXSyntaxError):
    """Raised when a word other than AND, OR or WITH appears as an operator."""


@dataclass(frozen=True)
class License:
    """A simple license, optionally with a WITH exception and ``+`` suffix."""

    license_id: str
    exception: str | None = None
    or_later: bool = False


@dataclass(frozen=True)
class And:
    left: Node
    right: Node


@dataclass(frozen=True)
class Or:
    left: Node
    right: Node


Node = License | And | Or


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while True:
        pos = _SPACE_RE.match(text, pos).end()
        if pos >= len(text):
            return tokens
        ch = text[pos]
        if ch in "()+":
            tokens.append((ch, ch))
            pos += 1
            continue
        end = pos
        while end < len(text) and not text[end].isspace() and text[end] not in "()+":
            end += 1
        word = text[pos:end]
        pos = end
        if word in _OPERATORS:
            tokens.append(("OP", word))
        elif _ID_RE.fullmatch(word):
            tokens.append(("ID", word))
        else:
            raise SPDXSyntaxError(f"invalid token {word!r} in SPDX expression")


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> tuple[str, str]:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return ("END", "")

    def _next(self) -> tuple[str, str]:
        tok = self._peek()
        self._pos += 1
        return tok

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty SPDX expression")
        node = self._or()
        kind, value = self._peek()
        if kind == "ID":
            raise UnknownOperatorError(
                f"unknown operator {value!r} in SPDX expression {self._text!r}"
            )
        if kind != "END":
            raise SPDXSyntaxError(
                f"unexpected {value!r} in SPDX expression {self._text!r}"
            )
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek() == ("OP", "OR"):
            self._next()
            node = Or(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._primary()
        while self._peek() == ("OP", "AND"):
            self._next()
            node = And(node, self._primary())
        return node

    def _primary(self) -> Node:
        kind, value = self._peek()
        if kind == "(":
            self._next()
            node = self._or()
            if self._peek()[0] != ")":
                raise SPDXSyntaxError(f"missing ')' in SPDX expression {self._text!r}")
            self._next()
            return node
        if kind == "END":
            raise SPDXSyntaxError(f"unexpected end of SPDX expression {self._text!r}")
        if kind != "ID":
            raise SPDXSyntaxError(f"unexpected {value!r} in SPDX expression {self._text!r}")
        self._next()
        license_id = value
        or_later = False
        if self._peek()[0] == "+":
            self._next()
            or_later = True
        exception = None
        if self._peek() == ("OP", "WITH"):
            self._next()
            kind, value = self._peek()
            if kind != "ID":
                raise SPDXSyntaxError(
                    f"WITH must be followed by an exception identifier in {self._text!r}"
                )
            self._next()
            exception = value
        return License(license_id, exception, or_later)


def parse_spdx(expression: str) -> Node:
    """Parse an SPDX license expression into a tree of :data:`Node` values.

    Raises :class:`SPDXSyntaxError` (or :class:`UnknownOperatorError`) for
    anything malformed, including non-string input.
    """
    if not isinstance(expression, str):
        raise SPDXSyntaxError("SPDX expression must be a string")
    return _Parser(expression).parse()


def license_ids(node: Node) -> list[str]:
    """Return the license identifiers referenced by a parsed expression."""
    if isinstance(node, License):
        return [node.license_id]
    return license_ids(node.left) + license_ids(node.right)


def evaluate_expression(
    expression: str | Node, predicate: Callable[[str], bool]
) -> bool:
    """Return whether the expression holds when each license is judged by *predicate*.

    ``AND`` requires both sides, ``OR`` requires one side.  Accepts either
    expression text or an already parsed node.
    """
    node = parse_spdx(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return bool(predicate(node.license_id))
    if isinstance(node, And):
        return evaluate_expression(node.left, predicate) and evaluate_expression(
            node.right, predicate
        )
    return evaluate_expression(node.left, predicate) or evaluate_expression(
        node.right, predicate
    )


def is_copyleft(license_id: str) -> bool:
    """Return True when the license identifier belongs to a copyleft family."""
    lowered = license_id.lower()
    return any(lowered.startswith(prefix) for prefix in COPYLEFT_PREFIXES)


@dataclass(frozen=True)
class LicensePolicy:
    """Dependency license policy.

    - ``allow``: when not None, the expression must be satisfiable using only
      these license identifiers (allowlist).
    - ``deny``: the expression must be satisfiable without these identifiers
      (denylist).
    - ``review_copyleft``: when True, components that cannot be satisfied by a
      non-copyleft license are sent for review.

    Identifiers are compared case-insensitively.
    """

    allow: Iterable[str] | None = None
    deny: Iterable[str] = ()
    review_copyleft: bool = False


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str | None
    decision: str
    reason: str


def evaluate_component(component: Mapping, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component.  Malformed expressions raise :class:`SPDXSyntaxError`."""
    name = str(component.get("name", ""))
    version = component.get("version")
    expression = component.get("license")

    def decide(decision: str, reason: str) -> ComponentDecision:
        return ComponentDecision(name, version, expression, decision, reason)

    if expression is None or (isinstance(expression, str) and not expression.strip()):
        return decide(DENY, "no license declared")

    node = parse_spdx(expression)
    denied = {item.lower() for item in policy.deny}
    if not evaluate_expression(node, lambda lid: lid.lower() not in denied):
        return decide(DENY, f"license expression {expression!r} uses only denied licenses")

    if policy.allow is not None:
        allowed = {item.lower() for item in policy.allow}
        if not evaluate_expression(node, lambda lid: lid.lower() in allowed):
            return decide(DENY, f"license expression {expression!r} is not on the allowlist")

    if policy.review_copyleft and not evaluate_expression(
        node, lambda lid: not is_copyleft(lid)
    ):
        return decide(REVIEW, f"copyleft license {expression!r} requires review")

    return decide(ALLOW, f"license expression {expression!r} complies with policy")


def evaluate_inventory(
    components: Iterable[Mapping], policy: LicensePolicy
) -> list[ComponentDecision]:
    """Return one decision per component, in input order.

    A malformed license expression raises :class:`SPDXSyntaxError` rather than
    producing a decision, so the gate fails closed.
    """
    return [evaluate_component(component, policy) for component in components]


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """Return True only when every decision is ``"allow"``."""
    return all(decision.decision == ALLOW for decision in decisions)
