"""Evaluate SPDX license expressions and gate component inventories on policy.

A recursive-descent parser builds a small AST for SPDX expressions. Operator
precedence is WITH > AND > OR, and parentheses group sub-expressions. Anything
malformed fails closed with :class:`SPDXSyntaxError` or
:class:`SPDXUnknownOperatorError`. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "SPDXError",
    "SPDXSyntaxError",
    "SPDXUnknownOperatorError",
    "LicenseId",
    "AndNode",
    "OrNode",
    "Node",
    "parse_spdx",
    "license_ids",
    "satisfies",
    "Component",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "evaluate_component",
    "evaluate_inventory",
]


class SPDXError(ValueError):
    """Base error for SPDX expression problems."""


class SPDXSyntaxError(SPDXError):
    """The SPDX expression is malformed."""


class SPDXUnknownOperatorError(SPDXError):
    """The SPDX expression uses an operator that is not supported."""


@dataclass(frozen=True)
class LicenseId:
    """A simple license identifier, optionally ``WITH`` an exception id."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = Union[LicenseId, AndNode, OrNode]

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-+:]*))")
_OPERATORS = ("AND", "OR", "WITH")
_UNSUPPORTED_OPERATORS = frozenset({"NOT", "XOR", "NAND", "NOR"})


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "ID", "AND", "OR", "WITH"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    end = len(text.rstrip())
    while pos < end:
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SPDXSyntaxError(f"unexpected character {text[pos:].lstrip()[:1]!r} at position {pos}")
        start = match.start(match.lastindex)
        value = match.group(match.lastindex)
        if match.lastindex == 1:
            tokens.append(_Token("(", value, start))
        elif match.lastindex == 2:
            tokens.append(_Token(")", value, start))
        elif value in _OPERATORS:
            tokens.append(_Token(value, value, start))
        elif value.upper() in _OPERATORS or value.upper() in _UNSUPPORTED_OPERATORS:
            raise SPDXUnknownOperatorError(f"unknown or non-canonical operator {value!r} at position {start}")
        else:
            tokens.append(_Token("ID", value, start))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _take(self, kind: str, what: str) -> _Token:
        token = self._peek()
        if token is None or token.kind != kind:
            raise SPDXSyntaxError(f"expected {what} {self._describe(token)}")
        self._index += 1
        return token

    @staticmethod
    def _describe(token: _Token | None) -> str:
        if token is None:
            return "but reached end of expression"
        return f"but found {token.value!r} at position {token.pos}"

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._or()
        token = self._peek()
        if token is not None:
            raise SPDXSyntaxError(f"unexpected token {self._describe(token)}")
        return node

    def _or(self) -> Node:
        node = self._and()
        while self._peek() is not None and self._peek().kind == "OR":
            self._index += 1
            node = OrNode(node, self._and())
        return node

    def _and(self) -> Node:
        node = self._with()
        while self._peek() is not None and self._peek().kind == "AND":
            self._index += 1
            node = AndNode(node, self._with())
        return node

    def _with(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._or()
            self._take(")", "')'")
            following = self._peek()
            if following is not None and following.kind == "WITH":
                raise SPDXSyntaxError(f"WITH must follow a license identifier, not a parenthesis at position {following.pos}")
            return node
        license_token = self._take("ID", "a license identifier")
        if self._peek() is not None and self._peek().kind == "WITH":
            self._index += 1
            exception = self._take("ID", "an exception identifier")
            return LicenseId(license_token.value, exception.value)
        return LicenseId(license_token.value)


def parse_spdx(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`SPDXUnknownOperatorError` for unsupported operators.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError("license expression must be a string")
    return _Parser(text).parse()


def license_ids(node: Node) -> tuple[LicenseId, ...]:
    """Return every leaf license (with exception, if any) in source order."""
    if isinstance(node, LicenseId):
        return (node,)
    return license_ids(node.left) + license_ids(node.right)


def satisfies(node: Node, ok: Callable[[str], bool]) -> bool:
    """Return True if the expression can be satisfied with licenses where ``ok`` is True."""
    if isinstance(node, LicenseId):
        return ok(node.license_id)
    if isinstance(node, AndNode):
        return satisfies(node.left, ok) and satisfies(node.right, ok)
    return satisfies(node.left, ok) or satisfies(node.right, ok)


@dataclass(frozen=True)
class Component:
    name: str
    expression: str


@dataclass(frozen=True)
class LicensePolicy:
    """Policy settings. Each configured check must pass; unset checks are skipped.

    ``allow`` requires the expression to be satisfiable using only allowed ids.
    ``deny`` requires the expression to be satisfiable without denied ids.
    ``copyleft`` marks ids that need review: if the expression can be satisfied
    without any copyleft id it passes, otherwise the component needs review.
    Matching is case-insensitive.
    """

    allow: frozenset[str] | None = None
    deny: frozenset[str] | None = None
    copyleft: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.allow is None and self.deny is None and self.copyleft is None:
            raise ValueError("at least one of allow, deny or copyleft must be configured")
        for field_name in ("allow", "deny", "copyleft"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, frozenset(item.lower() for item in value))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    status: str  # "pass", "review" or "fail"
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.status == "pass" for decision in self.decisions)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component. Malformed expressions fail closed."""
    try:
        node = parse_spdx(component.expression)
    except SPDXError as exc:
        return ComponentDecision(component.name, component.expression, "fail", (f"malformed expression: {exc}",))

    reasons: list[str] = []
    status = "pass"
    if policy.allow is not None:
        if not satisfies(node, lambda lic: lic.lower() in policy.allow):
            status = "fail"
            reasons.append("license not in allowlist")
    if policy.deny is not None:
        if not satisfies(node, lambda lic: lic.lower() not in policy.deny):
            status = "fail"
            reasons.append("license is denylisted")
    if policy.copyleft is not None and status != "fail":
        if not satisfies(node, lambda lic: lic.lower() not in policy.copyleft):
            status = "review"
            reasons.append("copyleft license requires review")
    if status == "pass":
        reasons.append("policy satisfied")
    return ComponentDecision(component.name, component.expression, status, tuple(reasons))


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component and report whether the whole inventory passes."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
