"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

``AND`` binds tighter than ``OR``, ``WITH`` only attaches an exception to a
single license, and operators are matched case-sensitively as the SPDX
specification requires.  Anything else -- an unbalanced parenthesis, a
dangling operator, an unknown operator such as ``XOR`` or ``and``, or a
character outside the SPDX identifier alphabet -- raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy`.  Each license term is ``deny`` when denylisted,
``review`` when it is a copyleft license that needs a human review, ``allow``
when allowlisted and ``deny`` otherwise (fail-closed).  A ``WITH`` exception
that the policy does not accept denies the term.  ``AND`` takes the strictest
decision of its operands and ``OR`` the most lenient one.  Components with a
missing or malformed expression are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

DECISIONS: tuple[str, ...] = ("allow", "review", "deny")
"""Possible decisions, from the most lenient to the strictest."""

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+|[A-Za-z0-9.-]+\+?"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Both operands apply."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen."""

    left: Node
    right: Node

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group('bad')!r} at position {match.start('bad')}"
            )
        token = match.group("paren") or match.group("word")
        if token is not None:
            tokens.append(token)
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
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._peek() == "AND":
            self._advance()
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._advance()
            return node
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        return License(identifier, self._identifier(self._advance(), "exception"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if _IDENTIFIER_RE.fullmatch(token) is None:
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError`."""
    tokens = _tokenize(expression)
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return _Parser(tokens).parse()


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """License policy; identifiers match case-insensitively.

    A list entry may be a bare license (``GPL-2.0-only``) or a license with
    its exception (``GPL-2.0-only WITH Classpath-exception-2.0``); the more
    specific entry wins.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    accepted_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "accepted_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))


def _decide_license(license_: License, policy: LicensePolicy) -> tuple[str, str]:
    full = str(license_).casefold()
    exception_ok = (
        license_.exception is None
        or license_.exception.casefold() in policy.accepted_exceptions
    )
    for key in (full, license_.identifier.casefold()):
        if key in policy.denylist:
            return "deny", f"{license_} is denylisted"
        if key in policy.copyleft_review:
            return "review", f"{license_} is copyleft and requires review"
        if key in policy.allowlist and (key == full or exception_ok):
            return "allow", f"{license_} is allowlisted"
    if not exception_ok:
        return "deny", f"exception {license_.exception} is not accepted"
    return "deny", f"{license_} is not allowlisted"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(node, License):
        return _decide_license(node, policy)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    left_rank, right_rank = DECISIONS.index(left[0]), DECISIONS.index(right[0])
    if isinstance(node, Or):
        return left if left_rank <= right_rank else right
    if left_rank == right_rank:
        return left[0], f"{left[1]}; {right[1]}"
    return left if left_rank > right_rank else right


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; missing or malformed expressions are denied."""
    try:
        decision, reason = evaluate_expression(parse_expression(component.license), policy)
    except LicenseExpressionError as error:
        decision, reason = "deny", f"malformed license expression: {error}"
    return ComponentDecision(
        name=component.name,
        version=component.version,
        expression=component.license,
        decision=decision,
        reason=reason,
    )


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory, keeping the input order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
