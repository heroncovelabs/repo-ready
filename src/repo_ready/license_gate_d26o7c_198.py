"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser for the
grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := LICENSE_ID [ "WITH" EXCEPTION_ID ] | "(" expression ")"

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
upper case as the SPDX specification requires; anything else that is not a
valid license identifier (``XOR``, ``and``, ``&``, a dangling operator, an
unbalanced parenthesis, two adjacent identifiers, ...) raises
:class:`LicenseExpressionError` -- the parser never guesses.

:class:`LicensePolicy` sorts each license term into one of three decisions:

- ``deny`` when the term is on the denylist, or on no list at all (fail-closed);
- ``review`` when the term is on the copyleft-review list;
- ``allow`` when the term is on the allowlist.

A ``WITH`` term is first looked up as a whole (``"GPL-2.0-only WITH
Classpath-exception-2.0"``) and falls back to its license identifier, so a
policy can allow a copyleft license only together with a specific exception.
Lookups are case-insensitive.  ``OR`` lets the consumer pick the best option
and ``AND`` imposes the worst one, in the order ``allow > review > deny``.

:func:`evaluate_inventory` applies a policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A missing or malformed license
expression denies its component instead of aborting the gate.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Higher rank is better: OR keeps the maximum, AND keeps the minimum.
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_PARENS = frozenset({"(", ")"})
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+|[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally qualified by an exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """``left AND right``: every operand applies."""

    left: Node
    right: Node


@dataclass(frozen=True)
class Disjunction:
    """``left OR right``: the consumer may choose either operand."""

    left: Node
    right: Node


Node = LicenseTerm | Conjunction | Disjunction


def _tokenize(expression: str) -> list[str]:
    tokens = _TOKEN_RE.findall(expression)
    for token in tokens:
        if token in _OPERATORS or token in _PARENS:
            continue
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be written as {token.upper()!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid token {token!r}")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        trailing = self._peek()
        if trailing is not None:
            raise LicenseExpressionError(f"unexpected token {trailing!r}")
        return node

    def _expression(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._advance()
            node = Disjunction(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._advance()
            node = Conjunction(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expression()
            if self._advance() != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a license identifier")
            return node
        if token in _OPERATORS or token == ")":
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        if self._peek() != "WITH":
            return LicenseTerm(token)
        self._advance()
        exception = self._advance()
        if exception in _OPERATORS or exception in _PARENS:
            raise LicenseExpressionError(f"expected an exception identifier, got {exception!r}")
        return LicenseTerm(token, exception)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"expression must be a string, not {type(expression).__name__}")
    return _Parser(_tokenize(expression)).parse()


_LIST_NAMES = {DENY: "on the denylist", REVIEW: "copyleft, needs review", ALLOW: "on the allowlist"}


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    _lists: tuple[tuple[str, frozenset[str]], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Denylist wins over review, review over allow, when a term is listed twice.
        lists = (
            (DENY, frozenset(item.casefold() for item in self.denylist)),
            (REVIEW, frozenset(item.casefold() for item in self.copyleft_review)),
            (ALLOW, frozenset(item.casefold() for item in self.allowlist)),
        )
        object.__setattr__(self, "_lists", lists)

    def decide(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.license_id]
        for candidate in candidates:
            key = candidate.casefold()
            for decision, listed in self._lists:
                if key in listed:
                    return decision, f"{term}: {_LIST_NAMES[decision]}"
        return DENY, f"{term}: not on the allowlist"


def _evaluate(node: Node, decide: Callable[[LicenseTerm], tuple[str, str]]) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseTerm):
        decision, reason = decide(node)
        return decision, (reason,)
    left = _evaluate(node.left, decide)
    right = _evaluate(node.right, decide)
    if isinstance(node, Disjunction):
        # The consumer picks the better option; ties keep the left one.
        return left if _RANK[left[0]] >= _RANK[right[0]] else right
    if left[0] == right[0]:
        return left[0], left[1] + right[1]
    return left if _RANK[left[0]] < _RANK[right[0]] else right


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the ``(decision, reasons)`` of an expression under ``policy``.

    Raises :class:`LicenseExpressionError` when ``expression`` is malformed.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy.decide)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {item.decision for item in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, ("missing license expression",))
    try:
        decision, reasons = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, (f"malformed license expression: {error}",))
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) of an inventory."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
