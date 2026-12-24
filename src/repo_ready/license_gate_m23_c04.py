"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license_id ("WITH" exception_id)? | "(" expression ")"

``AND`` binds tighter than ``OR``, parentheses override both, and ``WITH``
attaches an exception to a single license identifier.  Operators must be
upper case.  Any malformed input (unbalanced parentheses, a missing operand,
an unknown operator such as ``XOR`` or ``/``, an invalid identifier) raises
:class:`LicenseExpressionError`; the parser never guesses.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license identifier gets one of the
:data:`DECISIONS`:

- ``deny`` if it is on the denylist, or on no list at all (fail-closed);
- ``allow`` if it is on the allowlist;
- ``review`` if it is on the copyleft-review list, unless its ``WITH``
  exception is one of the policy's approved exceptions, which makes it
  ``allow``.

``OR`` takes the most favourable decision of its operands (the consumer may
pick that license) and ``AND`` the least favourable one (every license
applies).  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component whose license is
missing or malformed is denied.  The gate ``status`` is ``fail`` if any
component is denied, ``review`` if any needs review, and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "TermVerdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_KEYWORDS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"[()]|[^\s()]+")

_ID_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+"
    r"|[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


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


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen."""

    left: Node
    right: Node


Node = Union[License, And, Or]


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers and exceptions compare case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    approved_exceptions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowlist", "denylist", "copyleft_review", "approved_exceptions"):
            object.__setattr__(self, field, frozenset(item.casefold() for item in getattr(self, field)))

    @classmethod
    def from_lists(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
        approved_exceptions: Iterable[str] = (),
    ) -> LicensePolicy:
        """Build a policy from any iterables of identifiers."""
        return cls(
            allowlist=frozenset(allowlist),
            denylist=frozenset(denylist),
            copyleft_review=frozenset(copyleft_review),
            approved_exceptions=frozenset(approved_exceptions),
        )


@dataclass(frozen=True)
class TermVerdict:
    """The decision for one license term of an expression."""

    term: str
    decision: str
    reason: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    terms: tuple[TermVerdict, ...]
    error: str | None = None


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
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
            self._index += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._index += 1
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._next("a license identifier or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license identifier")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception identifier"), "exception identifier")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _KEYWORDS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, found {token!r}")
        if not _ID_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    tokens = _TOKEN_RE.findall(expression)
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return _Parser(tokens).parse()


def _term_verdict(term: License, policy: LicensePolicy) -> TermVerdict:
    key = term.identifier.casefold()
    if key in policy.denylist:
        return TermVerdict(str(term), "deny", "on denylist")
    if key in policy.allowlist:
        return TermVerdict(str(term), "allow", "on allowlist")
    if key in policy.copyleft_review:
        if term.exception is not None and term.exception.casefold() in policy.approved_exceptions:
            return TermVerdict(str(term), "allow", "copyleft with approved exception")
        return TermVerdict(str(term), "review", "copyleft requires review")
    return TermVerdict(str(term), "deny", "not on any list")


def _evaluate(node: Node, policy: LicensePolicy, verdicts: list[TermVerdict]) -> str:
    if isinstance(node, License):
        verdict = _term_verdict(node, policy)
        verdicts.append(verdict)
        return verdict.decision
    left = _evaluate(node.left, policy, verdicts)
    right = _evaluate(node.right, policy, verdicts)
    pick = min if isinstance(node, Or) else max
    return pick(left, right, key=_DECISION_RANK.__getitem__)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, tuple[TermVerdict, ...]]:
    """Return the decision for ``expression`` and the verdict of each of its terms."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    verdicts: list[TermVerdict] = []
    decision = _evaluate(node, policy, verdicts)
    return decision, tuple(verdicts)


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component against ``policy``."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = component.get("name", "")
        expression = component.get("license") or ""
        try:
            decision, terms = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            decisions.append(ComponentDecision(name, expression, "deny", (), str(error)))
            continue
        decisions.append(ComponentDecision(name, expression, decision, terms))
    return GateReport(tuple(decisions))
