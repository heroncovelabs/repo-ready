"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | simple ( "WITH" exception )?
    simple     := license-id [ "+" ] | LicenseRef-... | DocumentRef-...:LicenseRef-...

``AND`` binds tighter than ``OR`` and parentheses group.  Operators are the
upper-case words ``AND``, ``OR`` and ``WITH``; anything else in operator
position (``XOR``, lower-case ``and``, ``&``, ``,``...) is rejected.  Every
malformed expression raises :class:`LicenseExpressionError` -- the gate never
guesses what an unparseable expression meant.

:func:`evaluate_expression` answers whether an expression can be satisfied by
a set of accepted licenses: ``OR`` needs any operand, ``AND`` needs all.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy`.  Each license in an expression is classified as
``deny`` (denylist), ``allow`` (allowlist), ``review`` (copyleft-review list)
or, when it appears on no list, ``deny`` because it is not allowlisted.  A
``WITH`` term is first looked up as the whole ``"<id> WITH <exception>"``
string, so a policy can allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``
while denying plain ``GPL-2.0-only``; otherwise the bare license id is used.
Matching is case-insensitive.  ``OR`` picks the least restrictive operand and
``AND`` the most restrictive one, ordered ``allow < review < deny``.  A
component with a missing or malformed expression is denied (fail-closed).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateResult",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_LIST_NAMES = {ALLOW: "allowlisted", REVIEW: "copyleft review required", DENY: "denylisted"}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+|[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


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
class Conjunction:
    """Operands joined by ``AND``: all of them apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Disjunction:
    """Operands joined by ``OR``: the consumer may pick any of them."""

    operands: tuple[Expression, ...]


Expression = Union[License, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_term()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        if token == ")" or token in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        if self._peek() != "WITH":
            return License(token)
        self._pos += 1
        exception = self._next("an exception identifier")
        if exception in _OPERATORS or not _EXCEPTION_RE.fullmatch(exception):
            raise LicenseExpressionError(f"expected an exception identifier, got {exception!r}")
        return License(token, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied using only ``accepted`` licenses.

    A ``WITH`` term is satisfied by its full ``"<id> WITH <exception>"`` form or
    by its bare license id.  Matching is case-insensitive.
    """
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {name.casefold() for name in accepted}

    def satisfied(node: Expression) -> bool:
        if isinstance(node, License):
            return str(node).casefold() in accepted_keys or node.identifier.casefold() in accepted_keys
        if isinstance(node, Conjunction):
            return all(satisfied(operand) for operand in node.operands)
        return any(satisfied(operand) for operand in node.operands)

    return satisfied(tree)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license names."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    _lookup: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lookup: dict[str, str] = {}
        # Later lists win, so the denylist overrides the others.
        for decision, names in ((ALLOW, self.allow), (REVIEW, self.copyleft_review), (DENY, self.deny)):
            for name in names:
                lookup[name.casefold()] = decision
        object.__setattr__(self, "_lookup", lookup)

    def classify(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        for key in (str(license_), license_.identifier):
            decision = self._lookup.get(key.casefold())
            if decision is not None:
                return decision, f"{key}: {_LIST_NAMES[decision]}"
        return DENY, f"{license_}: not in allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str | None
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    outcomes = [_decide(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(outcomes, key=lambda outcome: _RANK[outcome[0]])
    worst = max(_RANK[decision] for decision, _ in outcomes)
    decision = next(d for d, _ in outcomes if _RANK[d] == worst)
    reasons = tuple(reason for d, rs in outcomes if d == decision for reason in rs)
    return decision, reasons


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if expression is None or (isinstance(expression, str) and not expression.strip()):
        return ComponentDecision(name, version, None, DENY, ("missing license expression",))
    try:
        tree = parse_expression(expression)  # type: ignore[arg-type]
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, str(expression), DENY, (f"malformed expression: {error}",))
    decision, reasons = _decide(tree, policy)
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(components: Sequence[Mapping[str, object]], policy: LicensePolicy) -> GateResult:
    """Decide every component (``name``, optional ``version``, ``license``) against ``policy``."""
    return GateResult(tuple(_decide_component(component, policy) for component in components))
