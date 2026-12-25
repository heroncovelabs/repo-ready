"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser with the
SPDX precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``; parentheses group).  The grammar is::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

Operators are case-sensitive as required by the SPDX specification, while
license identifiers match case-insensitively.  Any malformed input (stray
characters, unbalanced parentheses, missing operands, unknown operators such as
``XOR`` or lower-case ``and``) raises :class:`LicenseExpressionError`; nothing
is guessed.

:func:`evaluate_expression` answers whether an expression can be satisfied by a
set of accepted licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list) to a
component inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  The gate is fail-closed: licenses
missing from every list, missing expressions and malformed expressions are all
denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "WithException",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from best to worst.
_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s+|\(|\)|[A-Za-z0-9.\-:]+\+?")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-:]+\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier; ``or_later`` marks a trailing ``+``."""

    identifier: str
    or_later: bool = False

    def __str__(self) -> str:
        return self.identifier + ("+" if self.or_later else "")


@dataclass(frozen=True)
class WithException:
    """A license combined with an SPDX exception (``license WITH exception``)."""

    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_group(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the licensee may choose any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_group(operand) for operand in self.operands)


Node = Union[License, WithException, And, Or]


def _group(node: Node) -> str:
    return f"({node})" if isinstance(node, (And, Or)) else str(node)


def _tokenize(expression: str) -> list[tuple[str, int]]:
    tokens: list[tuple[str, int]] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"invalid character {expression[position]!r}", expression, position
            )
        if not match.group().isspace():
            tokens.append((match.group(), position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", self._expression, 0)
        node = self._parse_or()
        if self._index < len(self._tokens):
            token, position = self._tokens[self._index]
            raise self._error(f"expected operator, got {token!r}", position)
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index][0]
        return None

    def _position(self) -> int:
        if self._index < len(self._tokens):
            return self._tokens[self._index][1]
        return len(self._expression)

    def _error(self, message: str, position: int) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, position)

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_primary()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_primary(self) -> Node:
        token = self._peek()
        if token == "(":
            self._index += 1
            node = self._parse_or()
            if self._peek() != ")":
                raise self._error("expected ')'", self._position())
            self._index += 1
            return node
        license = self._parse_license()
        if self._peek() == "WITH":
            self._index += 1
            exception = self._expect_identifier("exception identifier")
            if exception.endswith("+"):
                raise self._error("exception cannot use '+'", self._tokens[self._index - 1][1])
            return WithException(license, exception)
        return license

    def _parse_license(self) -> License:
        identifier = self._expect_identifier("license identifier")
        if identifier.endswith("+"):
            return License(identifier[:-1], or_later=True)
        return License(identifier)

    def _expect_identifier(self, what: str) -> str:
        token = self._peek()
        position = self._position()
        if token is None:
            raise self._error(f"expected {what}, got end of expression", position)
        if token in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
            raise self._error(f"expected {what}, got {token!r}", position)
        self._index += 1
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(expression).parse()


def _candidates(term: License | WithException) -> tuple[str, ...]:
    """Policy lookup keys for a term, most specific first."""
    if isinstance(term, WithException):
        return (str(term).casefold(), *_candidates(term.license))
    if term.or_later:
        return (str(term).casefold(), term.identifier.casefold())
    return (term.identifier.casefold(),)


def evaluate_expression(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``accepted`` licenses satisfy ``expression``.

    ``OR`` needs one satisfied operand and ``AND`` needs all of them.  A
    ``WITH`` term is satisfied when either the full ``license WITH exception``
    term or the bare license is accepted, since an exception only adds
    permissions.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {_normalize(item) for item in accepted}

    def satisfied(current: Node) -> bool:
        if isinstance(current, Or):
            return any(satisfied(operand) for operand in current.operands)
        if isinstance(current, And):
            return all(satisfied(operand) for operand in current.operands)
        return any(key in accepted_keys for key in _candidates(current))

    return satisfied(node)


def _normalize(identifier: str) -> str:
    return " ".join(identifier.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers.

    Entries may be bare identifiers (``MIT``), or-later identifiers
    (``GPL-2.0+``) or full exception terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).  A term is looked up from
    its most specific form to its bare license; at each form the denylist wins
    over the review list, which wins over the allowlist.  Entries are
    normalized (case and whitespace) into frozensets on construction.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            entries = frozenset(_normalize(item) for item in getattr(self, name))
            object.__setattr__(self, name, entries)

    def decide_term(self, term: License | WithException) -> tuple[str, str]:
        """Return ``(decision, note)`` for a single license term."""
        for key in _candidates(term):
            if key in self.deny:
                return DENY, f"{term} (denylisted)"
            if key in self.copyleft_review:
                return REVIEW, f"{term} (copyleft review)"
            if key in self.allow:
                return ALLOW, f"{term} (allowlisted)"
        return DENY, f"{term} (not allowlisted)"

    def decide(self, node: Node) -> tuple[str, tuple[str, ...]]:
        """Return the decision for an expression and the notes that drove it.

        ``OR`` takes the best operand (first on ties); ``AND`` takes the worst
        and reports every operand at that level.
        """
        if isinstance(node, Or):
            results = [self.decide(operand) for operand in node.operands]
            return min(results, key=lambda result: _DECISION_RANK[result[0]])
        if isinstance(node, And):
            results = [self.decide(operand) for operand in node.operands]
            worst = max((decision for decision, _ in results), key=_DECISION_RANK.__getitem__)
            notes = tuple(note for decision, group in results if decision == worst for note in group)
            return worst, notes
        decision, note = self.decide_term(node)
        return decision, (note,)


@dataclass(frozen=True)
class Component:
    """One inventory entry: a dependency and its declared SPDX expression."""

    name: str
    version: str = ""
    license: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component."""

    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every component is allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == REVIEW)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license.strip():
        return ComponentDecision(component, DENY, "no license declared")
    try:
        node = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, f"malformed license expression: {error}")
    decision, notes = policy.decide(node)
    return ComponentDecision(component, decision, "; ".join(notes))


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Apply ``policy`` to every component, in inventory order.

    Mappings are accepted with ``name``, ``version`` and ``license`` keys.
    """
    decisions = []
    for item in components:
        if isinstance(item, Mapping):
            item = Component(
                name=item.get("name", ""),
                version=item.get("version", ""),
                license=item.get("license", ""),
            )
        decisions.append(_decide_component(item, policy))
    return GateReport(tuple(decisions))
