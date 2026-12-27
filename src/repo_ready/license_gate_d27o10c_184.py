"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser.  The
grammar, from loosest to tightest binding, is::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := term ("AND" term)*
    term     := "(" or_expr ")" | license ["WITH" exception]

Operators are case-sensitive, as in the SPDX specification.  Anything the
grammar does not accept (an unknown operator such as ``XOR`` or ``and``, a
stray parenthesis, an invalid character, an empty expression) raises
:class:`LicenseExpressionError`; nothing is silently guessed.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  An expression is expanded into its alternatives (``OR`` branches,
each a set of licenses that all apply).  Each license term is ``allow``,
``review`` (copyleft that needs a human look) or ``deny``; an alternative takes
its worst term, and the component takes its best alternative.  Licenses that
are on no list are denied, and so are components whose expression does not
parse: the gate fails closed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "Component",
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

# Lower rank is better; an alternative takes its highest rank, a component its lowest.
_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.+:\-]*)|(\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"

    def evaluate(self, predicate: Callable[[LicenseTerm], bool]) -> bool:
        return predicate(self)

    def alternatives(self) -> list[frozenset[LicenseTerm]]:
        return [frozenset({self})]


@dataclass(frozen=True)
class Conjunction:
    """``AND``: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)

    def evaluate(self, predicate: Callable[[LicenseTerm], bool]) -> bool:
        return all(operand.evaluate(predicate) for operand in self.operands)

    def alternatives(self) -> list[frozenset[LicenseTerm]]:
        combined: list[frozenset[LicenseTerm]] = [frozenset()]
        for operand in self.operands:
            combined = [left | right for left in combined for right in operand.alternatives()]
        return combined


@dataclass(frozen=True)
class Disjunction:
    """``OR``: any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)

    def evaluate(self, predicate: Callable[[LicenseTerm], bool]) -> bool:
        return any(operand.evaluate(predicate) for operand in self.operands)

    def alternatives(self) -> list[frozenset[LicenseTerm]]:
        return [option for operand in self.operands for option in operand.alternatives()]


Expression = Union[LicenseTerm, Conjunction, Disjunction]


def _wrap(node: Expression) -> str:
    return str(node) if isinstance(node, LicenseTerm) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group(4) is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group(4)!r} at position {match.start(4)}"
            )
        tokens.append(match.group(match.lastindex or 0))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_term()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._next()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        if token == "(":
            node = self._parse_or()
            if self._next() != ")":
                raise LicenseExpressionError("missing ')'")
            return node
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license identifier, got {token!r}")
        if self._peek() != "WITH":
            return LicenseTerm(token)
        self._next()
        exception = self._next()
        if exception is None or exception in ("(", ")") or exception in _OPERATORS:
            raise LicenseExpressionError(f"expected an exception identifier after WITH in {token!r}")
        return LicenseTerm(token, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(expression: str | Expression, allowed: Iterable[str]) -> bool:
    """Return whether *expression* can be satisfied using only *allowed* licenses.

    A term matches when its full ``"id WITH exception"`` form or its bare
    identifier is allowed; matching is case-insensitive.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    allowed_keys = {name.casefold() for name in allowed}
    return node.evaluate(
        lambda term: str(term).casefold() in allowed_keys or term.identifier.casefold() in allowed_keys
    )


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers.

    Entries are either bare identifiers (``"GPL-2.0-only"``) or full terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  A full-term entry wins
    over the bare identifier, so an exception can be allowed while its base
    license stays denied.
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, frozenset(entry.casefold() for entry in getattr(self, name)))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        for key in (str(term).casefold(), term.identifier.casefold()):
            if key in self.deny:
                return DENY, f"{term} is denylisted"
            if key in self.allow:
                return ALLOW, f"{term} is allowlisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term} is copyleft and needs review"
        return DENY, f"{term} is not on any policy list"


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    expression: str
    decision: str
    reason: str
    licenses: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def _decide(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        node = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component.name, str(component.license), DENY, f"malformed license expression: {error}")

    best: tuple[str, str, tuple[str, ...]] | None = None
    for option in node.alternatives():
        terms = sorted(option, key=str)
        verdicts = [policy.classify(term) for term in terms]
        decision, reason = max(verdicts, key=lambda verdict: _RANK[verdict[0]])
        if best is None or _RANK[decision] < _RANK[best[0]]:
            best = (decision, reason, tuple(str(term) for term in terms))
    assert best is not None  # every expression has at least one alternative
    decision, reason, licenses = best
    return ComponentDecision(component.name, component.license, decision, reason, licenses)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component against *policy*, preserving inventory order."""
    return GateReport(tuple(_decide(component, policy) for component in components))
