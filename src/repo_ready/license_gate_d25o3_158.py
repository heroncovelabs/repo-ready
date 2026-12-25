"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

``AND`` binds tighter than ``OR``, parentheses group, and ``WITH`` attaches
an exception to a single license.  Operators are case-sensitive; anything
else that is not a well-formed license identifier (lower-case ``and``,
``XOR``, ``&``, a dangling operator, unbalanced parentheses, ...) raises
:class:`LicenseExpressionError`, so a malformed expression is never treated
as acceptable.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as

- ``deny`` when it is on the denylist or on none of the lists (fail-closed),
- ``review`` when it is on the copyleft-review list,
- ``allow`` when it is on the allowlist,

where a ``LICENSE WITH EXCEPTION`` entry on a list takes precedence over the
bare license.  ``OR`` lets the consumer pick the most permissive option and
``AND`` imposes the most restrictive one.  A component with a missing or
malformed license expression is denied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least permissive.
DECISIONS = (ALLOW, REVIEW, DENY)

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """All operands apply (``AND``)."""

    operands: tuple["Expression", ...]


@dataclass(frozen=True)
class Disjunction:
    """Any one operand may be chosen (``OR``)."""

    operands: tuple["Expression", ...]


Expression = Union[LicenseTerm, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unknown operator or character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        token = match.group("paren") or match.group("word")
        if token.upper() in OPERATORS and token not in OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators must be AND, OR or WITH")
        tokens.append(token)
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        trailing = self._peek()
        if trailing is not None:
            if trailing == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {trailing!r}; expected AND, OR or WITH")
        return node

    def _expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing closing ')'")
            self._next()
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._next()
        exception = self._identifier(self._next(), "exception identifier")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def satisfies(expression: str | Expression, accepted: Callable[[LicenseTerm], bool]) -> bool:
    """Return whether *expression* can be complied with using only *accepted* terms."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, LicenseTerm):
        return accepted(node)
    if isinstance(node, Conjunction):
        return all(satisfies(operand, accepted) for operand in node.operands)
    return any(satisfies(operand, accepted) for operand in node.operands)


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers.

    Entries match case-insensitively and may be a bare license id or a
    ``LICENSE WITH EXCEPTION`` pair.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        candidates = [str(term), term.license_id] if term.exception else [term.license_id]
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.deny:
                return DENY, f"{candidate} is on the denylist"
            if key in self.copyleft_review:
                return REVIEW, f"{candidate} requires copyleft review"
            if key in self.allow:
                return ALLOW, f"{candidate} is on the allowlist"
        return DENY, f"{term} is not on the allowlist"

    def decide(self, node: Expression) -> tuple[str, tuple[str, ...]]:
        """Return the ``(decision, reasons)`` for a parsed expression."""
        if isinstance(node, LicenseTerm):
            decision, reason = self.decide_term(node)
            return decision, (reason,)
        results = [self.decide(operand) for operand in node.operands]
        ranks = [DECISIONS.index(decision) for decision, _ in results]
        if isinstance(node, Disjunction):
            return results[ranks.index(min(ranks))]
        worst = max(ranks)
        reasons = tuple(reason for rank, (_, found) in zip(ranks, results) if rank == worst for reason in found)
        return DECISIONS[worst], reasons


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str | None
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    def _with(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(REVIEW)

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        if self.denied:
            return DENY
        if self.needs_review:
            return REVIEW
        return ALLOW

    @property
    def passed(self) -> bool:
        """True only when every component is allowed without review."""
        return self.status == ALLOW


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component mapping with ``name``, optional ``version`` and ``license``."""
    name = str(component.get("name", "<unnamed>"))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, None, DENY, ("no license expression declared",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, (f"invalid SPDX expression: {error}",))
    decision, reasons = policy.decide(node)
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(components: Sequence[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against *policy*."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
