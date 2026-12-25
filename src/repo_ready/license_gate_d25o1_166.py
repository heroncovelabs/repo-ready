"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser following
the SPDX grammar::

    or-expression   := and-expression ("OR" and-expression)*
    and-expression  := term ("AND" term)*
    term            := "(" or-expression ")" | license-id ["WITH" exception-id]

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive, as the SPDX specification requires.  Anything
that does not match the grammar (unbalanced parentheses, dangling or unknown
operators such as ``XOR`` or lowercase ``and``, stray characters) raises
:class:`LicenseExpressionError`; the parser never guesses.

:func:`evaluate_expression` decides whether an expression is satisfiable by a
predicate over its license terms.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list) to a
component inventory and returns a :class:`PolicyReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (fail-closed: unlisted licenses are not accepted).

A term with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
first looked up by its full text, then by its bare license identifier, so a
policy can accept a specific exception without accepting the base license.
``OR`` picks the best option and ``AND`` the worst one.  A component whose
expression is malformed is denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "Operation",
    "PolicyReport",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Per-component decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+))\s*")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Operation:
    """A binary ``AND`` or ``OR`` node."""

    operator: str
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} {self.operator} {self.right})"


Expression = LicenseTerm | Operation


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    text = text.strip()
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at offset {position}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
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
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _parse_or(self) -> Expression:
        expression = self._parse_and()
        while self._peek() == "OR":
            self._next()
            expression = Operation("OR", expression, self._parse_and())
        return expression

    def _parse_and(self) -> Expression:
        expression = self._parse_term()
        while self._peek() == "AND":
            self._next()
            expression = Operation("AND", expression, self._parse_term())
        return expression

    def _parse_term(self) -> Expression:
        token = self._next()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        if token == "(":
            expression = self._parse_or()
            closing = self._next()
            if closing != ")":
                found = "end of expression" if closing is None else repr(closing)
                raise LicenseExpressionError(f"expected ')' but found {found}")
            return expression
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license identifier but found {token!r}")
        if self._peek() != "WITH":
            return LicenseTerm(token)
        self._next()
        exception = self._next()
        if exception is None or exception in _OPERATORS or exception in ("(", ")"):
            found = "end of expression" if exception is None else repr(exception)
            raise LicenseExpressionError(f"expected an exception identifier but found {found}")
        return LicenseTerm(token, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(
    expression: str | Expression, accepts: Callable[[LicenseTerm], bool]
) -> bool:
    """Return whether *expression* is satisfied when *accepts* says which terms are usable."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        return accepts(expression)
    left = evaluate_expression(expression.left, accepts)
    right = evaluate_expression(expression.right, accepts)
    return (left and right) if expression.operator == "AND" else (left or right)


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(item.split()).casefold() for item in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.identifier)
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.denylist:
                return "deny", f"{candidate} is on the denylist"
            if key in self.copyleft_review:
                return "review", f"{candidate} requires copyleft review"
            if key in self.allowlist:
                return "allow", f"{candidate} is on the allowlist"
        return "deny", f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PolicyReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max(
            (decision.decision for decision in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def _decide(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide_term(expression)
        return decision, (reason,)
    left = _decide(expression.left, policy)
    right = _decide(expression.right, policy)
    left_rank, right_rank = _DECISION_RANK[left[0]], _DECISION_RANK[right[0]]
    if left_rank == right_rank:
        return left[0], left[1] + right[1]
    if expression.operator == "OR":
        return left if left_rank < right_rank else right
    return left if left_rank > right_rank else right


def evaluate_inventory(components: Mapping[str, str], policy: LicensePolicy) -> PolicyReport:
    """Decide every component (name -> SPDX expression) of an inventory, sorted by name."""
    decisions = []
    for name in sorted(components):
        expression = components[name]
        try:
            decision, reasons = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"malformed license expression: {error}",)
        decisions.append(ComponentDecision(name, expression, decision, reasons))
    return PolicyReport(tuple(decisions))
