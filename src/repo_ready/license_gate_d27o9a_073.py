"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
are matched case-sensitively; anything that is not a valid expression (an
unknown operator, an unbalanced parenthesis, a dangling operator, a stray
character, ...) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license resolves to one of the :data:`DECISIONS`:

- ``deny``: the license is denylisted or is not on any list (fail-closed);
- ``review``: the license is copyleft and needs a human review;
- ``allow``: the license is allowlisted.

A ``WITH`` term is first looked up with its exception (for instance
``GPL-2.0-only WITH Classpath-exception-2.0``), then by its bare license.
``OR`` picks the most permissive option and ``AND`` the most restrictive one.
A component with a missing or malformed expression is denied.  The gate passes
only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:+]+)|(?P<bad>\S))")
_LICENSE_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply at once."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = LicenseTerm | AndExpression | OrExpression


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.rstrip()):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def parse(self) -> Expression:
        expression = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _term(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._expression()
            closing = self._next("')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r}")
            return expression
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"expected a license, got {token!r}")
        if not _LICENSE_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        if self._peek() != "WITH":
            return LicenseTerm(token)
        self._pos += 1
        exception = self._next("an exception")
        if exception in _OPERATORS or not _EXCEPTION_RE.fullmatch(exception):
            raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
        return LicenseTerm(token, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return _Parser(tokens).parse()


def _fold(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively.

    An entry may name a bare license (``GPL-2.0-only``) or a license with its
    exception (``GPL-2.0-only WITH Classpath-exception-2.0``).  The denylist
    wins over the copyleft-review list, which wins over the allowlist.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _fold(getattr(self, name)))

    def decide(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term).casefold()]
        if term.exception is not None:
            candidates.append(term.license_id.casefold())
        for candidate in candidates:
            if candidate in self.denylist:
                return "deny", f"{term}: denylisted"
            if candidate in self.copyleft_review:
                return "review", f"{term}: copyleft, requires review"
            if candidate in self.allowlist:
                return "allow", f"{term}: allowlisted"
        return "deny", f"{term}: not covered by policy"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for a parsed expression under ``policy``."""
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return min(results, key=lambda result: _DECISION_RANK[result[0]])
    decision = max((result[0] for result in results), key=_DECISION_RANK.__getitem__)
    return decision, tuple(reason for result in results for reason in result[1])


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str | None
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component."""

    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if all are allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license or not component.license.strip():
        return ComponentDecision(component, "deny", ("missing license expression",))
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", (f"malformed license expression: {error}",))
    decision, reasons = evaluate_expression(expression, policy)
    return ComponentDecision(component, decision, reasons)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory against ``policy``.

    Mappings need ``name`` and ``license`` keys and may carry ``version``.
    """
    decisions = []
    for item in components:
        if isinstance(item, Mapping):
            item = Component(item["name"], item.get("license"), item.get("version", ""))
        decisions.append(_decide_component(item, policy))
    return GateReport(tuple(decisions))
