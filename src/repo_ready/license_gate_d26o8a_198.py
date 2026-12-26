"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``,
then ``OR``, and parentheses group.  Operators are case-sensitive; anything
that is not a well-formed expression -- an unknown operator such as ``XOR``
or lowercase ``and``, a stray character, unbalanced parentheses or a missing
operand -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` rates an expression against a
:class:`LicensePolicy`.  Each license term is ``deny`` when it is on the
denylist, ``review`` when it is on the copyleft-review list, ``allow`` when it
is on the allowlist and ``deny`` otherwise (fail-closed).  A term with an
exception is first looked up as ``"<license> WITH <exception>"`` and then as
the bare license, so a policy can allow e.g. a GPL linking exception while
still reviewing plain GPL.  ``OR`` lets the consumer pick the best operand and
``AND`` imposes the worst, using the order ``allow < review < deny``.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component with a missing or
malformed license expression is denied.  The gate ``status`` is ``fail`` when
any component is denied, ``review`` when any needs review and ``pass``
otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(
    r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)"
)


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
    """All operands apply."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """The consumer may choose any one operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


def _render_operand(expr: Expression) -> str:
    return str(expr) if isinstance(expr, LicenseTerm) else f"({expr})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"invalid character {text[pos]!r} at position {pos}"
            )
        token = match.group("paren") or match.group("word")
        if token:
            tokens.append(token)
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX expression grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := "(" or_expr ")" | license ["WITH" exception]
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expr = self._parse_or()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expr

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
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expr = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return expr
        license_id = self._expect_identifier(token, "license")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._pos += 1
        exception = self._expect_identifier(self._next("an exception"), "exception")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _expect_identifier(token: str, kind: str) -> str:
        if token in "()" or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _folded(ids: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(item.split()).casefold() for item in ids)


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``"<id> WITH <exception>"`` pairs) per list.

    Matching is case-insensitive.  The denylist wins over the copyleft-review
    list, which wins over the allowlist; unlisted licenses are denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _folded(self.allowlist))
        object.__setattr__(self, "denylist", _folded(self.denylist))
        object.__setattr__(self, "copyleft_review", _folded(self.copyleft_review))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return DENY, f"{term} matches denylist entry {key!r}"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allowlist:
                return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class Verdict:
    """Decision for an expression and the reasons of the terms behind it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate(expr: Expression, policy: LicensePolicy) -> Verdict:
    if isinstance(expr, LicenseTerm):
        decision, reason = policy.classify(expr)
        return Verdict(decision, (reason,))
    verdicts = [_evaluate(op, policy) for op in expr.operands]
    if isinstance(expr, OrExpression):
        return min(verdicts, key=lambda v: _RANK[v.decision])
    worst = max(_RANK[v.decision] for v in verdicts)
    decision = next(d for d, rank in _RANK.items() if rank == worst)
    reasons = tuple(r for v in verdicts if v.decision == decision for r in v.reasons)
    return Verdict(decision, reasons)


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> Verdict:
    """Rate an expression (text or parsed) against ``policy``."""
    expr = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(expr, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    components: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        decisions = {c.decision for c in self.components}
        if DENY in decisions:
            return "fail"
        if REVIEW in decisions:
            return REVIEW
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    raw = component.get("license")
    expression = raw if isinstance(raw, str) else ""
    if not expression.strip():
        return ComponentDecision(name, version, expression, DENY, ("no license declared",))
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed license expression: {exc}",)
        )
    return ComponentDecision(name, version, expression, verdict.decision, verdict.reasons)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) of an inventory."""
    return GateReport(tuple(_decide_component(c, policy) for c in components))
