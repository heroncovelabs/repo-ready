"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators are upper-case keywords.  Anything else -- an unknown operator such
as ``XOR``, a stray character, unbalanced parentheses, a dangling operator or
an empty expression -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy` holding an allowlist, a denylist and a copyleft-review
list.  Each license term is ``deny``, ``review`` or ``allow``; a term found in
none of the lists is denied, so unlisted licenses fail closed.  A term with an
exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is first looked up
by its full text and then by its bare license id.  ``OR`` lets the consumer
pick the best operand and ``AND`` imposes the worst, in the order
``allow < review < deny``.  Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component with a missing or
malformed license expression is denied rather than skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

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
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.\-+:]+))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*\+?|DocumentRef-[A-Za-z0-9.\-]+:LicenseRef-[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """Conjunction: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


def _render_operand(operand: Expression) -> str:
    if isinstance(operand, LicenseTerm):
        return str(operand)
    return f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[:1]
            raise LicenseExpressionError(f"unexpected character {offending!r} in {text!r}")
        tokens.append(match.group(match.lastindex))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._parse_or()
            if self._advance() != ")":
                raise LicenseExpressionError(f"expected ')' in {self._text!r}")
            return expression
        license_id = self._expect_identifier(token, "license id")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        exception = self._expect_identifier(self._advance(), "exception id")
        return LicenseTerm(license_id, exception)

    def _expect_identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected {kind}, got {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class Verdict:
    """Policy outcome for an expression or term, with a human-readable reason."""

    decision: str
    reason: str


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX ids or full ``id WITH exception`` terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def lookup(self, key: str) -> Verdict | None:
        """Return the verdict for one listed key, or ``None`` if unlisted."""
        folded = key.casefold()
        if folded in self.deny:
            return Verdict(DENY, f"{key} is on the denylist")
        if folded in self.copyleft_review:
            return Verdict(REVIEW, f"{key} is copyleft and requires review")
        if folded in self.allow:
            return Verdict(ALLOW, f"{key} is on the allowlist")
        return None


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> Verdict:
    verdict = None
    if term.exception is not None:
        verdict = policy.lookup(str(term))
    if verdict is None:
        verdict = policy.lookup(term.license_id)
    if verdict is None:
        verdict = Verdict(DENY, f"{term} is not on any policy list")
    return verdict


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Score an expression: ``OR`` takes the best operand, ``AND`` the worst."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    choose = min if isinstance(expression, OrExpression) else max
    return choose(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only when all are allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst decision across components (``allow`` when empty)."""
        return max((d.decision for d in self.decisions), key=_SEVERITY.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, "no license expression declared")
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, f"malformed license expression: {error}")
    return ComponentDecision(name, version, expression, verdict.decision, verdict.reason)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate ``{"name", "version", "license"}`` records against ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
