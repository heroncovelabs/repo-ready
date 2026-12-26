"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := term ("AND" term)*
    term     := "(" or_expr ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators match
in all-upper or all-lower case.  Any malformed input -- an empty expression,
an invalid character, an unbalanced parenthesis, a dangling or unknown
operator such as ``XOR`` -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is looked up case-insensitively,
first in its ``"<license> WITH <exception>"`` form when the policy names that
form, otherwise by its bare license id, and receives one of the
:data:`DECISIONS`: ``deny`` when denylisted, ``review`` when listed for
copyleft review, ``allow`` when allowlisted and ``deny`` when the policy does
not know it at all (fail-closed).  ``OR`` lets the consumer pick the best
option and ``AND`` imposes the worst one.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component with a missing or
malformed license expression is denied.  The gate ``status`` is ``fail``
when any component is denied, ``review`` when any needs copyleft review and
``pass`` otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)
"""Decisions ordered from least to most restrictive."""

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?[A-Za-z0-9.-]+\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """Licenses that all apply (``AND``)."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Disjunction:
    """Licenses the consumer may choose between (``OR``)."""

    operands: tuple[Node, ...]


Node = Union[License, Conjunction, Disjunction]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


def _operator(token: str | None) -> str | None:
    if token is not None and token in _OPERATORS + tuple(op.lower() for op in _OPERATORS):
        return token.upper()
    return None


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._position = 0

    def _peek(self) -> str | None:
        if self._position < len(self._tokens):
            return self._tokens[self._position]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._position += 1
        return token

    def parse(self) -> Node:
        node = self._or_expr()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while _operator(self._peek()) == "OR":
            self._position += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._term()]
        while _operator(self._peek()) == "AND":
            self._position += 1
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _term(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._or_expr()
            token = self._next("')'")
            if token != ")":
                raise LicenseExpressionError(f"unknown operator {token!r}")
            return node
        identifier = self._identifier(token, "license")
        if _operator(self._peek()) != "WITH":
            return License(identifier)
        self._position += 1
        exception = self._identifier(self._next("an exception"), "exception")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"invalid exception {exception!r}")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or _operator(token) is not None:
            raise LicenseExpressionError(f"expected a {kind}, found {token!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a syntax tree."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    tokens = _tokenize(expression)
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return _Parser(tokens).parse()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of license terms.

    Entries are bare SPDX ids (``"MIT"``) or ``WITH`` forms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``) and match
    case-insensitively.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(_normalize(allow), _normalize(deny), _normalize(copyleft_review))

    def decide(self, term: License) -> str:
        """Return the decision for a single license term."""
        key = str(term).casefold()
        if key not in self.allow | self.deny | self.copyleft_review:
            key = term.identifier.casefold()
        if key in self.deny:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allow:
            return ALLOW
        return DENY


@dataclass(frozen=True)
class Verdict:
    """A decision and the license terms that determined it."""

    decision: str
    licenses: tuple[str, ...]


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Decide an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return Verdict(policy.decide(node), (str(node),))
    verdicts = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(verdicts, key=lambda verdict: _RANK[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _RANK[verdict.decision]).decision
    licenses = tuple(
        license for verdict in verdicts if verdict.decision == worst for license in verdict.licenses
    )
    return Verdict(worst, licenses)


_REASONS = {
    ALLOW: "allowed by policy",
    REVIEW: "requires copyleft review",
    DENY: "denied by policy or not allowlisted",
}


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        found = {decision.decision for decision in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component record with ``name``, ``version`` and ``license``."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, "missing license expression")
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, f"malformed expression: {error}")
    reason = f"{_REASONS[verdict.decision]}: {', '.join(verdict.licenses)}"
    return ComponentDecision(name, version, expression, verdict.decision, reason)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
