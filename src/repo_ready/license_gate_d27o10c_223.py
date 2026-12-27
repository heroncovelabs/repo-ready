"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators must be upper case; anything else in operator position (``and``,
``&``, ``/``, ``,``, a second bare identifier, ...) raises
:class:`LicenseExpressionError` instead of being guessed at.

:func:`evaluate_components` checks each component of an inventory against a
:class:`LicensePolicy` made of an allowlist, a denylist and a copyleft-review
list.  A single license term is ``deny`` when denylisted, ``review`` when it
needs copyleft review, ``allow`` when allowlisted and ``deny`` otherwise, so
unknown licenses fail closed.  A ``X WITH Y`` term is first looked up under
its full text, letting a policy allow e.g. a GPL linking exception while still
reviewing the bare GPL, and falls back to the base license.  ``OR`` lets the
consumer pick the most permissive option and ``AND`` imposes the most
restrictive one.  A missing or malformed expression is a ``deny`` decision.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "GateReport",
    "LicenseAnd",
    "LicenseExpressionError",
    "LicenseOr",
    "LicensePolicy",
    "LicenseTerm",
    "Verdict",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"^(?:DocumentRef-[A-Za-z0-9.-]+:)?[A-Za-z0-9.-]+\+?$")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class LicenseAnd:
    """All operands apply at once."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class LicenseOr:
    """The consumer may choose any one operand."""

    operands: tuple[Node, ...]


Node = Union[LicenseTerm, LicenseAnd, LicenseOr]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r}")
        token = match.group("paren") or match.group("word")
        if token is not None:
            tokens.append(token)
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression")
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else LicenseOr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else LicenseAnd(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._or_expr()
            if self._next() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._next()
        exception = self._identifier(self._next(), "exception identifier")
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}; operators must be upper case")
        if not _IDENTIFIER_RE.match(token):
            raise LicenseExpressionError(f"invalid {kind} {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    return _Parser(_tokenize(text)).parse()


def _normalize(ids: Iterable[str]) -> frozenset[str]:
    return frozenset(str(item).strip().casefold() for item in ids)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list, matched case-insensitively."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def _lookup(self, key: str) -> str | None:
        if key in self.deny:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allow:
            return ALLOW
        return None

    def decide(self, term: LicenseTerm) -> str:
        """Decide one license term; unlisted licenses are denied."""
        decision = self._lookup(str(term).casefold())
        if decision is None and term.exception is not None:
            decision = self._lookup(term.license_id.casefold())
        return DENY if decision is None else decision


@dataclass(frozen=True)
class Verdict:
    """Decision for an expression and the license terms that determined it."""

    decision: str
    licenses: tuple[str, ...]


def _evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, LicenseTerm):
        return Verdict(policy.decide(node), (str(node),))
    verdicts = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, LicenseOr):
        return min(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])
    licenses = tuple(
        license_
        for verdict in verdicts
        if verdict.decision == worst.decision
        for license_ in verdict.licenses
    )
    return Verdict(worst.decision, licenses)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """Worst decision across components (``allow`` for an empty inventory)."""
        return max(
            (item.decision for item in self.decisions),
            key=_SEVERITY.__getitem__,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


_REASONS = {
    ALLOW: "allowed by policy: {}",
    REVIEW: "copyleft review required: {}",
    DENY: "denied or not allowlisted: {}",
}


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, "missing license expression")
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, f"malformed expression: {error}")
    reason = _REASONS[verdict.decision].format(", ".join(verdict.licenses))
    return ComponentDecision(name, version, expression, verdict.decision, reason)


def evaluate_components(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) of an inventory."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
