"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser using this grammar
(lowest to highest precedence)::

    expression := and_expr ( OR and_expr )*
    and_expr   := with_expr ( AND with_expr )*
    with_expr  := primary ( WITH exception_id )?
    primary    := '(' expression ')' | license_id

Each license is decided first: ``deny`` if it is on the denylist or on no
list at all, ``review`` if it is on the review list, ``allow`` if it is on the
allowlist (the denylist wins when several lists name it).  The decisions are
then combined: OR keeps the best decision, AND keeps the worst.

A ``LICENSE WITH EXCEPTION`` pair is looked up as a whole first; if no list
names the whole, the license alone decides.

Malformed expressions raise :class:`SPDXExpressionError` (or its subclass
:class:`SPDXUnknownOperatorError`).  The gate converts those errors into a
``deny`` decision for the affected component and still judges the others.
Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

MAX_DEPTH = 64

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")


class SPDXExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


class SPDXUnknownOperatorError(SPDXExpressionError):
    """Raised when a word appears in operator position but is not AND/OR/WITH."""


@dataclass(frozen=True)
class License:
    license_id: str
    exception: str | None = None

    @property
    def whole(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    children: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    children: tuple["Node", ...]


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "(", ")"
    text: str


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(expression)
    while i < n:
        ch = expression[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("(", ch))
            i += 1
        elif ch == ")":
            tokens.append(_Token(")", ch))
            i += 1
        else:
            match = _ID_RE.match(expression, i)
            if match is None:
                raise SPDXExpressionError(
                    f"invalid character {ch!r} at position {i} in {expression!r}"
                )
            word = match.group(0)
            end = match.end()
            if end < n and not (expression[end].isspace() or expression[end] in "()"):
                raise SPDXExpressionError(
                    f"invalid character {expression[end]!r} at position {end} in {expression!r}"
                )
            upper = word.upper()
            if upper in _OPERATORS:
                tokens.append(_Token(upper, word))
            else:
                tokens.append(_Token("ID", word))
            i = end
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXExpressionError("empty license expression")
        node = self._expression_rule(depth=0)
        if self._pos != len(self._tokens):
            self._unexpected("end of expression")
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _unexpected(self, expected: str) -> None:
        token = self._peek()
        if token is None:
            raise SPDXExpressionError(
                f"unexpected end of expression {self._expression!r}, expected {expected}"
            )
        if token.kind == "ID" and self._pos > 0 and self._tokens[self._pos - 1].kind in ("ID", ")"):
            raise SPDXUnknownOperatorError(
                f"unknown operator {token.text!r} (or missing operator) in {self._expression!r}"
            )
        raise SPDXExpressionError(
            f"unexpected token {token.text!r} in {self._expression!r}, expected {expected}"
        )

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise SPDXExpressionError(
                f"license expression nested deeper than {MAX_DEPTH} levels"
            )

    def _expression_rule(self, depth: int) -> Node:
        self._check_depth(depth)
        children = [self._and_rule(depth)]
        while (token := self._peek()) is not None and token.kind == "OR":
            self._advance()
            children.append(self._and_rule(depth))
        return children[0] if len(children) == 1 else Or(tuple(children))

    def _and_rule(self, depth: int) -> Node:
        children = [self._with_rule(depth)]
        while (token := self._peek()) is not None and token.kind == "AND":
            self._advance()
            children.append(self._with_rule(depth))
        return children[0] if len(children) == 1 else And(tuple(children))

    def _with_rule(self, depth: int) -> Node:
        token = self._peek()
        if token is None or token.kind == ")":
            self._unexpected("license identifier or '('")
        if token.kind == "(":
            self._advance()
            node = self._expression_rule(depth + 1)
            closing = self._peek()
            if closing is None or closing.kind != ")":
                self._unexpected("')'")
            self._advance()
            return node
        if token.kind != "ID":
            self._unexpected("license identifier or '('")
        self._advance()
        exception: str | None = None
        follow = self._peek()
        if follow is not None and follow.kind == "WITH":
            self._advance()
            exc_token = self._peek()
            if exc_token is None or exc_token.kind != "ID":
                self._unexpected("exception identifier")
            self._advance()
            exception = exc_token.text
        return License(token.text, exception)


def parse(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXExpressionError` for malformed input and
    :class:`SPDXUnknownOperatorError` for unknown operator words.
    """
    if not isinstance(expression, str):
        raise SPDXExpressionError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def _normalize(identifier: str) -> str:
    return " ".join(identifier.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers.

    Entries may be plain license ids (``GPL-2.0-only``) or whole
    ``LICENSE WITH EXCEPTION`` pairs. Matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            allowed=frozenset(_normalize(item) for item in allowed),
            denied=frozenset(_normalize(item) for item in denied),
            review=frozenset(_normalize(item) for item in review),
        )

    def _list_decision(self, key: str) -> str | None:
        """Decision named by the lists for ``key``; denylist wins over the rest."""
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None

    def decide_license(self, lic: License) -> tuple[str, str]:
        """Return (decision, reason) for one license leaf.

        The whole ``ID WITH EXC`` pair is looked up first; if no list names it,
        the license id alone decides. Unlisted licenses are denied.
        """
        if lic.exception is not None:
            whole = _normalize(lic.whole)
            decision = self._list_decision(whole)
            if decision is not None:
                return decision, f"{lic.whole}: {_describe(decision, 'listed as a whole')}"
        base = _normalize(lic.license_id)
        decision = self._list_decision(base)
        if decision is None:
            return DENY, f"{lic.license_id}: not on any policy list"
        return decision, f"{lic.license_id}: {_describe(decision, 'policy list')}"


def _describe(decision: str, source: str) -> str:
    if decision == DENY:
        return f"denied by {source}"
    if decision == REVIEW:
        return f"copyleft review required ({source})"
    return f"allowed by {source}"


def _combine(node: Node, policy: LicensePolicy, reasons: list[str]) -> str:
    if isinstance(node, License):
        decision, reason = policy.decide_license(node)
        reasons.append(reason)
        return decision
    decisions = [_combine(child, policy, reasons) for child in node.children]
    if isinstance(node, Or):
        return min(decisions, key=_SEVERITY.__getitem__)
    return max(decisions, key=_SEVERITY.__getitem__)


@dataclass(frozen=True)
class ExpressionResult:
    expression: str
    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionResult:
    """Evaluate one SPDX expression. Raises on malformed expressions."""
    node = parse(expression)
    reasons: list[str] = []
    decision = _combine(node, policy, reasons)
    return ExpressionResult(expression, decision, tuple(reasons))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    decision: str
    reasons: tuple[str, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class PolicyReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (review and deny fail the gate)."""
        return all(d.passed for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def evaluate_component(name: str, license_expression: object, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component. Missing or malformed licenses are denied, never raised."""
    if not isinstance(license_expression, str) or not license_expression.strip():
        return ComponentDecision(name, None, DENY, ("missing license",))
    try:
        result = evaluate_expression(license_expression, policy)
    except SPDXExpressionError as exc:
        return ComponentDecision(name, license_expression, DENY, (f"malformed license: {exc}",))
    return ComponentDecision(name, license_expression, result.decision, result.reasons)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> PolicyReport:
    """Judge every component in an inventory of ``{"name", "license"}`` mappings."""
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(f"<component {index}>", None, DENY, ("malformed component",))
            )
            continue
        name = component.get("name")
        label = name if isinstance(name, str) and name else f"<component {index}>"
        decisions.append(evaluate_component(label, component.get("license"), policy))
    return PolicyReport(tuple(decisions))
