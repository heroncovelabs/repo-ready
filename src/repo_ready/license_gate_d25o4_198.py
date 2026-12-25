"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | license ["WITH" exception]

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override the
precedence.  Operators are case-sensitive.  Anything else -- stray characters,
unbalanced parentheses, a missing operand or an unknown operator such as
``XOR`` or ``and`` -- raises :class:`LicenseExpressionError`.

:func:`satisfies` checks an expression against a set of accepted licenses and
:func:`evaluate_inventory` runs a component inventory through a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list), giving
one :class:`ComponentDecision` per component.  The gate fails closed: a
license on no list, a missing license or a malformed expression is denied.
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
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from best to worst.
_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"(?P<paren>[()])|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """At least one operand must be satisfied."""

    operands: tuple[Node, ...]


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "word"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        while position < len(expression) and expression[position].isspace():
            position += 1
        if position == len(expression):
            return tokens
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r}", position
            )
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), position))
        else:
            word = match.group("word")
            kind = "operator" if word in _OPERATORS else "word"
            tokens.append(_Token(kind, word, position))
        position = match.end()


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0
        self._end = len(expression)

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", 0)
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == "word":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression", self._end)
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_primary()]
        while self._accept_operator("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_primary(self) -> Node:
        token = self._next("a license or '('")
        if token.kind == "(":
            node = self._parse_or()
            closing = self._next("')'")
            if closing.kind != ")":
                if closing.kind == "word":
                    raise LicenseExpressionError(
                        f"unknown operator {closing.value!r}", closing.position
                    )
                raise LicenseExpressionError(f"expected ')', got {closing.value!r}", closing.position)
            return node
        if token.kind != "word":
            raise LicenseExpressionError(
                f"expected a license or '(', got {token.value!r}", token.position
            )
        exception = None
        if self._accept_operator("WITH"):
            exception_token = self._next("a license exception")
            if exception_token.kind != "word" or exception_token.value.endswith("+"):
                raise LicenseExpressionError(
                    f"invalid license exception {exception_token.value!r}",
                    exception_token.position,
                )
            exception = exception_token.value
        return License(token.value, exception)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license *expression* into a syntax tree.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    return _Parser(expression).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    """Case-fold identifiers and canonicalise ``X WITH Y`` spacing."""
    return frozenset(_key(str(parse_expression(entry))) for entry in entries)


def _key(text: str) -> str:
    return text.casefold()


def _term_keys(term: License) -> tuple[str, ...]:
    """Lookup keys for *term*, the exact ``X WITH Y`` form first."""
    if term.exception is None:
        return (_key(term.identifier),)
    return (_key(str(term)), _key(term.identifier))


def satisfies(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be satisfied with the *accepted* licenses.

    *accepted* holds license identifiers or ``X WITH Y`` terms.  An exception
    only grants extra permissions, so accepting ``X`` also accepts
    ``X WITH Y``.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = _normalize(accepted)

    def visit(current: Node) -> bool:
        if isinstance(current, License):
            return any(key in accepted_keys for key in _term_keys(current))
        if isinstance(current, And):
            return all(visit(operand) for operand in current.operands)
        return any(visit(operand) for operand in current.operands)

    return visit(node)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists of a dependency policy.

    Entries are license identifiers or ``X WITH Y`` terms, matched
    case-insensitively.  An exact ``X WITH Y`` entry takes precedence over an
    entry for the bare license; for the same key the denylist wins over the
    copyleft-review list, which wins over the allowlist.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license *term*."""
        for key in _term_keys(term):
            if key in self.denylist:
                return DENY, f"{term} is on the denylist"
            if key in self.copyleft_review:
                return REVIEW, f"{term} requires copyleft review"
            if key in self.allowlist:
                return ALLOW, f"{term} is on the allowlist"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if DENY in found:
            return "fail"
        if REVIEW in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for *node* and the reasons that determine it.

    ``OR`` takes the best operand, ``AND`` the worst one.
    """
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    outcomes = [_decide(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(outcomes, key=lambda outcome: _DECISION_RANK[outcome[0]])
    worst = max(outcomes, key=lambda outcome: _DECISION_RANK[outcome[0]])[0]
    reasons = tuple(
        reason for decision, outcome_reasons in outcomes if decision == worst for reason in outcome_reasons
    )
    return worst, reasons


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate each ``{"name": ..., "license": ...}`` component against *policy*."""
    decisions = []
    for component in components:
        name = component.get("name", "")
        expression = (component.get("license") or "").strip()
        if not expression:
            decision = ComponentDecision(name, expression, DENY, ("no license declared",))
        else:
            try:
                verdict, reasons = _decide(parse_expression(expression), policy)
            except LicenseExpressionError as error:
                verdict, reasons = DENY, (f"malformed license expression: {error}",)
            decision = ComponentDecision(name, expression, verdict, reasons)
        decisions.append(decision)
    return GateReport(tuple(decisions))
