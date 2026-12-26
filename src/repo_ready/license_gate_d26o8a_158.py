"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree with a recursive-descent parser:

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses override both.
Operators are case-sensitive, as the SPDX specification requires; anything
else in operator position (``XOR``, ``and``, ``&``...) raises
:class:`LicenseExpressionError`, as does any other malformed input.

:func:`evaluate_expression` applies a :class:`LicensePolicy` to an expression.
Each license term is decided as one of :data:`DECISIONS`:

- ``deny``: denylisted, or not on any list (fail-closed);
- ``review``: on the copyleft-review list;
- ``allow``: allowlisted.

The lists are checked in that order.  A term with an exception
(``GPL-2.0-only WITH Classpath-exception-2.0``) is first matched as a whole,
then by its base license.  ``AND`` takes the most restrictive decision of its
operands, ``OR`` the least restrictive one.  License identifiers match
case-insensitively.

:func:`evaluate_inventory` runs the gate over a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component with a missing or malformed expression is denied.
The gate passes when no component is denied; ``review`` decisions do not
block but are listed in :attr:`GateReport.review_required`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "AllOf",
    "AnyOf",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9.:+-]+")


class LicenseExpressionError(ValueError):
    """Raised for an empty, malformed or otherwise unparseable expression."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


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
class AllOf:
    """``AND``: every operand applies."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class AnyOf:
    """``OR``: any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = LicenseTerm | AllOf | AnyOf


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH" or "ID"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        space = _WHITESPACE_RE.match(expression, position)
        if space:
            position = space.end()
            continue
        char = expression[position]
        if char in "()":
            tokens.append(_Token(char, char, position))
            position += 1
            continue
        word = _WORD_RE.match(expression, position)
        if word is None:
            raise LicenseExpressionError(f"unexpected character {char!r}", expression, position)
        text = word.group()
        tokens.append(_Token(text if text in _OPERATORS else "ID", text, position))
        position = word.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", self._expression, 0)
        node = self._parse_or()
        if self._index < len(self._tokens):
            raise self._unexpected(self._tokens[self._index])
        return node

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else AnyOf(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_primary()]
        while self._accept("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AllOf(tuple(operands))

    def _parse_primary(self) -> Node:
        token = self._next()
        if token.kind == "(":
            node = self._parse_or()
            self._expect(")")
            return node
        if token.kind != "ID":
            raise self._unexpected(token)
        exception = self._expect("ID").text if self._accept("WITH") else None
        return LicenseTerm(token.text, exception)

    def _accept(self, kind: str) -> bool:
        if self._index < len(self._tokens) and self._tokens[self._index].kind == kind:
            self._index += 1
            return True
        return False

    def _expect(self, kind: str) -> _Token:
        token = self._next()
        if token.kind != kind:
            raise self._unexpected(token)
        return token

    def _next(self) -> _Token:
        if self._index >= len(self._tokens):
            raise LicenseExpressionError(
                "unexpected end of expression", self._expression, len(self._expression)
            )
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _unexpected(self, token: _Token) -> LicenseExpressionError:
        # Identifiers are only consumed where a license is expected, so one
        # left over sits where an operator belongs.
        if token.kind == "ID":
            message = f"unknown operator {token.text!r}"
        else:
            message = f"unexpected {token.text!r}"
        return LicenseExpressionError(message, self._expression, token.position)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX identifiers or ``"<id> WITH <exception>"``."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, name)
            object.__setattr__(self, name, frozenset(_normalize(entry) for entry in entries))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        candidates = [str(term), term.license_id] if term.exception else [term.license_id]
        for candidate in candidates:
            key = _normalize(candidate)
            if key in self.denylist:
                return "deny", f"{candidate} is denylisted"
            if key in self.copyleft_review:
                return "review", f"{candidate} requires copyleft review"
            if key in self.allowlist:
                return "allow", f"{candidate} is allowlisted"
        return "deny", f"{term} is not allowlisted"


@dataclass(frozen=True)
class Evaluation:
    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Decide an expression (string or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


def _evaluate(node: Node, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, LicenseTerm):
        decision, reason = policy.classify(node)
        return Evaluation(decision, (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, AnyOf):
        return min(results, key=lambda result: _RANK[result.decision])
    worst = max(results, key=lambda result: _RANK[result.decision]).decision
    reasons = tuple(
        reason for result in results if result.decision == worst for reason in result.reasons
    )
    return Evaluation(worst, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return not self.denied

    @property
    def denied(self) -> tuple[str, ...]:
        return tuple(d.name for d in self.decisions if d.decision == "deny")

    @property
    def review_required(self) -> tuple[str, ...]:
        return tuple(d.name for d in self.decisions if d.decision == "review")

    def summary(self) -> dict[str, int]:
        counts = dict.fromkeys(DECISIONS, 0)
        for d in self.decisions:
            counts[d.decision] += 1
        return counts


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str):
        return ComponentDecision(name, version, "", "deny", ("missing license expression",))
    try:
        evaluation = evaluate_expression(expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, expression, "deny", (f"malformed license expression: {exc}",)
        )
    return ComponentDecision(name, version, expression, evaluation.decision, evaluation.reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license`` keys) in order."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
