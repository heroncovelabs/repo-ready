"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar:

- ``WITH`` binds a license exception to a single license and binds tightest;
- ``AND`` binds tighter than ``OR``;
- parentheses group and may nest to any depth.

Operators are case-sensitive, as SPDX requires.  Anything else -- an empty
expression, unbalanced parentheses, a dangling operator, a lowercase or
unknown operator such as ``and``/``XOR``/``/``, or two licenses with no
operator between them -- raises :class:`LicenseExpressionError`.  The parser
never guesses: malformed input fails closed.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy` made of an allowlist, a denylist and a copyleft-review
list.  Each license is classified ``deny`` if denylisted, ``review`` if it is
on the copyleft-review list, ``allow`` if allowlisted and ``deny`` otherwise,
so a license nobody approved is never treated as safe.  A ``WITH`` term is
first matched as the full ``"<license> WITH <exception>"`` text, which lets a
policy approve e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while still
reviewing plain ``GPL-2.0-only``; otherwise the bare license is matched.
Matching is case-insensitive.  ``OR`` lets the consumer pick the best option
and ``AND`` imposes the worst one, ordered ``allow < review < deny``.

:func:`evaluate_inventory` applies the policy to a component inventory and
returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  A component with a missing or malformed license expression is
denied with the parse error as its reason.  The gate passes only when every
component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "ComponentDecision",
    "Conjunction",
    "Decision",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


class Verdict(str, Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _VERDICT_ORDER.index(self)


_VERDICT_ORDER = (Verdict.ALLOW, Verdict.REVIEW, Verdict.DENY)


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
class Conjunction:
    """``AND`` of two or more operands: all of them apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """``OR`` of two or more operands: any one of them may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Node = License | Conjunction | Disjunction


def _render_operand(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:([()])|([A-Za-z0-9.+:-]+)|(\S))")
_LICENSE_ID_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+|[A-Za-z0-9.-]+\+?"
)
_EXCEPTION_ID_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.-]+:)?AdditionRef-[A-Za-z0-9.-]+|[A-Za-z0-9.-]+"
)


@dataclass(frozen=True)
class _Token:
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        start = match.start(match.lastindex)
        if match.group(3) is not None:
            raise LicenseExpressionError(f"unexpected character {match.group(3)!r}", start)
        tokens.append(_Token(match.group(match.lastindex), start))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX license expression grammar.

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]
    """

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", 0)
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.text == ")":
                raise LicenseExpressionError("unbalanced ')'", token.position)
            raise LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _end_position(self) -> int:
        return len(self._expression)

    def _accept(self, text: str) -> bool:
        token = self._peek()
        if token is not None and token.text == text:
            self._index += 1
            return True
        return False

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_term()]
        while self._accept("AND"):
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_term(self) -> Node:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("expected a license, found end of expression", self._end_position())
        if self._accept("("):
            node = self._parse_or()
            if not self._accept(")"):
                closing = self._peek()
                position = closing.position if closing else self._end_position()
                raise LicenseExpressionError("expected ')'", position)
            return node
        identifier = self._expect_identifier("a license", _LICENSE_ID_RE)
        exception = None
        if self._accept("WITH"):
            exception = self._expect_identifier("a license exception", _EXCEPTION_ID_RE)
        return License(identifier, exception)

    def _expect_identifier(self, what: str, pattern: re.Pattern[str]) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, found end of expression", self._end_position())
        if token.text.upper() in _OPERATORS or token.text in ("(", ")"):
            raise LicenseExpressionError(f"expected {what}, found {token.text!r}", token.position)
        if not pattern.fullmatch(token.text):
            raise LicenseExpressionError(f"invalid identifier {token.text!r}", token.position)
        self._index += 1
        return token.text


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string", 0)
    return _Parser(expression).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class Decision:
    """Verdict for an expression and the license terms that determined it."""

    verdict: Verdict
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, license_: License) -> Decision:
        """Classify one license term; unlisted licenses are denied."""
        keys = [str(license_)]
        if license_.exception is not None:
            keys.append(license_.identifier)
        for key in keys:
            folded = key.casefold()
            if folded in self.denylist:
                return Decision(Verdict.DENY, (f"{key}: denylisted",))
            if folded in self.copyleft_review:
                return Decision(Verdict.REVIEW, (f"{key}: copyleft, requires review",))
            if folded in self.allowlist:
                return Decision(Verdict.ALLOW, (f"{key}: allowlisted",))
        return Decision(Verdict.DENY, (f"{license_}: not on allowlist",))


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Decision:
    """Evaluate an SPDX expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return policy.classify(node)
    decisions = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(decisions, key=lambda decision: decision.verdict.rank)
    worst = max((decision.verdict for decision in decisions), key=lambda verdict: verdict.rank)
    reasons = tuple(reason for decision in decisions if decision.verdict is worst for reason in decision.reasons)
    return Decision(worst, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one inventory component."""

    name: str
    version: str | None
    expression: str | None
    verdict: Verdict
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if all are allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.verdict is Verdict.ALLOW for decision in self.decisions)

    def by_verdict(self, verdict: Verdict) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.verdict is verdict)


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, None, Verdict.DENY, ("no license expression declared",))
    try:
        decision = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, Verdict.DENY, (f"malformed expression: {error}",))
    return ComponentDecision(name, version, expression, decision.verdict, decision.reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate each component (``name``, ``version``, ``license``) against ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
