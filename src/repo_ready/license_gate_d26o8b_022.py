"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Expressions are parsed with a small recursive-descent parser following the
SPDX precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``). Anything the parser does not understand raises
:class:`LicenseExpressionError`, and the inventory gate turns such failures
into a ``deny`` decision so malformed metadata can never slip through.

Only the Python standard library is used and no network access is performed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, NoReturn, Union

__all__ = [
    "AndExpression",
    "Component",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


class Decision(str, Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def severity(self) -> int:
        return _SEVERITY[self]


_SEVERITY = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.DENY: 2}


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
class AndExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _render_operand(node: Expression) -> str:
    return str(node) if isinstance(node, LicenseTerm) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH" or "ID"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    end = len(expression.rstrip())
    while pos < end:
        match = _TOKEN_RE.match(expression, pos)
        if match is None:
            offset = len(expression) - len(expression[pos:].lstrip())
            raise LicenseExpressionError(
                f"unexpected character {expression[offset]!r}", expression, offset
            )
        start = match.start("paren") if match.group("paren") else match.start("word")
        text = match.group("paren") or match.group("word")
        kind = text if text in ("(", ")") or text in _OPERATORS else "ID"
        tokens.append(_Token(kind, text, start))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX license expression grammar.

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary | license_id "WITH" exception_id
    primary    := "(" expression ")" | license_id
    """

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", self._expression, 0)
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == "ID":
                self._fail(f"unknown operator {token.text!r}", token)
            self._fail(f"unexpected {token.text!r}", token)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(
                "unexpected end of expression", self._expression, len(self._expression)
            )
        self._index += 1
        return token

    def _fail(self, message: str, token: _Token) -> NoReturn:
        raise LicenseExpressionError(message, self._expression, token.position)

    def _accept(self, kind: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind:
            self._index += 1
            return True
        return False

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._accept("AND"):
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._peek()
        if token is not None and token.kind == "(":
            return self._parse_primary()
        license_token = self._expect_id("license identifier")
        if not self._accept("WITH"):
            return LicenseTerm(license_token.text)
        exception_token = self._expect_id("exception identifier after WITH")
        if exception_token.text.endswith("+"):
            self._fail("exception identifier cannot use '+'", exception_token)
        return LicenseTerm(license_token.text, exception_token.text)

    def _parse_primary(self) -> Expression:
        self._advance()  # consume "("
        node = self._parse_or()
        token = self._advance()
        if token.kind != ")":
            self._fail(f"expected ')' but found {token.text!r}", token)
        following = self._peek()
        if following is not None and following.kind == "WITH":
            self._fail("WITH must follow a license identifier", following)
        return node

    def _expect_id(self, what: str) -> _Token:
        token = self._advance()
        if token.kind != "ID":
            self._fail(f"expected {what} but found {token.text!r}", token)
        return token


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into a tree of terms and operators."""
    return _Parser(expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX identifiers.

    Entries may be plain identifiers (``"MIT"``) or full exception terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``); matching is
    case-insensitive. Identifiers in none of the sets are denied (fail-closed).
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            entries = getattr(self, name)
            normalized = frozenset(" ".join(entry.split()).lower() for entry in entries)
            object.__setattr__(self, name, normalized)

    def classify(self, term: LicenseTerm) -> tuple[Decision, str]:
        """Return the decision and reason for a single license term.

        A listed ``license WITH exception`` combination takes precedence over the
        bare license; otherwise the exception falls back to the base license.
        """
        candidates = [str(term).lower()]
        if term.exception is not None:
            candidates.append(term.license_id.lower())
        for key in candidates:
            if key in self.deny:
                return Decision.DENY, f"{term} is denylisted"
            if key in self.copyleft_review:
                return Decision.REVIEW, f"{term} is copyleft and requires review"
            if key in self.allow:
                return Decision.ALLOW, f"{term} is allowlisted"
        return Decision.DENY, f"{term} is not in the allowlist"


@dataclass(frozen=True)
class _Evaluation:
    decision: Decision
    licenses: tuple[LicenseTerm, ...]
    reasons: tuple[str, ...]


def _evaluate(node: Expression, policy: LicensePolicy) -> _Evaluation:
    if isinstance(node, LicenseTerm):
        decision, reason = policy.classify(node)
        return _Evaluation(decision, (node,), (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, OrExpression):
        # The licensee may pick any alternative: choose the most permissive one.
        return min(results, key=lambda result: result.decision.severity)
    # Every conjunct applies, so the strictest one decides.
    worst = max(results, key=lambda result: result.decision.severity)
    return _Evaluation(
        worst.decision,
        tuple(term for result in results for term in result.licenses),
        tuple(reason for result in results for reason in result.reasons),
    )


def evaluate_expression(
    expression: str | Expression, policy: LicensePolicy
) -> tuple[Decision, tuple[LicenseTerm, ...], tuple[str, ...]]:
    """Evaluate an expression and return the decision, chosen terms and reasons.

    ``OR`` selects the most permissive alternative and ``AND`` requires every
    operand, so the result reflects the best licensing choice available.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    result = _evaluate(node, policy)
    return result.decision, result.licenses, result.reasons


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component."""

    component: Component
    decision: Decision
    selected_licenses: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def decision(self) -> Decision:
        """The strictest decision across all components (allow when empty)."""
        return max(
            (item.decision for item in self.decisions),
            key=lambda decision: decision.severity,
            default=Decision.ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.decision is Decision.ALLOW

    def by_decision(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision is decision)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one component; malformed expressions are denied, never skipped."""
    try:
        decision, terms, reasons = evaluate_expression(component.license_expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(component, Decision.DENY, (), (f"invalid license expression: {exc}",))
    return ComponentDecision(component, decision, tuple(str(term) for term in terms), reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component in an inventory against the policy."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
