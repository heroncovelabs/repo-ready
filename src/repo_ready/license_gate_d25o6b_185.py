"""Evaluate SPDX license expressions against a dependency license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license_id ["WITH" exception_id]

Operators are case-sensitive, as in the SPDX specification.  Anything the
grammar does not accept (an unknown operator such as ``XOR`` or ``and``, an
unbalanced parenthesis, a stray character, an empty expression, ...) raises
:class:`LicenseExpressionError`; nothing is ever guessed.

A :class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Each license term is classified as ``allow``, ``review`` or ``deny``:

- entries match case-insensitively; a ``X WITH Y`` term first looks for the
  full ``X WITH Y`` entry and then falls back to the bare ``X`` entry;
- when an entry appears in several lists, the denylist wins over the review
  list, which wins over the allowlist;
- a term on no list is denied (fail-closed).

``OR`` picks the best option and ``AND`` the worst operand.
:func:`evaluate_inventory` applies the policy to every :class:`Component`
and returns a :class:`GateReport` with one :class:`ComponentDecision` each;
a component whose license expression is malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "Component",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "Expression",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "LicenseVerdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

#: Bound on parenthesis nesting so hostile input cannot exhaust the stack.
_MAX_DEPTH = 64

_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)")


class LicenseExpressionError(ValueError):
    """Raised when a license expression is malformed."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """Operands joined by ``AND``: every license applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """Operands joined by ``OR``: any one license may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = LicenseTerm | Conjunction | Disjunction


def _render_operand(operand: Expression) -> str:
    if isinstance(operand, LicenseTerm):
        return str(operand)
    return f"({operand})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "word" or "end"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        while position < len(expression) and expression[position].isspace():
            position += 1
        if position == len(expression):
            break
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"invalid character {expression[position]!r}", expression, position
            )
        kind = match.group("paren") or "word"
        tokens.append(_Token(kind, match.group(), position))
        position = match.end()
    tokens.append(_Token("end", "", len(expression)))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0
        self._depth = 0

    def parse(self) -> Expression:
        if self._peek().kind == "end":
            raise self._error("empty license expression", self._peek())
        node = self._parse_or()
        self._expect_closing("end")
        return node

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while self._accept_operator("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._advance()
        if token.kind == "(":
            if self._depth >= _MAX_DEPTH:
                raise self._error("parentheses nested too deeply", token)
            self._depth += 1
            node = self._parse_or()
            self._expect_closing(")")
            self._depth -= 1
            return node
        if self._is_identifier(token):
            if not self._accept_operator("WITH"):
                return LicenseTerm(token.value)
            exception = self._advance()
            if not self._is_identifier(exception):
                raise self._error(
                    f"expected exception identifier after WITH, found {_describe(exception)}",
                    exception,
                )
            return LicenseTerm(token.value, exception.value)
        raise self._error(f"expected license identifier, found {_describe(token)}", token)

    def _expect_closing(self, kind: str) -> None:
        token = self._advance()
        if token.kind == kind:
            return
        if token.kind == "end":
            message = "missing closing parenthesis"
        elif token.value == "WITH":
            message = "WITH must directly follow a license identifier"
        elif token.kind == "word":
            message = f"unknown operator {token.value!r}"
        else:
            message = f"unexpected {token.value!r}"
        raise self._error(message, token)

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "word" and token.value == operator:
            self._index += 1
            return True
        return False

    @staticmethod
    def _is_identifier(token: _Token) -> bool:
        return token.kind == "word" and token.value not in _OPERATORS

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        if token.kind != "end":
            self._index += 1
        return token

    def _error(self, message: str, token: _Token) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, token.position)


def _describe(token: _Token) -> str:
    return "end of expression" if token.kind == "end" else repr(token.value)


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


@dataclass(frozen=True)
class LicenseVerdict:
    """The policy decision for an expression and the reasons behind it."""

    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review entries (license ids or ``X WITH Y``)."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = frozenset(entry.casefold() for entry in getattr(self, name))
            object.__setattr__(self, name, entries)

    def classify(self, term: LicenseTerm) -> LicenseVerdict:
        """Classify one license term; unlisted terms are denied."""
        candidates = (str(term), term.identifier) if term.exception else (term.identifier,)
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.denylist:
                return LicenseVerdict("deny", (f"{candidate} is on the denylist",))
            if key in self.copyleft_review:
                return LicenseVerdict("review", (f"{candidate} requires copyleft review",))
            if key in self.allowlist:
                return LicenseVerdict("allow", (f"{candidate} is on the allowlist",))
        return LicenseVerdict("deny", (f"{term} is not on the allowlist",))


def _evaluate(node: Expression, policy: LicensePolicy) -> LicenseVerdict:
    if isinstance(node, LicenseTerm):
        return policy.classify(node)
    verdicts = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Disjunction):
        return min(verdicts, key=lambda verdict: _DECISION_RANK[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _DECISION_RANK[verdict.decision]).decision
    reasons = tuple(
        reason for verdict in verdicts if verdict.decision == worst for reason in verdict.reasons
    )
    return LicenseVerdict(worst, reasons)


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> LicenseVerdict:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def with_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        """Return the component decisions equal to ``decision``."""
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component against ``policy``; malformed licenses are denied."""
    decisions = []
    for component in components:
        try:
            verdict = evaluate_expression(component.license, policy)
        except LicenseExpressionError as error:
            verdict = LicenseVerdict("deny", (f"invalid license expression: {error}",))
        decisions.append(ComponentDecision(component, verdict.decision, verdict.reasons))
    return GateReport(tuple(decisions))
