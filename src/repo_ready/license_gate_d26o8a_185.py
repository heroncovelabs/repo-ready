"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser with the
SPDX precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``; parentheses override both)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

Operators are case-sensitive and must be upper case.  Anything else -- an
unknown operator such as ``XOR``, a stray character, an unbalanced parenthesis
or a missing operand -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks a ``{component: expression}`` inventory
against a :class:`LicensePolicy`.  Each license term is classified as
``allow`` (allowlisted), ``review`` (copyleft that needs a human review) or
``deny`` (denylisted or not allowlisted at all).  ``AND`` takes the worst
decision of its operands and ``OR`` the best, so a dual-licensed component
passes when any of its options passes.  Expressions that do not parse are
denied (fail closed).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "LicenseExpressionError",
    "LicenseGateReport",
    "LicensePolicy",
    "LicenseTerm",
    "AndExpression",
    "OrExpression",
    "Expression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"(?P<space>\s+)|(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""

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
class AndExpression:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]


Expression = LicenseTerm | AndExpression | OrExpression


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "id"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r}", expression, position
            )
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), position))
        elif match.group("word"):
            word = match.group("word")
            tokens.append(_Token("operator" if word in _OPERATORS else "id", word, position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", self._expression, 0)
        result = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise self._error(f"unknown operator {token.value!r}", token)
            raise self._error(f"unexpected {token.value!r}", token)
        return result

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def _error(self, message: str, token: _Token | None) -> LicenseExpressionError:
        position = len(self._expression) if token is None else token.position
        return LicenseExpressionError(message, self._expression, position)

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._accept_operator("AND"):
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_with(self) -> Expression:
        token = self._peek()
        if token is None:
            raise self._error("expected license identifier or '('", token)
        if token.kind == "(":
            self._index += 1
            inner = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise self._error("expected ')'", closing)
            self._index += 1
            return inner
        if token.kind != "id":
            raise self._error(f"expected license identifier, got {token.value!r}", token)
        self._index += 1
        if not self._accept_operator("WITH"):
            return LicenseTerm(token.value)
        exception = self._peek()
        if exception is None or exception.kind != "id":
            raise self._error("expected exception identifier after 'WITH'", exception)
        self._index += 1
        return LicenseTerm(token.value, exception.value)


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def evaluate_expression(expression: Expression, decide: Callable[[LicenseTerm], str]) -> str:
    """Reduce *expression* to a decision; ``AND`` keeps the worst, ``OR`` the best."""
    if isinstance(expression, LicenseTerm):
        return decide(expression)
    decisions = [evaluate_expression(operand, decide) for operand in expression.operands]
    pick = max if isinstance(expression, AndExpression) else min
    return pick(decisions, key=_DECISION_RANK.__getitem__)


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX ids or ``"<id> WITH <exception>"`` terms.

    Matching is case-insensitive.  A term with an exception is first looked up
    as a whole, then by its bare license id.  The denylist wins over the
    copyleft-review list, which wins over the allowlist; terms on no list are
    denied.
    """

    allowlist: Iterable[str]
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = ()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(map(_normalize, getattr(self, name))))

    def decide(self, term: LicenseTerm) -> str:
        keys = [_normalize(str(term))]
        if term.exception is not None:
            keys.append(_normalize(term.license_id))
        for key in keys:
            if key in self.denylist:
                return "deny"
            if key in self.copyleft_review:
                return "review"
            if key in self.allowlist:
                return "allow"
        return "deny"


@dataclass(frozen=True)
class ComponentDecision:
    component: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class LicenseGateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``"fail"`` if any component is denied, ``"review"`` if any needs review, else ``"pass"``."""
        worst = max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _collect_terms(expression: Expression) -> list[LicenseTerm]:
    if isinstance(expression, LicenseTerm):
        return [expression]
    return [term for operand in expression.operands for term in _collect_terms(operand)]


def _evaluate_component(component: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(component, expression, "deny", f"invalid expression: {error}")
    decision = evaluate_expression(parsed, policy.decide)
    terms = ", ".join(f"{term}={policy.decide(term)}" for term in _collect_terms(parsed))
    return ComponentDecision(component, expression, decision, terms)


def evaluate_inventory(inventory: Mapping[str, str], policy: LicensePolicy) -> LicenseGateReport:
    """Decide every ``{component: SPDX expression}`` entry, sorted by component name."""
    return LicenseGateReport(
        tuple(_evaluate_component(name, inventory[name], policy) for name in sorted(inventory))
    )
