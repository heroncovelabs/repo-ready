"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

Operators may be written in upper or lower case.  Anything else, such as an
unknown operator (``MIT XOR BSD-3-Clause``), an unbalanced parenthesis or a
stray character, raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` per
component.  Every license term gets a verdict:

- ``deny``: the term is on the denylist, or on no list at all (fail-closed);
- ``review``: the term is on the copyleft-review list;
- ``allow``: the term is on the allowlist.

A term ``X WITH E`` is looked up as the whole string first and then as ``X``.
``AND`` takes the strictest verdict of its operands, ``OR`` the most lenient.
A missing or malformed expression is denied.  Identifiers match
case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "VERDICTS",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

#: Verdicts ordered from most lenient to strictest.
VERDICTS: tuple[str, ...] = ("allow", "review", "deny")

_VERDICT_RANK: dict[str, int] = {verdict: rank for rank, verdict in enumerate(VERDICTS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)")
_IDENTIFIER_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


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
    """All operands must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """At least one operand must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


def _render_operand(expression: Expression) -> str:
    if isinstance(expression, LicenseTerm):
        return str(expression)
    return f"({expression})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "identifier"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            return tokens
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), position))
        else:
            word = match.group("word")
            # SPDX operators are either all upper case or all lower case.
            if word.upper() in _OPERATORS and word in (word.upper(), word.lower()):
                tokens.append(_Token("operator", word.upper(), position))
            else:
                tokens.append(_Token("identifier", word, position))
        position = match.end()


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == "identifier":
                raise LicenseExpressionError(
                    f"unknown or missing operator {token.value!r} at position {token.position}"
                )
            raise LicenseExpressionError(
                f"unexpected {token.value!r} at position {token.position}"
            )
        return expression

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while self._accept_operator("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        if token.kind == "(":
            self._index += 1
            expression = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise LicenseExpressionError(
                    f"missing ')' for '(' at position {token.position}"
                )
            self._index += 1
            return expression
        license_id = self._expect_identifier("license identifier")
        exception = None
        if self._accept_operator("WITH"):
            exception = self._expect_identifier("exception identifier")
        return LicenseTerm(license_id, exception)

    def _expect_identifier(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, got end of expression")
        if token.kind != "identifier":
            raise LicenseExpressionError(
                f"expected {what}, got {token.value!r} at position {token.position}"
            )
        if not _IDENTIFIER_RE.fullmatch(token.value):
            raise LicenseExpressionError(
                f"invalid {what} {token.value!r} at position {token.position}"
            )
        self._index += 1
        return token.value


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def evaluate(expression: Expression | str, is_acceptable: Callable[[LicenseTerm], bool]) -> bool:
    """Return whether ``expression`` is satisfied given a per-term predicate."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        return is_acceptable(expression)
    results = (evaluate(operand, is_acceptable) for operand in expression.operands)
    if isinstance(expression, AndExpression):
        return all(results)
    return any(results)


def _casefold_all(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX terms."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _casefold_all(self.allow))
        object.__setattr__(self, "deny", _casefold_all(self.deny))
        object.__setattr__(self, "copyleft_review", _casefold_all(self.copyleft_review))

    def classify(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(verdict, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.deny:
                return "deny", f"{term}: denylisted"
            if key in self.copyleft_review:
                return "review", f"{term}: requires copyleft review"
            if key in self.allow:
                return "allow", f"{term}: allowlisted"
        return "deny", f"{term}: not on allowlist"


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str | None
    version: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    """The policy verdict for one component and the reasons behind it."""

    component: Component
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        verdicts = {decision.verdict for decision in self.decisions}
        if "deny" in verdicts:
            return "fail"
        if "review" in verdicts:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.verdict == verdict)


def _judge(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(expression, LicenseTerm):
        verdict, reason = policy.classify(expression)
        return verdict, (reason,)
    results = [_judge(operand, policy) for operand in expression.operands]
    if isinstance(expression, AndExpression):
        verdict = max((v for v, _ in results), key=_VERDICT_RANK.__getitem__)
        reasons = tuple(reason for _, operand_reasons in results for reason in operand_reasons)
        return verdict, reasons
    return min(results, key=lambda result: _VERDICT_RANK[result[0]])


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; missing or malformed licenses are denied."""
    if not component.license or not component.license.strip():
        return ComponentDecision(component, "deny", ("no license declared",))
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", (f"invalid license expression: {error}",))
    verdict, reasons = _judge(expression, policy)
    return ComponentDecision(component, verdict, reasons)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str | None]], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component (a :class:`Component` or a mapping with
    ``name``, ``license`` and optional ``version`` keys) against ``policy``."""
    decisions = []
    for item in components:
        component = (
            item
            if isinstance(item, Component)
            else Component(str(item["name"]), item.get("license"), item.get("version"))
        )
        decisions.append(evaluate_component(component, policy))
    return GateReport(tuple(decisions))
