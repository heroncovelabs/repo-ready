"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]

Operators are case-sensitive, as the SPDX specification requires.  Anything
that does not match the grammar -- unbalanced parentheses, dangling
operators, stray characters or unknown operators such as ``XOR`` or a
lowercase ``and`` -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

1. ``deny`` if the license (or the exact ``"<license> WITH <exception>"``
   term) is on the denylist;
2. ``allow`` if it is on the allowlist, or if it is a copyleft-review license
   carrying an exception from ``allowed_exceptions``;
3. ``review`` if it is on the copyleft-review list;
4. ``deny`` otherwise: unlisted licenses fail closed.

``OR`` picks the most favourable option and ``AND`` the least favourable one.
A component whose expression is missing or malformed is denied.  The gate
passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Higher rank is more favourable; OR takes the max, AND takes the min.
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<other>\S))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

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
    kind: str  # "(", ")", "op" or "id"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        start = match.start(match.lastgroup)
        if match.lastgroup == "other":
            raise LicenseExpressionError(
                f"unexpected character {match.group('other')!r}", expression, start
            )
        if match.lastgroup == "paren":
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        else:
            word = match.group("word")
            kind = "op" if word in _OPERATORS else "id"
            tokens.append(_Token(kind, word, start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise self._error("empty expression", 0)
        result = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == ")":
                raise self._error("unbalanced ')'", token.position)
            if token.kind == "id":
                raise self._error(f"unknown operator {token.value!r}", token.position)
            raise self._error(f"unexpected {token.value!r}", token.position)
        return result

    def _error(self, message: str, position: int) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, position)

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise self._error(f"expected {expected} but expression ended", len(self._expression))
        self._index += 1
        return token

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
        token = self._next("a license or '('")
        if token.kind == "(":
            inner = self._parse_or()
            closing = self._next("')'")
            if closing.kind != ")":
                raise self._error(f"expected ')' but found {closing.value!r}", closing.position)
            return inner
        if token.kind != "id":
            raise self._error(f"expected a license but found {token.value!r}", token.position)
        if not _LICENSE_ID_RE.fullmatch(token.value):
            raise self._error(f"invalid license identifier {token.value!r}", token.position)
        exception = None
        if self._accept_operator("WITH"):
            exception_token = self._next("an exception identifier")
            if exception_token.kind != "id" or not _EXCEPTION_ID_RE.fullmatch(
                exception_token.value
            ):
                raise self._error(
                    f"invalid exception identifier {exception_token.value!r}",
                    exception_token.position,
                )
            exception = exception_token.value
        return LicenseTerm(token.value, exception)


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists used by the gate; identifiers match case-insensitively."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        license_key = term.license_id.casefold()
        term_key = str(term).casefold()
        if term_key in self.denylist or license_key in self.denylist:
            return DENY, f"{term} is denylisted"
        if term_key in self.allowlist or license_key in self.allowlist:
            return ALLOW, f"{term} is allowlisted"
        if license_key in self.copyleft_review:
            if term.exception is not None and term.exception.casefold() in self.allowed_exceptions:
                return ALLOW, f"{term} is copyleft with an approved exception"
            return REVIEW, f"{term} is copyleft and requires review"
        return DENY, f"{term} is not on the allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for a parsed expression and the reasons behind it."""
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide_term(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, OrExpression) else min
    decision = pick((result[0] for result in results), key=_RANK.__getitem__)
    reasons = tuple(reason for result in results for reason in result[1])
    return decision, reasons


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license_expression: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license_expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    expression = component.license_expression
    if expression is None or not expression.strip():
        decision, reasons = DENY, ("no license expression declared",)
    else:
        try:
            decision, reasons = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"malformed license expression: {error}",)
    return ComponentDecision(
        component.name, component.version, expression, decision, reasons
    )


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component against ``policy``; the gate fails closed."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
