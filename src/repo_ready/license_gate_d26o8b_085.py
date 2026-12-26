"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and-expr ( "OR" and-expr )*
    and-expr   := with-expr ( "AND" with-expr )*
    with-expr  := atom ( "WITH" exception-id )?
    atom       := license-id | "(" expression ")"

so ``AND`` binds tighter than ``OR``, parentheses group and ``WITH`` attaches
an exception to a single license identifier.  Operators are case-sensitive
upper case.  Anything else -- unbalanced parentheses, a dangling operator, an
unknown operator such as ``XOR`` or ``and``, or a character outside the SPDX
identifier alphabet -- raises :class:`LicenseExpressionError`; nothing is
guessed.

:func:`satisfies` evaluates an expression against a set of accepted licenses
(``OR`` needs one operand, ``AND`` needs all).  :func:`evaluate_inventory`
applies a :class:`LicensePolicy` to every component of an inventory.  Each
license term is decided in this order:

1. ``deny`` when the identifier, or the full ``"<id> WITH <exception>"`` term,
   is on the denylist;
2. ``allow`` when either is on the allowlist;
3. ``review`` when the identifier is on the copyleft-review list;
4. ``deny`` otherwise, because the license was never approved (fail closed).

Decisions are ranked ``allow < review < deny``: ``OR`` takes the best
operand and ``AND`` the worst.  A component with a missing or malformed
expression is denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:([()])|([^\s()]+))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for any SPDX expression that is not well formed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "word"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        paren, word = match.groups()
        start = match.start(1) if paren else match.start(2)
        if paren:
            tokens.append(_Token(paren, paren, start))
        elif word in _OPERATORS:
            tokens.append(_Token("operator", word, start))
        else:
            tokens.append(_Token("word", word, start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", 0)
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.kind == ")":
                raise LicenseExpressionError("unbalanced ')'", token.position)
            if token.kind == "operator":
                raise LicenseExpressionError(
                    f"unexpected operator {token.value!r}", token.position
                )
            raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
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

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of input", len(self._text))
        self._index += 1
        return token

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
        atom = self._parse_atom()
        token = self._peek()
        if token is None or token.kind != "operator" or token.value != "WITH":
            return atom
        if not isinstance(atom, LicenseTerm):
            raise LicenseExpressionError(
                "WITH must follow a single license identifier", token.position
            )
        self._index += 1
        exception = self._next("a license exception")
        if exception.kind != "word" or not _EXCEPTION_ID_RE.fullmatch(exception.value):
            raise LicenseExpressionError(
                f"invalid license exception {exception.value!r}", exception.position
            )
        return LicenseTerm(atom.identifier, exception.value)

    def _parse_atom(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token.kind == "(":
            expression = self._parse_or()
            closing = self._next("')'")
            if closing.kind != ")":
                raise LicenseExpressionError(
                    f"expected ')', got {closing.value!r}", closing.position
                )
            return expression
        if token.kind == "word":
            if token.value.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"unknown operator {token.value!r}", token.position
                )
            if not _LICENSE_ID_RE.fullmatch(token.value):
                raise LicenseExpressionError(
                    f"invalid license identifier {token.value!r}", token.position
                )
            return LicenseTerm(token.value)
        raise LicenseExpressionError(
            f"expected a license identifier, got {token.value!r}", token.position
        )


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string", 0)
    return _Parser(text).parse()


def _as_expression(expression: Expression | str) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def _term_keys(term: LicenseTerm) -> set[str]:
    return {term.identifier.casefold(), str(term).casefold()}


def satisfies(expression: Expression | str, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be complied with using only ``accepted`` licenses."""
    accepted_keys = {license_id.casefold() for license_id in accepted}

    def evaluate(node: Expression) -> bool:
        if isinstance(node, LicenseTerm):
            return bool(_term_keys(node) & accepted_keys)
        results = (evaluate(operand) for operand in node.operands)
        return any(results) if isinstance(node, OrExpression) else all(results)

    return evaluate(_as_expression(expression))


@dataclass(frozen=True)
class LicensePolicy:
    """License identifiers (or ``"<id> WITH <exception>"`` terms) per policy list.

    Entries are normalized to case-folded, single-spaced strings on creation.
    """

    allowlist: Iterable[str] = frozenset()
    denylist: Iterable[str] = frozenset()
    copyleft_review: Iterable[str] = frozenset()

    def __post_init__(self) -> None:
        for field_name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, field_name)
            normalized = frozenset(" ".join(entry.split()).casefold() for entry in entries)
            object.__setattr__(self, field_name, normalized)

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        keys = _term_keys(term)
        if keys & self.denylist:
            return DENY, f"{term}: denylisted"
        if keys & self.allowlist:
            return ALLOW, f"{term}: allowlisted"
        if term.identifier.casefold() in self.copyleft_review:
            return REVIEW, f"{term}: copyleft license requires review"
        return DENY, f"{term}: not on the allowlist"


def _decide(
    node: Expression, decide_term: Callable[[LicenseTerm], tuple[str, str]]
) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseTerm):
        decision, reason = decide_term(node)
        return decision, (reason,)
    outcomes = [_decide(operand, decide_term) for operand in node.operands]
    if isinstance(node, OrExpression):
        return min(outcomes, key=lambda outcome: _RANK[outcome[0]])
    worst = max(_RANK[decision] for decision, _ in outcomes)
    decision = next(decision for decision, _ in outcomes if _RANK[decision] == worst)
    reasons = tuple(
        reason for outcome_decision, outcome_reasons in outcomes
        if outcome_decision == decision for reason in outcome_reasons
    )
    return decision, reasons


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
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) of an inventory."""
    decisions = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        try:
            decision, reasons = _decide(parse_expression(expression), policy.decide_term)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(
            ComponentDecision(name, version, str(expression or ""), decision, reasons)
        )
    return GateReport(tuple(decisions))
