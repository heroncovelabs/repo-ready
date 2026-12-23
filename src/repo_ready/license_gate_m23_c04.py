"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR``, parentheses group, and ``WITH`` attaches
an exception to a single license identifier.  Anything that does not match the
grammar -- an empty expression, unbalanced parentheses, a dangling operator,
an unknown operator such as ``XOR`` or ``&`` -- raises
:class:`LicenseExpressionError`; malformed input is never guessed at.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory.  Every license term is classified as ``deny`` (on the denylist),
``review`` (on the copyleft-review list), ``allow`` (on the allowlist) or
``deny`` (not listed at all, failing closed).  A term carrying an exception is
first looked up as the full ``"<id> WITH <exception>"`` string, so a policy can
allow a specific exception, then by its license id.  ``OR`` lets the consumer
pick the least restrictive operand and ``AND`` imposes the most restrictive
one.  Components without a license or with a malformed expression are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+)|(?P<other>\S))")
_IDENTIFIER_RE = re.compile(r"^(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?$")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A license identifier, optionally qualified by a ``WITH`` exception."""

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


@dataclass(frozen=True)
class Disjunction:
    """Operands joined by ``OR``: the consumer may choose one license."""

    operands: tuple[Expression, ...]


Expression = Union[License, Conjunction, Disjunction]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "identifier"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:  # only trailing whitespace remains
            break
        start = match.start(match.lastgroup)
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        elif match.group("word"):
            word = match.group("word")
            if word in _OPERATORS:
                tokens.append(_Token("operator", word, start))
            elif _IDENTIFIER_RE.match(word):
                tokens.append(_Token("identifier", word, start))
            else:
                raise LicenseExpressionError(f"invalid license identifier {word!r}", start)
        else:
            raise LicenseExpressionError(
                f"unknown operator or character {match.group('other')!r}", start
            )
        pos = match.end()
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
            if token.kind == "identifier":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            if token.kind == ")":
                raise LicenseExpressionError("unbalanced ')'", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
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

    def _expect(self, kind: str, what: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, found end of expression", len(self._text))
        if token.kind != kind:
            raise LicenseExpressionError(f"expected {what}, found {token.value!r}", token.position)
        self._index += 1
        return token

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
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            expression = self._parse_or()
            self._expect(")", "')'")
            return expression
        identifier = self._expect("identifier", "a license identifier").value
        if not self._accept_operator("WITH"):
            return License(identifier)
        exception = self._expect("identifier", "an exception identifier after WITH").value
        return License(identifier, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, not {type(text).__name__}", 0)
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; matching is case-insensitive and unlisted terms are denied."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowlist", "denylist", "copyleft_review"):
            names = frozenset(name.casefold() for name in getattr(self, field))
            object.__setattr__(self, field, names)

    def classify(self, term: License) -> str:
        """Return the decision for a single license term."""
        keys = [str(term).casefold(), term.identifier.casefold()]
        for key in keys if term.exception is not None else keys[1:]:
            if key in self.denylist:
                return DENY
            if key in self.copyleft_review:
                return REVIEW
            if key in self.allowlist:
                return ALLOW
        return DENY


def evaluate_expression(
    expression: Expression, policy: LicensePolicy
) -> tuple[str, tuple[License, ...]]:
    """Return the decision for an expression and the terms that determine it."""
    if isinstance(expression, License):
        return policy.classify(expression), (expression,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Disjunction):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    terms = tuple(term for result in results if result[0] == decision for term in result[1])
    return decision, terms


@dataclass(frozen=True)
class ComponentDecision:
    """The policy verdict for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if every one is allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


_REASONS = {
    ALLOW: "allowed by policy",
    REVIEW: "copyleft license requires review",
    DENY: "denied or not on allowlist",
}


def _decide(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    raw = component.get("license")
    if not isinstance(raw, str) or not raw.strip():
        return ComponentDecision(name, version, "", DENY, "no license declared")
    try:
        expression = parse_expression(raw)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, raw, DENY, f"malformed expression: {error}")
    decision, terms = evaluate_expression(expression, policy)
    reason = f"{_REASONS[decision]}: {', '.join(str(term) for term in terms)}"
    return ComponentDecision(name, version, raw, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) against ``policy``."""
    return GateReport(tuple(_decide(component, policy) for component in components))
