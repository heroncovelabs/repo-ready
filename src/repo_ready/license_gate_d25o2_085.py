"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tighter than ``AND``, which binds tighter than
``OR``)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := term ("AND" term)*
    term      := "(" or_expr ")" | license ["WITH" exception]

Operators are case-sensitive.  Anything else -- an empty expression, an
unbalanced parenthesis, a lowercase or unknown operator such as ``XOR``, or a
stray character -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` scores a tree against a :class:`LicensePolicy`.
Each license term is ``deny`` when denylisted, ``review`` when it needs
copyleft review, ``allow`` when allowlisted and ``deny`` otherwise, so
unknown licenses fail closed.  A ``WITH`` term is looked up as the full
``"<license> WITH <exception>"`` key first, then as the bare license.  ``OR``
takes the most permissive operand and ``AND`` the most restrictive.

:func:`evaluate_inventory` applies the policy to every component of a
dependency inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Malformed components and
unparseable expressions are denied rather than raised.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "FAIL",
    "PASS",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "OrExpression",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Per-license and per-component decisions.
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

#: Overall gate statuses.
PASS = "pass"
FAIL = "fail"
_STATUS = {ALLOW: PASS, REVIEW: REVIEW, DENY: FAIL}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\(|\)|(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")


class LicenseExpressionError(ValueError):
    """A malformed SPDX expression; ``position`` is the offending offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally ``WITH`` an exception."""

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


Expression = Union[License, AndExpression, OrExpression]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH", "ID" or "END"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(f"unexpected character {text[position]!r}", position)
        value = match.group()
        kind = value if value in _OPERATORS or value in ("(", ")") else "ID"
        tokens.append(_Token(kind, value, position))
        position = match.end()
    tokens.append(_Token("END", "", len(text)))
    return tokens


def _unexpected(token: _Token, expected: str) -> LicenseExpressionError:
    if token.kind == "ID":
        return LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
    if token.kind == "END":
        return LicenseExpressionError(
            f"unexpected end of expression, expected {expected}", token.position
        )
    return LicenseExpressionError(f"unexpected {token.text!r}, expected {expected}", token.position)


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        if token.kind != "END":
            self._index += 1
        return token

    def parse(self) -> Expression:
        expression = self._parse_or()
        token = self._peek()
        if token.kind != "END":
            raise _unexpected(token, "end of expression")
        return expression

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek().kind == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_term()]
        while self._peek().kind == "AND":
            self._advance()
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._advance()
        if token.kind == "(":
            expression = self._parse_or()
            closing = self._advance()
            if closing.kind != ")":
                raise _unexpected(closing, "')'")
            return expression
        if token.kind != "ID":
            raise _unexpected(token, "license identifier")
        if self._peek().kind != "WITH":
            return License(token.text)
        self._advance()
        exception = self._advance()
        if exception.kind != "ID":
            raise _unexpected(exception, "exception identifier")
        if exception.text.endswith("+"):
            raise LicenseExpressionError(
                f"exception {exception.text!r} cannot use '+'", exception.position
            )
        return License(token.text, exception.text)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise TypeError(f"expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def _normalize(key: str) -> str:
    return " ".join(key.split()).casefold()


def _normalize_set(name: str, entries: Iterable[str]) -> frozenset[str]:
    if isinstance(entries, str):
        raise TypeError(f"{name} must be a collection of strings, not a string")
    normalized = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings, got {type(entry).__name__}")
        normalized.add(_normalize(entry))
    return frozenset(normalized)


@dataclass(frozen=True)
class Verdict:
    """A decision plus the per-license reasons that determined it."""

    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class LicensePolicy:
    """License sets matched case-insensitively; entries may be ``"X WITH Y"``."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, _normalize_set(name, getattr(self, name)))

    def decide(self, license: License) -> Verdict:
        """Decide one license term, most specific key first; unlisted denies."""
        keys = [str(license)]
        if license.exception is not None:
            keys.append(license.identifier)
        for key in map(_normalize, keys):
            if key in self.deny:
                return Verdict(DENY, (f"{license} is denylisted",))
            if key in self.copyleft_review:
                return Verdict(REVIEW, (f"{license} requires copyleft review",))
            if key in self.allow:
                return Verdict(ALLOW, (f"{license} is allowlisted",))
        return Verdict(DENY, (f"{license} is not on the allowlist",))


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> Verdict:
    """Evaluate a parsed expression: ``OR`` picks the best, ``AND`` the worst."""
    if isinstance(expression, License):
        return policy.decide(expression)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return max(verdicts, key=lambda verdict: _RANK[verdict.decision])
    worst = min(verdicts, key=lambda verdict: _RANK[verdict.decision]).decision
    reasons = tuple(
        reason for verdict in verdicts if verdict.decision == worst for reason in verdict.reasons
    )
    return Verdict(worst, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall ``pass``/``review``/``fail`` status."""

    status: str
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return self.status == PASS


def _decide_component(index: int, component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(
            f"<component {index}>", "", DENY, ("component must be a mapping",)
        )
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        return ComponentDecision(
            f"<component {index}>", "", DENY, ("component name must be a non-empty string",)
        )
    expression = component.get("license")
    if not isinstance(expression, str):
        return ComponentDecision(name, "", DENY, ("license expression must be a string",))
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, DENY, (f"invalid license expression: {error}",))
    verdict = evaluate_expression(parsed, policy)
    return ComponentDecision(name, expression, verdict.decision, verdict.reasons)


def evaluate_inventory(components: list | tuple, policy: LicensePolicy) -> GateReport:
    """Gate an inventory of ``{"name": ..., "license": ...}`` mappings.

    The status is ``fail`` if any component is denied, ``review`` if any
    needs copyleft review, and ``pass`` otherwise (including when empty).
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    decisions = tuple(
        _decide_component(index, component, policy) for index, component in enumerate(components)
    )
    worst = min((decision.decision for decision in decisions), key=_RANK.__getitem__, default=ALLOW)
    return GateReport(_STATUS[worst], decisions)
