"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Operators are matched case-sensitively, as the SPDX specification asks.  Any
malformed input -- an empty expression, unbalanced parentheses, a dangling
operator, an unexpected character or an unknown operator such as ``XOR`` or
``and`` -- raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`satisfies` checks an expression against a set of accepted licenses.
:func:`evaluate_components` runs a component inventory through a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

1. ``deny`` if the license or the full ``license WITH exception`` term is on
   the denylist;
2. ``allow`` if the full ``license WITH exception`` term is on the allowlist;
3. ``review`` if the license or the full term is on the copyleft-review list;
4. ``allow`` if the license is on the allowlist;
5. ``deny`` otherwise (fail-closed for unlisted licenses).

``AND`` takes the most restrictive decision of its operands and ``OR`` the
least restrictive one.  A component with a missing or malformed expression is
denied.  The gate passes only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_components",
    "parse_expression",
    "satisfies",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?)|(?P<other>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _wrap(node: Expression) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "id"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        start = match.start(match.lastgroup)
        if match.group("other") is not None:
            raise LicenseExpressionError(f"unexpected character {match.group('other')!r} at position {start}")
        if match.group("paren") is not None:
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        else:
            word = match.group("word")
            tokens.append(_Token("operator" if word in _OPERATORS else "id", word, start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(f"unexpected {token.text!r} at position {token.position}")
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _reject_unknown_operator(self) -> None:
        # An identifier directly after a complete operand sits where an operator belongs.
        token = self._peek()
        if token is not None and token.kind == "id":
            raise LicenseExpressionError(f"unknown operator {token.text!r} at position {token.position}")

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.text == operator:
            self._index += 1
            return True
        return False

    def _expect(self, kind: str, what: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what} at end of expression")
        if token.kind != kind:
            raise LicenseExpressionError(f"expected {what}, got {token.text!r} at position {token.position}")
        self._index += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._accept_operator("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._term()]
        while self._accept_operator("AND"):
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Expression:
        node = self._operand()
        self._reject_unknown_operator()
        return node

    def _operand(self) -> Expression:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._expression()
            self._expect(")", "')'")
            return node
        identifier = self._expect("id", "license identifier").text
        if self._accept_operator("WITH"):
            return License(identifier, self._expect("id", "license exception").text)
        return License(identifier)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError` if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be met using only *accepted* licenses.

    *accepted* holds license identifiers or full ``license WITH exception``
    terms, compared case-insensitively.  A ``WITH`` term is accepted when the
    full term or its bare license is accepted.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {item.casefold() for item in accepted}

    def check(current: Expression) -> bool:
        if isinstance(current, License):
            return str(current).casefold() in keys or current.identifier.casefold() in keys
        results = (check(operand) for operand in current.operands)
        return all(results) if isinstance(current, And) else any(results)

    return check(node)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of licenses.

    Entries are license identifiers or full ``license WITH exception`` terms
    and are compared case-insensitively.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowlist", frozenset(item.casefold() for item in allowlist))
        object.__setattr__(self, "denylist", frozenset(item.casefold() for item in denylist))
        object.__setattr__(self, "copyleft_review", frozenset(item.casefold() for item in copyleft_review))

    def decide_license(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        full = str(term).casefold()
        identifier = term.identifier.casefold()
        if full in self.denylist or identifier in self.denylist:
            return "deny", f"{term} is on the denylist"
        if term.exception is not None and full in self.allowlist:
            return "allow", f"{term} is on the allowlist"
        if full in self.copyleft_review or identifier in self.copyleft_review:
            return "review", f"{term} requires copyleft review"
        if identifier in self.allowlist:
            return "allow", f"{term} is on the allowlist"
        return "deny", f"{term} is not on the allowlist"

    def decide(self, node: Expression) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a parsed expression."""
        if isinstance(node, License):
            return self.decide_license(node)
        results = [self.decide(operand) for operand in node.operands]
        if isinstance(node, And):
            return max(results, key=lambda result: _RANK[result[0]])
        return min(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate result."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == "allow" for item in self.decisions)

    def counts(self) -> dict[str, int]:
        return {decision: sum(item.decision == decision for item in self.decisions) for decision in DECISIONS}

    def summary(self) -> str:
        counts = self.counts()
        status = "PASS" if self.passed else "FAIL"
        return f"{status}: " + ", ".join(f"{counts[decision]} {decision}" for decision in DECISIONS)


def evaluate_components(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component (a mapping with ``name``, ``license`` and optional ``version``)."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        expression = component.get("license")
        if not expression:
            decision, reason = "deny", "no license declared"
        else:
            try:
                decision, reason = policy.decide(parse_expression(expression))  # type: ignore[arg-type]
            except LicenseExpressionError as error:
                decision, reason = "deny", f"invalid license expression: {error}"
        decisions.append(ComponentDecision(name, version, str(expression or ""), decision, reason))
    return GateReport(tuple(decisions))
