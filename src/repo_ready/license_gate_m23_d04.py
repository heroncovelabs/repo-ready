"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree of :class:`License`, :class:`And` and :class:`Or`
nodes using a recursive-descent parser over this grammar::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := term ("AND" term)*
    term     := "(" or_expr ")" | license_id ["WITH" exception_id]

so ``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
are accepted in all-uppercase or all-lowercase form.  Anything else (unknown
operators, stray characters, unbalanced parentheses, a dangling ``WITH``)
raises :class:`LicenseExpressionError`; the gate treats such components as
denied, so malformed input fails closed.

:func:`evaluate` folds a tree into one of the :data:`DECISIONS` given a
per-license classifier: ``OR`` takes the most favourable option and ``AND``
the least favourable one.  :class:`LicensePolicy` is such a classifier built
from an allowlist, a denylist and a copyleft-review list; licenses on none of
them are denied.  :func:`evaluate_inventory` applies a policy to every
:class:`Component` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "Verdict",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_GATE_STATUS: dict[str, str] = {"allow": "pass", "review": "review", "deny": "fail"}

_OPERATORS: dict[str, str] = {
    "AND": "AND",
    "and": "AND",
    "OR": "OR",
    "or": "OR",
    "WITH": "WITH",
    "with": "WITH",
}

_WORD_RE = re.compile(r"[()]|[^\s()]+")
_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""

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
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH", "ID" or "END"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens = []
    for match in _WORD_RE.finditer(text):
        word, position = match.group(), match.start()
        if word in ("(", ")"):
            kind = word
        elif word in _OPERATORS:
            kind = _OPERATORS[word]
        elif _ID_RE.fullmatch(word):
            kind = "ID"
        else:
            raise LicenseExpressionError(f"invalid token {word!r}", position)
        tokens.append(_Token(kind, word, position))
    tokens.append(_Token("END", "", len(text)))
    return tokens


def _describe(token: _Token) -> str:
    return "end of expression" if token.kind == "END" else repr(token.text)


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._peek()
        self._index += 1
        return token

    def parse(self) -> Expression:
        if self._peek().kind == "END":
            raise LicenseExpressionError("empty license expression", 0)
        expression = self._parse_or()
        token = self._peek()
        if token.kind != "END":
            raise LicenseExpressionError(f"unexpected {_describe(token)}", token.position)
        return expression

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek().kind == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_term()]
        while self._peek().kind == "AND":
            self._advance()
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._advance()
        if token.kind == "(":
            expression = self._parse_or()
            closing = self._advance()
            if closing.kind != ")":
                raise LicenseExpressionError(
                    f"expected ')' but found {_describe(closing)}", closing.position
                )
        elif token.kind == "ID":
            expression = self._parse_license(token)
        else:
            raise LicenseExpressionError(
                f"expected a license identifier but found {_describe(token)}", token.position
            )
        following = self._peek()
        if following.kind == "ID":
            raise LicenseExpressionError(f"unknown operator {following.text!r}", following.position)
        if following.kind == "WITH":
            raise LicenseExpressionError(
                "WITH must follow a single license identifier", following.position
            )
        return expression

    def _parse_license(self, token: _Token) -> License:
        if self._peek().kind != "WITH":
            return License(token.text)
        self._advance()
        exception = self._advance()
        if exception.kind != "ID":
            raise LicenseExpressionError(
                f"expected an exception identifier but found {_describe(exception)}",
                exception.position,
            )
        return License(token.text, exception.text)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class Verdict:
    """A decision from :data:`DECISIONS` with a human-readable reason."""

    decision: str
    reason: str


def evaluate(expression: Expression, classify: Callable[[License], Verdict]) -> Verdict:
    """Fold *expression* into a verdict using *classify* for each license.

    ``OR`` picks the most favourable operand (the first one on ties); ``AND``
    takes the least favourable decision and joins the reasons that caused it.
    """
    if isinstance(expression, License):
        return classify(expression)
    verdicts = [evaluate(operand, classify) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(verdicts, key=lambda verdict: _RANK[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _RANK[verdict.decision]).decision
    reasons = [verdict.reason for verdict in verdicts if verdict.decision == worst]
    return Verdict(worst, "; ".join(reasons))


def _normalize(key: str) -> str:
    return " ".join(key.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists matched case-insensitively.

    Entries are bare identifiers (``GPL-2.0-only``) or identifiers with an
    exception (``GPL-2.0-only WITH Classpath-exception-2.0``).  A license with
    an exception is first looked up with its exception, then by identifier.
    For each key the denylist wins over the copyleft-review list, which wins
    over the allowlist.  Licenses on no list are denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(map(_normalize, getattr(self, name))))

    def classify(self, license: License) -> Verdict:
        keys = [str(license)]
        if license.exception is not None:
            keys.append(license.identifier)
        for key in keys:
            normalized = _normalize(key)
            if normalized in self.denylist:
                return Verdict("deny", f"{license}: {key} is denylisted")
            if normalized in self.copyleft_review:
                return Verdict("review", f"{license}: {key} is copyleft and needs review")
            if normalized in self.allowlist:
                return Verdict("allow", f"{license}: {key} is allowlisted")
        return Verdict("deny", f"{license}: not in allowlist")


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``pass``, ``review`` or ``fail`` from the least favourable decision."""
        worst = max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")
        return _GATE_STATUS[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied."""
    try:
        expression = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", f"invalid license expression: {error}")
    verdict = evaluate(expression, policy.classify)
    return ComponentDecision(component, verdict.decision, verdict.reason)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component in inventory order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
