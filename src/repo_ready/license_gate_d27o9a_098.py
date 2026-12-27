"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser.  The
grammar, from loosest to tightest binding, is::

    or_expr  := and_expr ("OR" and_expr)*
    and_expr := primary ("AND" primary)*
    primary  := "(" or_expr ")" | license ["WITH" exception]

Operators are case-sensitive and must be upper case.  Anything else that does
not fit the grammar (an unknown operator such as ``XOR``, a stray character,
unbalanced parentheses, a dangling operator, an empty expression) raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license term is decided as ``allow``, ``review`` (copyleft licenses that
need a human look) or ``deny``; a term on no list is denied, so the gate fails
closed.  ``OR`` picks the most permissive alternative and ``AND`` the most
restrictive one.  A component whose expression cannot be parsed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*(?::[A-Za-z0-9][A-Za-z0-9.\-]*)?\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression; ``position`` is the offending offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license term, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "operator" or "identifier"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        position = match.end()
        if match.group("paren"):
            tokens.append(_Token("paren", match.group("paren"), match.start("paren")))
            continue
        word, start = match.group("word"), match.start("word")
        if word in _OPERATORS:
            tokens.append(_Token("operator", word, start))
        elif word.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {word!r} must be upper case", start)
        elif _IDENTIFIER_RE.fullmatch(word):
            tokens.append(_Token("identifier", word, start))
        else:
            raise LicenseExpressionError(f"invalid token {word!r}", start)
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == "identifier":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
        return expression

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept(self, kind: str, value: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind and token.value == value:
            self._index += 1
            return True
        return False

    def _expect_identifier(self, what: str) -> str:
        token = self._peek()
        if token is None or token.kind != "identifier":
            found = "end of expression" if token is None else repr(token.value)
            position = len(self._text) if token is None else token.position
            raise LicenseExpressionError(f"expected {what}, found {found}", position)
        self._index += 1
        return token.value

    def _or_expr(self) -> Expression:
        expression = self._and_expr()
        while self._accept("operator", "OR"):
            expression = Or(expression, self._and_expr())
        return expression

    def _and_expr(self) -> Expression:
        expression = self._primary()
        while self._accept("operator", "AND"):
            expression = And(expression, self._primary())
        return expression

    def _primary(self) -> Expression:
        token = self._peek()
        if token is not None and token.kind == "paren" and token.value == "(":
            self._index += 1
            expression = self._or_expr()
            if not self._accept("paren", ")"):
                closing = self._peek()
                position = len(self._text) if closing is None else closing.position
                raise LicenseExpressionError("expected ')'", position)
            return expression
        identifier = self._expect_identifier("license identifier")
        if self._accept("operator", "WITH"):
            return License(identifier, self._expect_identifier("exception identifier"))
        return License(identifier)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, not {type(text).__name__}", 0)
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries match case-insensitively.

    An entry may be a bare license (``GPL-2.0-only``) or a full term with an
    exception (``GPL-2.0-only WITH Classpath-exception-2.0``).  A full-term
    entry takes precedence over the bare license.  For the same key the
    denylist wins over the allowlist, which wins over the review list.
    """

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term), term.identifier] if term.exception else [term.identifier]
        for key in keys:
            folded = key.casefold()
            if folded in self.deny:
                return "deny", f"{key} is denylisted"
            if folded in self.allow:
                return "allow", f"{key} is allowlisted"
            if folded in self.copyleft_review:
                return "review", f"{key} requires copyleft review"
        return "deny", f"{term} is not allowlisted"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)``: ``OR`` takes the best branch, ``AND`` the worst."""
    if isinstance(expression, License):
        return policy.decide(expression)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    pick = min if isinstance(expression, Or) else max
    return pick(left, right, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class Component:
    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((_RANK[item.decision] for item in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _as_component(item: Component | Mapping[str, str]) -> Component:
    if isinstance(item, Component):
        return item
    return Component(
        name=str(item.get("name", "")),
        license=item.get("license", ""),
        version=str(item.get("version", "")),
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component; unparseable expressions are denied (fail-closed)."""
    decisions = []
    for component in map(_as_component, components):
        try:
            decision, reason = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            decision, reason = "deny", f"invalid SPDX expression: {error}"
        decisions.append(
            ComponentDecision(
                name=component.name,
                version=component.version,
                expression=str(component.license),
                decision=decision,
                reason=reason,
            )
        )
    return GateReport(tuple(decisions))
