"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``, ``WITH`` tighter than both)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | license ["WITH" exception]

Operators are case-sensitive, as the SPDX specification requires; license
identifiers match case-insensitively.  Any malformed input, including an
unknown operator such as ``XOR`` or a lowercase ``and``, raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`satisfies` evaluates an expression against a set of accepted
licenses.  :func:`evaluate_inventory` applies a :class:`LicensePolicy` to a
list of :class:`Component` objects and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` if it is on the denylist (the denylist wins over every other list);
- ``allow`` if it is on the allowlist;
- ``review`` if it is on the copyleft-review list;
- ``deny`` otherwise (unknown licenses fail closed).

A term ``X WITH Y`` is first looked up as the whole string, so a policy can
allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while still sending
plain ``GPL-2.0-only`` to review; otherwise the base license ``X`` decides.
``OR`` takes the most favourable decision of its operands, ``AND`` the least
favourable one.  A component whose expression does not parse is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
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
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand, And) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: at least one operand must be satisfied."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render(operand, Or) for operand in self.operands)


Expression = Union[License, And, Or]


def _render(operand: Expression, parent: type) -> str:
    if isinstance(operand, Or) and parent is And:
        return f"({operand})"
    return str(operand)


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
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), match.start("paren")))
        else:
            word = match.group("word")
            kind = "operator" if word in _OPERATORS else "word"
            tokens.append(_Token(kind, word, match.start("word")))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", 0)
        expression = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == "word":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
        return expression

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression", len(self._text))
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._accept_operator("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next("license or '('")
        if token.kind == "(":
            expression = self._or_expr()
            closing = self._next("')'")
            if closing.kind != ")":
                raise LicenseExpressionError(f"expected ')', got {closing.value!r}", closing.position)
            return expression
        if token.kind != "word":
            raise LicenseExpressionError(f"expected license, got {token.value!r}", token.position)
        if not _ID_RE.fullmatch(token.value):
            raise LicenseExpressionError(f"invalid license identifier {token.value!r}", token.position)
        if not self._accept_operator("WITH"):
            return License(token.value)
        exception = self._next("exception identifier")
        if exception.kind != "word" or not _EXCEPTION_RE.fullmatch(exception.value):
            raise LicenseExpressionError(
                f"invalid exception identifier {exception.value!r}", exception.position
            )
        return License(token.value, exception.value)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _fold(expression: Expression, decide: Callable[[License], str]) -> str:
    if isinstance(expression, License):
        return decide(expression)
    ranks = [_DECISION_RANK[_fold(operand, decide)] for operand in expression.operands]
    rank = min(ranks) if isinstance(expression, Or) else max(ranks)
    return DECISIONS[rank]


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied using only ``accepted`` licenses.

    An accepted entry may be a bare identifier or a full ``X WITH Y`` term.
    """
    accepted_keys = {entry.casefold() for entry in accepted}
    tree = parse_expression(expression) if isinstance(expression, str) else expression

    def decide(term: License) -> str:
        keys = {str(term).casefold(), term.identifier.casefold()}
        return "allow" if keys & accepted_keys else "deny"

    return _fold(tree, decide) == "allow"


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    _lookup: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lookup: dict[str, str] = {}
        # Later lists override earlier ones: the denylist wins over everything.
        for decision, entries in (
            ("review", self.copyleft_review),
            ("allow", self.allowlist),
            ("deny", self.denylist),
        ):
            for entry in entries:
                lookup[entry.casefold()] = decision
        object.__setattr__(self, "_lookup", lookup)

    def decide(self, term: License) -> str:
        """Return the decision for a single license term (unknown terms are denied)."""
        for key in (str(term), term.identifier):
            decision = self._lookup.get(key.casefold())
            if decision is not None:
                return decision
        return "deny"


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component, with a human-readable reason."""

    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((_DECISION_RANK[item.decision] for item in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        tree = parse_expression(component.license_expression)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", f"malformed license expression: {error}")
    decision = _fold(tree, policy.decide)
    reasons = {
        "allow": f"{tree} is permitted by the allowlist",
        "review": f"{tree} requires copyleft review",
        "deny": f"{tree} is denied or not covered by the allowlist",
    }
    return ComponentDecision(component, decision, reasons[decision])


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
