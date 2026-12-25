"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

.. code-block:: text

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := license_id | "(" expression ")"

``WITH`` binds tightest, then ``AND``, then ``OR``; parentheses override the
precedence.  Operators are the upper-case words ``AND``, ``OR`` and ``WITH``.
Anything else that does not parse -- an unknown operator such as ``XOR``,
``and`` or ``&``, unbalanced parentheses, a dangling operator -- raises
:class:`LicenseExpressionError`.  License identifiers match
case-insensitively.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Every license term gets one of the :data:`DECISIONS`:

- ``allow``: the term is on the allowlist;
- ``review``: the term is on the copyleft-review list;
- ``deny``: the term is on the denylist, or on no list at all (fail-closed).

A term written ``X WITH Y`` is looked up as a whole first, then by its license
``X``; the denylist wins over the allowlist and the review list.  ``AND``
takes the worst decision of its operands, ``OR`` the best one.  A component
whose expression is malformed or missing is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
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
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands are required."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_operand_str(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _operand_str(operand: Expression, parenthesize: type) -> str:
    text = str(operand)
    return f"({text})" if isinstance(operand, parenthesize) else text


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "identifier"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        match = _TOKEN_RE.match(text, position)
        if match is None or match.end() == position:
            break
        position = match.end()
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), match.start("paren")))
            continue
        word, start = match.group("word"), match.start("word")
        if word in _OPERATORS:
            tokens.append(_Token("operator", word, start))
        elif word.upper() in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {word!r} at position {start}; use {word.upper()!r}")
        elif _IDENTIFIER_RE.fullmatch(word):
            tokens.append(_Token("identifier", word, start))
        else:
            raise LicenseExpressionError(f"invalid token {word!r} at position {start}")
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        token = self._peek()
        if token is not None:
            if token.kind == "identifier":
                raise LicenseExpressionError(f"unknown operator {token.text!r} at position {token.position}")
            raise LicenseExpressionError(f"unexpected {token.text!r} at position {token.position}")
        return expression

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.text == operator:
            self._index += 1
            return True
        return False

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression; expected {expected}")
        self._index += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._accept_operator("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._with_expression()]
        while self._accept_operator("AND"):
            operands.append(self._with_expression())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expression(self) -> Expression:
        primary = self._primary()
        if not self._accept_operator("WITH"):
            return primary
        if not isinstance(primary, License):
            raise LicenseExpressionError("WITH must follow a single license identifier")
        token = self._next("an exception identifier")
        if token.kind != "identifier":
            raise LicenseExpressionError(f"expected an exception identifier at position {token.position}, got {token.text!r}")
        return License(primary.identifier, token.text)

    def _primary(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token.kind == "identifier":
            return License(token.text)
        if token.kind == "(":
            expression = self._expression()
            closing = self._next("')'")
            if closing.kind != ")":
                raise LicenseExpressionError(f"expected ')' at position {closing.position}, got {closing.text!r}")
            return expression
        raise LicenseExpressionError(f"expected a license identifier at position {token.position}, got {token.text!r}")


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _key(term: str) -> str:
    return " ".join(term.split()).casefold()


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be met using only the *accepted* terms.

    A ``WITH`` term is satisfied by the whole term or by its bare license.
    """
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {_key(term) for term in accepted}

    def check(node: Expression) -> bool:
        if isinstance(node, License):
            return _key(str(node)) in keys or _key(node.identifier) in keys
        if isinstance(node, And):
            return all(check(operand) for operand in node.operands)
        return any(check(operand) for operand in node.operands)

    return check(tree)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    _lists: tuple[tuple[str, frozenset[str]], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lists = (
            ("deny", frozenset(_key(term) for term in self.deny)),
            ("allow", frozenset(_key(term) for term in self.allow)),
            ("review", frozenset(_key(term) for term in self.copyleft_review)),
        )
        object.__setattr__(self, "_lists", lists)

    def decide(self, term: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.identifier]
        for candidate in candidates:
            for decision, keys in self._lists:
                if _key(candidate) in keys:
                    return decision, f"{candidate} is {_LIST_NAMES[decision]}"
        return "deny", f"{term} is not on the allowlist"


_LIST_NAMES = {"allow": "allowlisted", "deny": "denylisted", "review": "subject to copyleft review"}


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component, with the reasons behind it."""

    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == "deny")

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == "review")

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if self.denied:
            return "fail"
        return "review" if self.needs_review else "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _evaluate(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return decision, (reason,)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    return decision, tuple(reason for result in results for reason in result[1])


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; malformed or missing expressions are denied."""
    try:
        tree = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, "deny", (f"invalid license expression: {error}",))
    decision, reasons = _evaluate(tree, policy)
    return ComponentDecision(component, decision, reasons)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory, in input order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
