"""Evaluate SPDX license expressions and gate a dependency inventory on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over this
grammar (operators are case-sensitive, as in the SPDX specification)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary [ "WITH" exception_id ]
    primary    := license_id | "(" expression ")"

``AND`` binds tighter than ``OR`` and parentheses override both.  Anything
that does not match the grammar -- stray characters, unbalanced parentheses,
missing operands, lowercase or unknown operators such as ``XOR`` -- raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to every
component.  Each license term is *denied* when denylisted, needs *review*
when listed as copyleft, is *allowed* when allowlisted and is otherwise
denied as unlisted (fail-closed).  ``AND`` takes the strictest decision of its
operands, ``OR`` the most permissive one.  A ``WITH`` term is first looked up
by its full ``"<license> WITH <exception>"`` form, then by its base license.
Components whose expression is missing or malformed are denied.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "TermDecision",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions, from most to least permissive.
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-]+\+?)")


class LicenseExpressionError(ValueError):
    """Raised for any SPDX expression that does not match the grammar."""


@dataclass(frozen=True)
class License:
    """A license term, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = Union[License, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[position]!r} at position {position}"
            )
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), position))
        elif match.group("word"):
            word = match.group("word")
            if word in _OPERATORS:
                tokens.append(_Token("op", word, position))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"unknown operator {word!r} at position {position}; "
                    "SPDX operators are uppercase"
                )
            else:
                tokens.append(_Token("id", word, position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise LicenseExpressionError(
                    f"unknown operator {token.value!r} at position {token.position}"
                )
            raise LicenseExpressionError(
                f"unexpected {token.value!r} at position {token.position}"
            )
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of expression")
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept_operator("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        first = self._peek()
        node = self._primary()
        if not self._accept_operator("WITH"):
            return node
        if first is None or first.kind != "id":
            raise LicenseExpressionError("WITH must follow a single license identifier")
        token = self._next("an exception identifier")
        if token.kind != "id" or token.value.endswith("+"):
            raise LicenseExpressionError(
                f"expected an exception identifier at position {token.position}"
            )
        return License(node.identifier, token.value)

    def _primary(self) -> Node:
        token = self._next("a license identifier or '('")
        if token.kind == "id":
            return License(token.value)
        if token.kind == "(":
            node = self._expression()
            closing = self._next("')'")
            if closing.kind != ")":
                raise LicenseExpressionError(
                    f"expected ')' at position {closing.position}, got {closing.value!r}"
                )
            return node
        raise LicenseExpressionError(
            f"expected a license identifier or '(' at position {token.position}, "
            f"got {token.value!r}"
        )


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST, or raise."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License sets; lookups are case-insensitive.

    Precedence when a term appears in several sets: deny, then copyleft
    review, then allow.  Unlisted terms are denied.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            object.__setattr__(
                self, field, frozenset(name.casefold() for name in getattr(self, field))
            )

    def _classify(self, key: str) -> tuple[str, str] | None:
        folded = key.casefold()
        if folded in self.deny:
            return DENY, f"{key} is denylisted"
        if folded in self.copyleft_review:
            return REVIEW, f"{key} is copyleft and needs review"
        if folded in self.allow:
            return ALLOW, f"{key} is allowlisted"
        return None

    def decide(self, term: License) -> TermDecision:
        """Decide a single license term."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.identifier)
        for key in candidates:
            classified = self._classify(key)
            if classified is not None:
                decision, reason = classified
                return TermDecision(str(term), decision, reason)
        return TermDecision(str(term), DENY, f"{term} is not on the allowlist")


@dataclass(frozen=True)
class TermDecision:
    """The decision for one license term of an expression."""

    term: str
    decision: str
    reason: str


def evaluate_expression(
    expression: str | Node, policy: LicensePolicy
) -> tuple[str, tuple[TermDecision, ...]]:
    """Return the overall decision and the terms that determined it.

    For ``OR`` only the chosen (most permissive, first on ties) operand's
    terms are reported; for ``AND`` the terms of every operand are.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[str, tuple[TermDecision, ...]]:
    if isinstance(node, License):
        term = policy.decide(node)
        return term.decision, (term,)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _SEVERITY[result[0]])
    decision = max((result[0] for result in results), key=_SEVERITY.__getitem__)
    terms = tuple(term for result in results for term in result[1])
    return decision, terms


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reason: str
    terms: tuple[TermDecision, ...] = ()


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs it."""
        return max(
            (item.decision for item in self.decisions),
            key=_SEVERITY.__getitem__,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component in order."""
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple")
    return GateReport(tuple(_decide_component(item, policy) for item in components))


def _decide_component(component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision("", "", DENY, "component must be a mapping")
    name = str(component.get("name", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, "", DENY, "missing license expression")
    try:
        decision, terms = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, DENY, f"invalid expression: {error}")
    blocking = [term.reason for term in terms if term.decision != ALLOW]
    reason = "; ".join(blocking) if blocking else "all licenses allowed"
    return ComponentDecision(name, expression, decision, reason, terms)
