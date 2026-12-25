"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]

``AND`` binds tighter than ``OR``, ``WITH`` binds tightest, and parentheses
override both.  Operators are matched case-sensitively, as the SPDX
specification requires; license identifiers match case-insensitively.
Anything else (stray characters, unbalanced parentheses, missing operands or
unknown operators such as ``XOR`` or ``and``) raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component of a dependency inventory
against a :class:`LicensePolicy` (allowlist, denylist and copyleft-review
list).  Every license in an expression is decided on its own:

- ``deny`` if it is on the denylist or on none of the lists (fail-closed);
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist.

``license WITH exception`` is first looked up as the full term, so a policy
can allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while still
reviewing plain ``GPL-2.0-only``; otherwise the bare license decides.  ``OR``
takes the most permissive option and ``AND`` the most restrictive one.  A
missing or malformed expression denies the component.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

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
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:+]+)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally with a ``WITH`` exception."""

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

    def __str__(self) -> str:
        return " AND ".join(
            f"({operand})" if isinstance(operand, Or) else str(operand)
            for operand in self.operands
        )


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = License | And | Or


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "id"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        start = match.start(match.lastgroup)
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {start}"
            )
        if match.group("paren") is not None:
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        else:
            word = match.group("word")
            kind = "operator" if word in _OPERATORS else "id"
            tokens.append(_Token(kind, word, start))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise LicenseExpressionError(
                    f"unknown operator {token.text!r} at position {token.position}"
                )
            raise LicenseExpressionError(
                f"unexpected {token.text!r} at position {token.position}"
            )
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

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
            raise LicenseExpressionError(
                f"expected {what} but found {token.text!r} at position {token.position}"
            )
        self._index += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._accept_operator("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._primary()]
        while self._accept_operator("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._expression()
            self._expect(")", "')'")
            return node
        identifier = self._expect("id", "a license identifier").text
        if self._accept_operator("WITH"):
            exception = self._expect("id", "an exception identifier").text
            return License(identifier, exception)
        return License(identifier)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def _normalize(terms: Iterable[str]) -> frozenset[str]:
    normalized = set()
    for term in terms:
        node = parse_expression(term)
        if not isinstance(node, License):
            raise LicenseExpressionError(f"policy entry {term!r} must be a single license term")
        normalized.add(str(node).casefold())
    return frozenset(normalized)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Entries are license identifiers or ``license WITH exception`` terms and
    match case-insensitively.  The denylist wins over the review list, which
    wins over the allowlist.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        return cls(_normalize(allow), _normalize(deny), _normalize(copyleft_review))

    def decide(self, term: str) -> tuple[str, str] | None:
        """Return ``(decision, reason)`` for a listed term, else ``None``."""
        key = term.casefold()
        if key in self.deny:
            return DENY, f"{term}: on denylist"
        if key in self.copyleft_review:
            return REVIEW, f"{term}: requires copyleft review"
        if key in self.allow:
            return ALLOW, f"{term}: allowed"
        return None


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        outcome = policy.decide(str(node))
        if outcome is None and node.exception is not None:
            outcome = policy.decide(node.identifier)
        if outcome is None:
            return DENY, (f"{node}: not on allowlist",)
        decision, reason = outcome
        return decision, (reason,)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _DECISION_RANK[result[0]])
    decision = max((result[0] for result in results), key=_DECISION_RANK.__getitem__)
    return decision, tuple(reason for result in results for reason in result[1])


def evaluate_expression(
    expression: str | Node, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for an SPDX expression under ``policy``.

    A string is parsed first and may raise :class:`LicenseExpressionError`.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if any(item.decision == DENY for item in self.decisions):
            return "fail"
        if any(item.decision == REVIEW for item in self.decisions):
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", DENY, ("missing license expression",))
    try:
        decision, reasons = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed license expression: {error}",)
        )
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (mappings with ``name``, ``version`` and ``license``)."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
