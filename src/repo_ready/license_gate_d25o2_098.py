"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over the
grammar (operator precedence ``WITH`` > ``AND`` > ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]
    license    := idstring ["+"]

Operators are accepted in all upper or all lower case.  Anything else, such
as an unknown operator (``MIT XOR Apache-2.0``), unbalanced parentheses or a
dangling operator, raises :class:`LicenseExpressionError`; the parser never
guesses.

:func:`evaluate_expression` answers whether an expression can be satisfied
with a set of accepted licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` (allowlist, denylist and copyleft-review list) to every
component of an inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Decisions are ``allow``,
``review`` or ``deny``; ``AND`` takes the strictest decision of its operands
and ``OR`` the most permissive.  The gate is fail-closed: licenses absent
from every list and unparseable expressions are denied.

License and exception identifiers match case-insensitively.  A policy entry
of the form ``"<license> WITH <exception>"`` takes precedence over the entry
for the bare license, so e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``
can be allowed while ``GPL-2.0-only`` needs review.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "AndExpression",
    "ComponentDecision",
    "Component",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Component decisions, from most to least permissive.
DECISIONS = ("allow", "review", "deny")

_TOKEN_RE = re.compile(
    r"(?P<space>\s+)|(?P<lparen>\()|(?P<rparen>\))"
    r"|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<invalid>.)"
)
_OPERATORS = {"AND": "AND", "and": "AND", "OR": "OR", "or": "OR", "WITH": "WITH", "with": "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally ``+`` (or later) and ``WITH`` an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    @property
    def base(self) -> str:
        return self.license_id + ("+" if self.or_later else "")

    def __str__(self) -> str:
        return f"{self.base} WITH {self.exception}" if self.exception else self.base


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _render_operand(operand: Expression) -> str:
    return str(operand) if isinstance(operand, LicenseTerm) else f"({operand})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "lparen", "rparen", "operator", "word" or "end"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        kind, value, position = match.lastgroup, match.group(), match.start()
        if kind == "space":
            continue
        if kind == "invalid":
            raise LicenseExpressionError(f"invalid character {value!r}", position)
        if kind == "word" and value in _OPERATORS:
            tokens.append(_Token("operator", _OPERATORS[value], position))
        else:
            tokens.append(_Token(kind, value, position))
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_operator(self, name: str) -> bool:
        token = self._peek()
        if token.kind == "operator" and token.value == name:
            self._index += 1
            return True
        return False

    def parse(self) -> Expression:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty license expression", 0)
        expression = self._parse_or()
        token = self._peek()
        if token.kind == "end":
            return expression
        if token.kind == "rparen":
            raise LicenseExpressionError("unbalanced ')'", token.position)
        if token.kind == "word":
            raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
        raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while self._accept_operator("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._advance()
        if token.kind == "lparen":
            expression = self._parse_or()
            closing = self._advance()
            if closing.kind != "rparen":
                raise LicenseExpressionError("expected ')'", closing.position)
            if self._peek().kind == "operator" and self._peek().value == "WITH":
                raise LicenseExpressionError(
                    "WITH must follow a single license", self._peek().position
                )
            return expression
        if token.kind != "word":
            found = token.value or "end of expression"
            raise LicenseExpressionError(
                f"expected license identifier, found {found!r}", token.position
            )
        or_later = token.value.endswith("+")
        term = LicenseTerm(token.value.rstrip("+"), or_later)
        if self._accept_operator("WITH"):
            exception = self._advance()
            if exception.kind != "word" or exception.value.endswith("+"):
                found = exception.value or "end of expression"
                raise LicenseExpressionError(
                    f"expected exception identifier, found {found!r}", exception.position
                )
            term = LicenseTerm(term.license_id, or_later, exception.value)
        return term


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def _key(identifier: str) -> str:
    return identifier.casefold()


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied using only ``accepted`` licenses.

    A term with an exception is satisfied when either its full
    ``"<license> WITH <exception>"`` form or its bare license is accepted.
    """
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {_key(" ".join(item.split())) for item in accepted}

    def satisfied(node: Expression) -> bool:
        if isinstance(node, LicenseTerm):
            return _key(str(node)) in accepted_keys or _key(node.base) in accepted_keys
        if isinstance(node, AndExpression):
            return all(satisfied(operand) for operand in node.operands)
        return any(satisfied(operand) for operand in node.operands)

    return satisfied(tree)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX ids or ``"<license> WITH <exception>"`` forms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, name)
            normalized = frozenset(_key(" ".join(entry.split())) for entry in entries)
            object.__setattr__(self, name, normalized)

    def _lookup(self, key: str) -> str | None:
        # The strictest list wins when an entry appears in several.
        if key in self.denylist:
            return "deny"
        if key in self.copyleft_review:
            return "review"
        if key in self.allowlist:
            return "allow"
        return None

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        decision = None
        if term.exception:
            decision = self._lookup(_key(str(term)))
        if decision is None:
            decision = self._lookup(_key(term.base))
        reasons = {
            "allow": "allowlisted",
            "review": "copyleft license requires review",
            "deny": "denylisted",
            None: "not in allowlist",
        }
        return decision or "deny", f"{term}: {reasons[decision]}"


@dataclass(frozen=True)
class Component:
    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license_expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseTerm):
        decision, reason = policy.decide_term(node)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in node.operands]
    ranks = [DECISIONS.index(decision) for decision, _ in results]
    if isinstance(node, AndExpression):
        worst = DECISIONS[max(ranks)]
        reasons = tuple(
            reason for decision, found in results if decision == worst for reason in found
        )
        return worst, reasons
    return results[ranks.index(min(ranks))]


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    decisions = []
    for component in components:
        try:
            tree = parse_expression(component.license_expression)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        else:
            decision, reasons = _decide(tree, policy)
        decisions.append(
            ComponentDecision(component.name, component.license_expression, decision, reasons)
        )
    return GateReport(tuple(decisions))
