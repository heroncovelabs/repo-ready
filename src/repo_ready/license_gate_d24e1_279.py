"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar:

- ``WITH`` attaches an exception to a single license identifier;
- ``AND`` binds tighter than ``OR``, so ``A OR B AND C`` is ``A OR (B AND C)``;
- parentheses group sub-expressions and may nest arbitrarily.

Operators are the upper-case keywords ``AND``, ``OR`` and ``WITH``.  Anything
else -- an empty expression, unbalanced parentheses, a dangling operator, a
character outside the SPDX identifier alphabet or an unknown operator such as
``XOR``, ``and`` or ``/`` -- raises :class:`LicenseExpressionError`.  The gate
treats such errors fail-closed: the component is denied.

:func:`evaluate_expression` reports whether an expression is satisfiable using
only a set of accepted licenses, and :func:`license_alternatives` expands an
expression into the license sets a consumer may choose between.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory.  Each license term of an alternative is classified as ``deny``
(matches the denylist), ``allow`` (matches the allowlist), ``review``
(matches the copyleft-review list) or, when it matches none of them, ``deny``
as not allowlisted.  An alternative takes its worst term status and a
component takes its best alternative, in the order
``allow < review < deny``.  The gate passes only when every component is
allowed.  Identifiers compare case-insensitively, and a term ``X WITH E``
matches a policy entry that names either ``X WITH E`` or plain ``X``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "license_alternatives",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.:\-]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier with an optional ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply at once."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """The consumer may choose any one operand."""

    operands: tuple[Expression, ...]


Expression = Union[LicenseTerm, AndExpression, OrExpression]


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            offending = text[pos:].lstrip()[0]
            raise LicenseExpressionError(
                f"unknown operator or invalid character {offending!r} in {text!r}"
            )
        tokens.append(match.group(match.lastindex or 0))
        pos = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the SPDX expression grammar.

    ``expression := and_expr ("OR" and_expr)*``
    ``and_expr   := term ("AND" term)*``
    ``term       := "(" expression ")" | license_id ["WITH" exception_id]``
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            node = self._expression()
            closing = self._advance()
            if closing != ")":
                raise LicenseExpressionError(
                    f"unknown operator {closing!r}, expected ')' in {self._text!r}"
                )
            return node
        license_id = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._advance()
        exception = self._identifier(self._advance(), "exception identifier")
        return LicenseTerm(license_id, exception)

    def _identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r} in {self._text!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {text!r}")
    return _Parser(text).parse()


def _as_tree(expression: str | Expression) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def license_alternatives(expression: str | Expression) -> list[tuple[LicenseTerm, ...]]:
    """Expand an expression into the license sets a consumer may choose from."""
    node = _as_tree(expression)
    if isinstance(node, LicenseTerm):
        return [(node,)]
    if isinstance(node, OrExpression):
        return [alt for operand in node.operands for alt in license_alternatives(operand)]
    combined = []
    for parts in product(*(license_alternatives(operand) for operand in node.operands)):
        combined.append(tuple(term for part in parts for term in part))
    return combined


def _key(value: str) -> str:
    return " ".join(value.split()).casefold()


def _matches(term: LicenseTerm, entries: frozenset[str]) -> bool:
    return _key(str(term)) in entries or _key(term.license_id) in entries


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfiable using only ``accepted`` licenses."""
    entries = frozenset(_key(item) for item in accepted)
    return any(
        all(_matches(term, entries) for term in alternative)
        for alternative in license_alternatives(expression)
    )


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_key(item) for item in getattr(self, name)))

    def classify_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return the ``(status, reason)`` of one license term."""
        if _matches(term, self.deny):
            return DENY, f"{term} is denylisted"
        if _matches(term, self.allow):
            return ALLOW, f"{term} is allowlisted"
        if _matches(term, self.copyleft_review):
            return REVIEW, f"{term} is copyleft and needs review"
        return DENY, f"{term} is not allowlisted"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one inventory component."""

    name: str
    version: str | None
    expression: str | None
    status: str
    reasons: tuple[str, ...]
    chosen: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate verdict."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.status == ALLOW for decision in self.decisions)

    def by_status(self, status: str) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.status == status)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component, denying it when its license is missing or malformed."""
    name = str(component.get("name", ""))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, None, DENY, ("no license declared",))
    try:
        alternatives = license_alternatives(expression)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, version, expression, DENY, (f"invalid expression: {exc}",))

    best: tuple[str, tuple[str, ...], tuple[str, ...]] | None = None
    for alternative in alternatives:
        verdicts = [policy.classify_term(term) for term in alternative]
        status = max((verdict[0] for verdict in verdicts), key=_SEVERITY.__getitem__)
        if best is None or _SEVERITY[status] < _SEVERITY[best[0]]:
            reasons = tuple(reason for verdict, reason in verdicts if verdict == status)
            best = (status, reasons, tuple(str(term) for term in alternative))
    assert best is not None
    status, reasons, chosen = best
    return ComponentDecision(name, version, expression, status, reasons, chosen)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Apply ``policy`` to every component of an inventory, in input order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
