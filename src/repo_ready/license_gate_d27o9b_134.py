"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser following
the SPDX grammar::

    expression := and-expr ("OR" and-expr)*
    and-expr   := atom ("AND" atom)*
    atom       := "(" expression ")" | license-id ["WITH" exception-id]

``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
must be uppercase; anything else that is not a valid identifier, a missing
operand, an unbalanced parenthesis or an unknown operator (``MIT XOR ISC``)
raises :class:`LicenseExpressionError`.

:func:`evaluate` maps every license term to a decision (``allow``, ``review``
or ``deny``): ``OR`` picks the best option and ``AND`` the worst one.
:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects.  A term matches the policy as written
(``GPL-2.0-only WITH Classpath-exception-2.0``) before its bare license id;
the denylist wins over the allowlist, which wins over copyleft review, and a
term on no list is denied.  Components with a malformed expression are denied,
so the gate fails closed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import NamedTuple, Union

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s+|\(|\)|[^\s()]+")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")
_MAX_DEPTH = 64


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Node, ...]


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Node, ...]


Node = Union[LicenseTerm, AndExpression, OrExpression]


class _Token(NamedTuple):
    kind: str  # "(", ")", "AND", "OR", "WITH" or "ID"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _TOKEN_RE.finditer(text):
        value = match.group()
        if value.isspace():
            continue
        if value in ("(", ")") or value in _OPERATORS:
            tokens.append(_Token(value, value, match.start()))
        elif value.upper() in _OPERATORS:
            raise LicenseExpressionError(
                f"operator {value!r} at position {match.start()} must be uppercase"
            )
        elif _LICENSE_ID_RE.fullmatch(value):
            tokens.append(_Token("ID", value, match.start()))
        else:
            raise LicenseExpressionError(f"invalid token {value!r} at position {match.start()}")
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expression()
        token = self._peek()
        if token is not None:
            if token.kind == "ID":
                raise LicenseExpressionError(
                    f"unknown operator {token.value!r} at position {token.position}"
                )
            raise LicenseExpressionError(
                f"unexpected {token.value!r} at position {token.position}"
            )
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _accept(self, kind: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind:
            self._pos += 1
            return True
        return False

    def _expect(self, kind: str, description: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {description}, got end of expression")
        if token.kind != kind:
            raise LicenseExpressionError(
                f"expected {description}, got {token.value!r} at position {token.position}"
            )
        self._pos += 1
        return token

    def _or_expression(self) -> Node:
        operands = [self._and_expression()]
        while self._accept("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._atom()]
        while self._accept("AND"):
            operands.append(self._atom())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _atom(self) -> Node:
        if self._accept("("):
            self._depth += 1
            if self._depth > _MAX_DEPTH:
                raise LicenseExpressionError(f"parentheses nested deeper than {_MAX_DEPTH}")
            node = self._or_expression()
            self._expect(")", "')'")
            self._depth -= 1
            return node
        license_id = self._expect("ID", "license identifier or '('").value
        if not self._accept("WITH"):
            return LicenseTerm(license_id)
        exception = self._expect("ID", "exception identifier after 'WITH'")
        if not _EXCEPTION_ID_RE.fullmatch(exception.value):
            raise LicenseExpressionError(
                f"invalid exception identifier {exception.value!r} at position {exception.position}"
            )
        return LicenseTerm(license_id, exception.value)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(_tokenize(text)).parse()


class _Verdict(NamedTuple):
    decision: str
    terms: tuple[LicenseTerm, ...]  # the terms that determined the decision


def _evaluate(node: Node, decide: Callable[[LicenseTerm], str]) -> _Verdict:
    if isinstance(node, LicenseTerm):
        return _Verdict(decide(node), (node,))
    verdicts = [_evaluate(operand, decide) for operand in node.operands]
    if isinstance(node, OrExpression):
        return min(verdicts, key=lambda verdict: _RANK[verdict.decision])
    worst = max(verdicts, key=lambda verdict: _RANK[verdict.decision]).decision
    terms = tuple(term for verdict in verdicts if verdict.decision == worst for term in verdict.terms)
    return _Verdict(worst, terms)


def evaluate(expression: str | Node, decide: Callable[[LicenseTerm], str]) -> str:
    """Return the decision for ``expression`` given a per-term ``decide`` callback.

    ``OR`` picks the best operand decision and ``AND`` the worst one.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, decide).decision


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets; entries match case-insensitively."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def match(self, term: LicenseTerm) -> str | None:
        """Return the name of the list ``term`` is on, or ``None``."""
        for key in dict.fromkeys((str(term).casefold(), term.license_id.casefold())):
            for name in ("denylist", "allowlist", "copyleft_review"):
                if key in getattr(self, name):
                    return name
        return None

    def decide(self, term: LicenseTerm) -> str:
        return {"allowlist": ALLOW, "copyleft_review": REVIEW}.get(self.match(term) or "", DENY)


@dataclass(frozen=True)
class Component:
    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)

    @property
    def outcome(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if self.denied:
            return "fail"
        if self.needs_review:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"


def _reason(verdict: _Verdict, policy: LicensePolicy) -> str:
    terms = ", ".join(str(term) for term in verdict.terms)
    if verdict.decision == ALLOW:
        return f"allowed: {terms}"
    if verdict.decision == REVIEW:
        return f"copyleft review required: {terms}"
    causes = [
        f"{term} is denylisted" if policy.match(term) == "denylist" else f"{term} is not allowlisted"
        for term in verdict.terms
    ]
    return "denied: " + "; ".join(causes)


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    try:
        node = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(
            component.name, component.license, DENY, f"invalid license expression: {error}"
        )
    verdict = _evaluate(node, policy.decide)
    return ComponentDecision(
        component.name, component.license, verdict.decision, _reason(verdict, policy)
    )


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component against ``policy``, in inventory order."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
