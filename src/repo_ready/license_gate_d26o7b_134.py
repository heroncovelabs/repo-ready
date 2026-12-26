"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse` turns an SPDX expression (``AND``, ``OR``, ``WITH`` and
  parentheses) into an AST using a recursive-descent parser.  Malformed input
  raises :class:`SpdxSyntaxError`; reserved-but-unsupported operators such as
  ``XOR`` raise :class:`SpdxUnknownOperatorError`.  Both derive from
  :class:`SpdxError`.
- :class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
  list.  Each individual license is decided first: denied when it is on the
  denylist or on no list, review when on the review list, allowed when on the
  allowlist (the denylist wins when several lists match).  A ``WITH`` pair is
  looked up as a whole first; if no list names the whole, the license id alone
  decides.  Decisions are then combined: ``OR`` takes the best part, ``AND``
  the worst.
- :func:`evaluate_inventory` judges every component.  A component with a
  missing or malformed license is denied with a reason and the remaining
  components are still judged.

Identifiers match case-insensitively.  The gate passes only when every
component is allowed; denied and review-required components fail it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "SpdxError",
    "SpdxSyntaxError",
    "SpdxUnknownOperatorError",
    "Decision",
    "License",
    "Compound",
    "Component",
    "ComponentResult",
    "GateReport",
    "LicensePolicy",
    "parse",
    "evaluate_expression",
    "evaluate_inventory",
]


class SpdxError(ValueError):
    """Base class for SPDX expression errors."""


class SpdxSyntaxError(SpdxError):
    """The SPDX expression is malformed."""


class SpdxUnknownOperatorError(SpdxSyntaxError):
    """The SPDX expression uses an operator this evaluator does not support."""


class Decision(IntEnum):
    """Ordered so that ``max`` is the worst and ``min`` the best outcome."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2


@dataclass(frozen=True)
class License:
    """A simple license id, optionally qualified by ``WITH`` exception id."""

    license_id: str
    exception: Optional[str] = None

    def text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """A binary ``AND`` or ``OR`` node."""

    operator: str  # "AND" or "OR"
    left: "Node"
    right: "Node"


Node = Union[License, Compound]

_IDENT_RE = re.compile(r"^[A-Za-z0-9.\-+:_]+$")
_OPERATORS = {"AND", "OR", "WITH"}
# Operator-like words that this evaluator deliberately does not support.
_UNKNOWN_OPERATORS = {"XOR", "XNOR", "NOT", "NAND", "NOR", "IF", "THEN", "ELSE"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "LPAREN", "RPAREN"
    value: str


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    for raw in re.findall(r"\(|\)|[^\s()]+", expression):
        if raw == "(":
            tokens.append(_Token("LPAREN", raw))
        elif raw == ")":
            tokens.append(_Token("RPAREN", raw))
        else:
            upper = raw.upper()
            if upper in _OPERATORS:
                tokens.append(_Token(upper, raw))
            elif upper in _UNKNOWN_OPERATORS:
                raise SpdxUnknownOperatorError(f"unsupported operator {raw!r}")
            elif _IDENT_RE.match(raw):
                tokens.append(_Token("ID", raw))
            else:
                raise SpdxSyntaxError(f"invalid license identifier {raw!r}")
    return tokens


class _Parser:
    """Recursive-descent parser.

    Grammar::

        expr     := and_expr ( OR and_expr )*
        and_expr := primary ( AND primary )*
        primary  := '(' expr ')' | ID [ WITH ID ]
    """

    def __init__(self, tokens: Sequence[_Token], source: str) -> None:
        self._tokens = list(tokens)
        self._pos = 0
        self._source = source

    def _peek(self) -> Optional[_Token]:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression {self._source!r}")
        self._pos += 1
        return token

    def _expect(self, kind: str) -> _Token:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"expected {kind} but reached end of {self._source!r}")
        if token.kind != kind:
            raise SpdxSyntaxError(f"expected {kind} but found {token.value!r}")
        return self._advance()

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expr()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover.value!r}")
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while self._peek() is not None and self._peek().kind == "OR":
            self._advance()
            node = Compound("OR", node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._primary()
        while self._peek() is not None and self._peek().kind == "AND":
            self._advance()
            node = Compound("AND", node, self._primary())
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"expected license but reached end of {self._source!r}")
        if token.kind == "LPAREN":
            self._advance()
            node = self._expr()
            self._expect("RPAREN")
            return node
        if token.kind == "ID":
            self._advance()
            exception = None
            if self._peek() is not None and self._peek().kind == "WITH":
                self._advance()
                exception = self._expect("ID").value
            return License(token.value, exception)
        raise SpdxSyntaxError(f"expected license but found {token.value!r}")


def parse(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for malformed input and
    :class:`SpdxUnknownOperatorError` for unsupported operators.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError("license expression must be a string")
    tokens = _tokenize(expression)
    if not tokens:
        raise SpdxSyntaxError("empty license expression")
    return _Parser(tokens, expression).parse()


def _normalise(value: str) -> str:
    return " ".join(str(value).split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids or ``id WITH exc`` pairs."""

    allowed: frozenset = field(default_factory=frozenset)
    denied: frozenset = field(default_factory=frozenset)
    review: frozenset = field(default_factory=frozenset)

    @classmethod
    def from_lists(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            allowed=frozenset(_normalise(v) for v in allowed),
            denied=frozenset(_normalise(v) for v in denied),
            review=frozenset(_normalise(v) for v in review),
        )

    def _list_decision(self, key: str) -> Optional[Decision]:
        """Decision of a single key, or ``None`` when no list names it."""
        if key in self.denied:
            return Decision.DENY
        if key in self.review:
            return Decision.REVIEW
        if key in self.allowed:
            return Decision.ALLOW
        return None

    def decide_license(self, node: License) -> Decision:
        if node.exception is not None:
            whole = self._list_decision(_normalise(node.text()))
            if whole is not None:
                return whole
        alone = self._list_decision(_normalise(node.license_id))
        return Decision.DENY if alone is None else alone

    def decide(self, node: Node) -> Decision:
        if isinstance(node, License):
            return self.decide_license(node)
        left = self.decide(node.left)
        right = self.decide(node.right)
        if node.operator == "OR":
            return min(left, right)
        return max(left, right)


def evaluate_expression(expression: str, policy: LicensePolicy) -> Decision:
    """Parse and decide an SPDX expression.  Raises on malformed input."""
    return policy.decide(parse(expression))


@dataclass(frozen=True)
class Component:
    name: str
    license: Optional[str] = None


@dataclass(frozen=True)
class ComponentResult:
    name: str
    license: Optional[str]
    decision: Decision
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision is Decision.ALLOW


@dataclass(frozen=True)
class GateReport:
    results: tuple

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failures(self) -> tuple:
        return tuple(r for r in self.results if not r.passed)


def _coerce(component: Union[Component, Mapping]) -> Component:
    if isinstance(component, Component):
        return component
    if isinstance(component, Mapping):
        return Component(
            name=str(component.get("name", "")),
            license=component.get("license"),
        )
    raise TypeError(f"unsupported component type: {type(component).__name__}")


def _judge(component: Component, policy: LicensePolicy) -> ComponentResult:
    expression = component.license
    if expression is None or not str(expression).strip():
        return ComponentResult(component.name, expression, Decision.DENY, "missing license")
    try:
        node = parse(str(expression))
    except SpdxError as exc:
        return ComponentResult(
            component.name, expression, Decision.DENY, f"malformed license: {exc}"
        )
    decision = policy.decide(node)
    reason = {
        Decision.ALLOW: "allowed by policy",
        Decision.REVIEW: "copyleft review required",
        Decision.DENY: "denied by policy",
    }[decision]
    return ComponentResult(component.name, expression, decision, reason)


def evaluate_inventory(
    components: Iterable[Union[Component, Mapping]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge every component against ``policy`` and return a gate report."""
    results = tuple(_judge(_coerce(c), policy) for c in components)
    return GateReport(results=results)
