"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    or_expr   := and_expr ( "OR" and_expr )*
    and_expr  := with_expr ( "AND" with_expr )*
    with_expr := primary ( "WITH" IDENT )?
    primary   := IDENT | "(" or_expr ")"

Operators are accepted in all upper case or all lower case, as the SPDX
specification allows.  Anything else (an empty expression, unbalanced
parentheses, a dangling operator, an unknown operator such as ``XOR`` or
``&``) raises :class:`LicenseExpressionError`.

:func:`evaluate_component` and :func:`evaluate_inventory` apply a
:class:`LicensePolicy` to dependency components.  Every license term is
decided as ``allow``, ``review`` or ``deny``:

- a term on the denylist is ``deny``;
- a term on the copyleft-review list is ``review``;
- a term on the allowlist is ``allow``;
- any other term is ``deny`` (fail closed).

A term ``ID WITH EXC`` is first looked up as the whole term, then by its
license identifier alone, so a policy can allow e.g.
``GPL-2.0-only WITH Classpath-exception-2.0`` while reviewing plain GPL.
Lookups are case-insensitive.  ``AND`` takes the strictest decision of its
operands, ``OR`` the most lenient one.  A component whose expression does not
parse is denied, never skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NoReturn

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_component",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: dict[str, str] = {
    "AND": "AND",
    "and": "AND",
    "OR": "OR",
    "or": "OR",
    "WITH": "WITH",
    "with": "WITH",
}

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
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
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the licensee may pick any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = License | And | Or


def _wrap(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH" or "IDENT"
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
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        elif match.group("word"):
            word = match.group("word")
            tokens.append(_Token(_OPERATORS.get(word, "IDENT"), word, start))
        else:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r}", expression, start
            )
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", self._expression, 0)
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == "IDENT":
                self._fail(f"unknown operator {token.text!r}", token)
            self._fail(f"unexpected {token.text!r}", token)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept(self, kind: str) -> _Token | None:
        token = self._peek()
        if token is not None and token.kind == kind:
            self._index += 1
            return token
        return None

    def _fail(self, message: str, token: _Token | None) -> NoReturn:
        position = len(self._expression) if token is None else token.position
        raise LicenseExpressionError(message, self._expression, position)

    def _expect_ident(self, what: str) -> str:
        token = self._accept("IDENT")
        if token is None:
            found = self._peek()
            self._fail(f"expected {what}" + ("" if found is None else f", got {found.text!r}"), found)
        return token.text

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._accept("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._accept("WITH"):
            if not isinstance(node, License):
                self._fail("WITH must follow a license identifier", self._tokens[self._index - 1])
            node = License(node.identifier, self._expect_ident("exception identifier"))
        return node

    def _primary(self) -> Node:
        if self._accept("("):
            node = self._or_expr()
            if self._accept(")") is None:
                self._fail("expected ')'", self._peek())
            return node
        return License(self._expect_ident("license identifier"))


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists used to decide each term; unlisted terms are denied."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        """Build a policy, normalising entries for case-insensitive lookup."""
        return cls(
            allowlist=frozenset(_normalize(entry) for entry in allowlist),
            denylist=frozenset(_normalize(entry) for entry in denylist),
            copyleft_review=frozenset(_normalize(entry) for entry in copyleft_review),
        )

    def decide(self, term: License) -> str:
        """Return the decision for a single license term."""
        keys = [_normalize(str(term))]
        if term.exception is not None:
            keys.append(_normalize(term.identifier))
        for key in keys:
            if key in self.denylist:
                return "deny"
            if key in self.copyleft_review:
                return "review"
            if key in self.allowlist:
                return "allow"
        return "deny"


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


def evaluate(node: Node, policy: LicensePolicy) -> str:
    """Return the decision for a parsed expression under ``policy``."""
    if isinstance(node, License):
        return policy.decide(node)
    decisions = [evaluate(operand, policy) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    return pick(decisions, key=_DECISION_RANK.__getitem__)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one dependency component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The strictest component decision (``allow`` for an empty inventory)."""
        return max(
            (item.decision for item in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return self.status == "allow"


def evaluate_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; malformed expressions are denied (fail closed)."""
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", f"invalid license expression: {error}")
    decision = evaluate(node, policy)
    reasons = {
        "allow": f"{node} satisfies the allowlist",
        "review": f"{node} requires copyleft review",
        "deny": f"{node} is denied or not allowlisted",
    }
    return ComponentDecision(name, expression, decision, reasons[decision])


def evaluate_inventory(inventory: Mapping[str, str], policy: LicensePolicy) -> GateReport:
    """Decide every component of ``inventory`` (name -> SPDX expression), sorted by name."""
    return GateReport(
        tuple(
            evaluate_component(name, inventory[name], policy) for name in sorted(inventory)
        )
    )
