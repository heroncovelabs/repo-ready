"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

.. code-block:: text

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := atom ("WITH" exception_id)?
    atom       := license_id | "(" expression ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are case-sensitive, as the SPDX specification requires.  Anything
the grammar does not accept (stray characters, unbalanced parentheses, a
missing operand, an unknown or lowercase operator such as ``XOR`` or ``and``)
raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a list of
:class:`Component` objects.  Each license in an expression gets one of the
:data:`DECISIONS`:

- ``deny``: on the denylist, or on no list at all (fail-closed);
- ``review``: on the copyleft-review list;
- ``allow``: on the allowlist.

A ``WITH`` term is first looked up by its full text (``GPL-2.0-only WITH
Classpath-exception-2.0``), then by its bare license identifier.  ``OR`` takes
the best decision of its operands, ``AND`` the worst.  A component whose
expression does not parse is denied.  The gate passes only when every
component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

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

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"(?P<space>\s+)"
    r"|(?P<paren>[()])"
    r"|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = License | And | Or


def _render(node: Node, parenthesize: type) -> str:
    text = str(node)
    return f"({text})" if isinstance(node, parenthesize) else text


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "operator" or "id"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r} at position {position}"
            )
        text = match.group()
        if match.lastgroup == "paren":
            tokens.append(_Token("paren", text, position))
        elif match.lastgroup == "word":
            if text in _OPERATORS:
                tokens.append(_Token("operator", text, position))
            elif text.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"unknown operator {text!r} at position {position}; "
                    "operators must be uppercase"
                )
            else:
                tokens.append(_Token("id", text, position))
        position = match.end()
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
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept(self, kind: str, text: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind and token.text == text:
            self._index += 1
            return True
        return False

    def _expect_id(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what} at end of expression")
        if token.kind != "id":
            raise LicenseExpressionError(
                f"expected {what} at position {token.position}, got {token.text!r}"
            )
        self._index += 1
        return token.text

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._accept("operator", "OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept("operator", "AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._atom()
        if self._accept("operator", "WITH"):
            if not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            exception = self._expect_id("exception identifier")
            if exception.endswith("+"):
                raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
            node = License(node.license_id, exception)
        return node

    def _atom(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "paren" and token.text == "(":
            self._index += 1
            node = self._expression()
            if not self._accept("paren", ")"):
                closing = self._peek()
                where = "end of expression" if closing is None else f"position {closing.position}"
                raise LicenseExpressionError(f"expected ')' at {where}")
            return node
        return License(self._expect_id("license identifier"))


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a syntax tree.

    Raises :class:`LicenseExpressionError` when the expression is malformed.
    """
    return _Parser(expression).parse()


def evaluate_expression(expression: str | Node, allowed: Iterable[str]) -> bool:
    """Return whether *expression* can be satisfied using only *allowed* licenses.

    *allowed* holds license identifiers or full ``"<id> WITH <exception>"``
    terms, matched case-insensitively.  An exception only grants extra
    permissions, so an allowed bare identifier also allows it ``WITH`` any
    exception.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    keys = {item.casefold() for item in allowed}

    def is_allowed(term: License) -> bool:
        return str(term).casefold() in keys or term.license_id.casefold() in keys

    return _satisfies(node, is_allowed)


def _satisfies(node: Node, is_allowed: Callable[[License], bool]) -> bool:
    if isinstance(node, License):
        return is_allowed(node)
    if isinstance(node, And):
        return all(_satisfies(operand, is_allowed) for operand in node.operands)
    return any(_satisfies(operand, is_allowed) for operand in node.operands)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are identifiers or full ``WITH`` terms.

    Entries are stored casefolded.  An entry may appear on only one list.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        names = ("allowlist", "denylist", "copyleft_review")
        for name in names:
            object.__setattr__(self, name, frozenset(e.casefold() for e in getattr(self, name)))
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                overlap = getattr(self, first) & getattr(self, second)
                if overlap:
                    raise ValueError(
                        f"licenses listed in both {first} and {second}: {', '.join(sorted(overlap))}"
                    )

    def decide(self, term: License) -> tuple[str, str]:
        """Return the ``(decision, reason)`` for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.license_id]
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.denylist:
                return "deny", f"{candidate} is on the denylist"
            if key in self.allowlist:
                return "allow", f"{candidate} is on the allowlist"
            if key in self.copyleft_review:
                return "review", f"{candidate} requires copyleft review"
        return "deny", f"{term} is not on any policy list"


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license_expression: str


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one component."""

    name: str
    license_expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst decision across all components (``allow`` when empty)."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    decision = pick((d for d, _ in results), key=_RANK.__getitem__)
    reasons = tuple(reason for d, rs in results if d == decision for reason in rs)
    return decision, reasons


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component against *policy*; malformed expressions are denied."""
    decisions = []
    for component in components:
        try:
            decision, reasons = _decide(parse_expression(component.license_expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(
            ComponentDecision(component.name, component.license_expression, decision, reasons)
        )
    return GateReport(tuple(decisions))
