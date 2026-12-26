"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser:

.. code-block:: text

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
are case-sensitive uppercase keywords; anything else in operator position
(``XOR``, ``and``, ``/``, ...) is rejected.  Every malformed expression raises
:class:`LicenseExpressionError` -- the parser never guesses.

:func:`evaluate_expression` scores an expression against a
:class:`LicensePolicy`.  Each license term gets one of :data:`DECISIONS`:

- ``deny``: the license (or the exact ``X WITH E`` term) is on the denylist,
  or it is on no list at all (fail-closed);
- ``review``: the term is on the copyleft-review list;
- ``allow``: the term is on the allowlist.

An exact ``X WITH E`` entry takes precedence over the bare license ``X``,
except that a denied bare license can never be rescued by an exception.
``OR`` picks the most permissive option and ``AND`` the most restrictive.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component whose expression does
not parse is denied.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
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

#: Possible decisions, ordered from most to least permissive.
DECISIONS = ("allow", "review", "deny")
_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-+:]+)|(?P<other>\S))")
_LICENSE_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression; ``position`` is a character offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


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
    """All operands apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = License | And | Or


def _wrap(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op", "id" or "end"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        start = match.start(match.lastgroup)
        text = match.group(match.lastgroup)
        if match.lastgroup == "other":
            raise LicenseExpressionError(f"unexpected character {text!r}", start)
        if match.lastgroup == "paren":
            tokens.append(_Token(text, text, start))
        elif text in _OPERATORS:
            tokens.append(_Token("op", text, start))
        else:
            tokens.append(_Token("id", text, start))
        position = match.end()
    tokens.append(_Token("end", "", len(expression)))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty expression", 0)
        node = self._expression()
        token = self._peek()
        if token.kind == "id":
            raise LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
        if token.kind != "end":
            raise LicenseExpressionError(f"unexpected {token.text!r}", token.position)
        return node

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "op" and token.text == operator:
            self._index += 1
            return True
        return False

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
        token = self._advance()
        if token.kind == "(":
            node = self._expression()
            closing = self._advance()
            if closing.kind != ")":
                raise LicenseExpressionError("expected ')'", closing.position)
            return node
        if token.kind != "id":
            description = "end of expression" if token.kind == "end" else repr(token.text)
            raise LicenseExpressionError(f"expected license, got {description}", token.position)
        if not _LICENSE_RE.fullmatch(token.text):
            raise LicenseExpressionError(f"invalid license identifier {token.text!r}", token.position)
        if not self._accept_operator("WITH"):
            return License(token.text)
        exception = self._advance()
        if exception.kind != "id" or not _EXCEPTION_RE.fullmatch(exception.text):
            raise LicenseExpressionError("expected exception identifier after WITH", exception.position)
        return License(token.text, exception.text)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are bare identifiers or exact ``X WITH E`` terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide_term(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        identifier = term.identifier.casefold()
        if identifier in self.denylist:
            return "deny", f"{term.identifier} is denylisted"
        if term.exception is not None:
            full = str(term).casefold()
            if full in self.denylist:
                return "deny", f"{term} is denylisted"
            if full in self.allowlist:
                return "allow", f"{term} is allowlisted"
            if full in self.copyleft_review:
                return "review", f"{term} requires copyleft review"
        if identifier in self.allowlist:
            return "allow", f"{term.identifier} is allowlisted"
        if identifier in self.copyleft_review:
            return "review", f"{term.identifier} requires copyleft review"
        return "deny", f"{term} is not covered by the policy"


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for an expression under ``policy``.

    A string is parsed first, so malformed input raises
    :class:`LicenseExpressionError`.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.decide_term(node)
        return decision, (reason,)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _RANK[result[0]])
    worst = max((decision for decision, _ in results), key=_RANK.__getitem__)
    reasons = tuple(reason for decision, rs in results if decision == worst for reason in rs)
    return worst, reasons


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    component: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions, sorted by component name."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((item.decision for item in self.decisions), key=_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[str, ...]:
        """Names of the components that received ``decision``."""
        return tuple(item.component for item in self.decisions if item.decision == decision)


def evaluate_inventory(inventory: Mapping[str, str], policy: LicensePolicy) -> GateReport:
    """Evaluate a ``{component: SPDX expression}`` inventory against ``policy``."""
    decisions = []
    for component in sorted(inventory):
        expression = inventory[component]
        try:
            decision, reasons = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(component, expression, decision, reasons))
    return GateReport(tuple(decisions))
