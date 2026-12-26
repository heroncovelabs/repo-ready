"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expression ")" | license_id

Operators are case-sensitive upper-case keywords.  Anything that does not fit
the grammar -- unbalanced parentheses, a dangling operator, an unknown
operator such as ``XOR`` or ``and``, or a stray character -- raises
:class:`LicenseExpressionError`.  Nothing is guessed: callers fail closed.

:func:`satisfies` answers whether an expression can be met using only a set
of acceptable licenses.  :func:`evaluate_inventory` checks a component
inventory against a :class:`LicensePolicy` and returns one
:class:`ComponentDecision` per component:

- ``deny``: the license is denylisted, not on the allowlist, missing, or the
  expression is malformed;
- ``review``: the license is on the copyleft-review list;
- ``allow``: the license is on the allowlist.

``OR`` picks the most favourable option and ``AND`` the least favourable
one.  A ``LICENSE WITH EXCEPTION`` term first matches the policy lists as the
full ``"LICENSE WITH EXCEPTION"`` string, then falls back to the bare license.
Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "Or",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-]+\+?|(?:DocumentRef-[A-Za-z0-9.\-]+:)?LicenseRef-[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} (at position {position})")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand must be satisfied."""

    operands: tuple[Node, ...]


Node = Union[LicenseTerm, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
    value: str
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
            raise LicenseExpressionError(f"unexpected character {match.group('bad')!r}", start)
        if match.group("paren") is not None:
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        elif match.group("word") in _OPERATORS:
            tokens.append(_Token("op", match.group("word"), start))
        else:
            tokens.append(_Token("id", match.group("word"), start))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0
        self._end = len(expression)

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token.kind == "id":
                raise LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.value!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, what: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what} but expression ended", self._end)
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
        node = self._primary()
        if self._accept_operator("WITH"):
            if not isinstance(node, LicenseTerm):
                token = self._tokens[self._index - 1]
                raise LicenseExpressionError("WITH must follow a license identifier", token.position)
            exception = self._identifier("exception identifier")
            node = LicenseTerm(node.license_id, exception)
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._expression()
            closing = self._next("')'")
            if closing.kind != ")":
                raise LicenseExpressionError(f"expected ')' but found {closing.value!r}", closing.position)
            return node
        return LicenseTerm(self._identifier("license identifier"))

    def _identifier(self, what: str) -> str:
        token = self._next(what)
        if token.kind != "id":
            raise LicenseExpressionError(f"expected {what} but found {token.value!r}", token.position)
        if not _IDENTIFIER_RE.fullmatch(token.value):
            raise LicenseExpressionError(f"invalid {what} {token.value!r}", token.position)
        return token.value


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(expression).parse()


def _terms(node: Node) -> Iterable[LicenseTerm]:
    if isinstance(node, LicenseTerm):
        yield node
    else:
        for operand in node.operands:
            yield from _terms(operand)


def satisfies(expression: str, allowed: Iterable[str]) -> bool:
    """Return whether ``expression`` can be met using only ``allowed`` licenses."""
    return LicensePolicy(allowlist=frozenset(allowed)).evaluate(expression)[0] == "allow"


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers.

    Entries are bare license identifiers (``"MIT"``) or full exception terms
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  The denylist wins over
    the review list, which wins over the allowlist; any license on none of
    them is denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        lists = (
            ("deny", _normalize(self.denylist), "is denylisted"),
            ("review", _normalize(self.copyleft_review), "requires copyleft review"),
            ("allow", _normalize(self.allowlist), "is allowlisted"),
        )
        candidates = [str(term).casefold()]
        if term.exception is not None:
            candidates.append(term.license_id.casefold())
        for candidate in candidates:
            for decision, entries, explanation in lists:
                if candidate in entries:
                    return decision, f"{term} {explanation}"
        return "deny", f"{term} is not on the allowlist"

    def evaluate(self, expression: str) -> tuple[str, tuple[str, ...]]:
        """Return ``(decision, reasons)`` for an expression.

        Raises :class:`LicenseExpressionError` if the expression is malformed.
        """
        return self.evaluate_node(parse_expression(expression))

    def evaluate_node(self, node: Node) -> tuple[str, tuple[str, ...]]:
        """Return ``(decision, reasons)`` for a parsed expression."""
        if isinstance(node, LicenseTerm):
            decision, reason = self.decide_term(node)
            return decision, (reason,)
        results = [self.evaluate_node(operand) for operand in node.operands]
        if isinstance(node, Or):
            return min(results, key=lambda result: _DECISION_RANK[result[0]])
        worst = max((result[0] for result in results), key=_DECISION_RANK.__getitem__)
        reasons = tuple(reason for decision, rs in results if decision == worst for reason in rs)
        return worst, reasons


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]
    licenses: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
            "licenses": list(self.licenses),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``"fail"`` if any component is denied, ``"review"`` if any needs review, else ``"pass"``."""
        worst = max((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "passed": self.passed,
            "summary": {decision: len(self.by_decision(decision)) for decision in DECISIONS},
            "components": [d.to_dict() for d in self.decisions],
        }


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", "deny", ("no license declared",), ())
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, "deny", (f"invalid license expression: {error}",), ())
    decision, reasons = policy.evaluate_node(node)
    licenses = tuple(dict.fromkeys(str(term) for term in _terms(node)))
    return ComponentDecision(name, version, expression, decision, reasons, licenses)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Check each ``{"name", "version", "license"}`` component against ``policy``.

    Missing or malformed license expressions are denied rather than raised so
    that one bad entry cannot hide the rest of the inventory.
    """
    return GateReport(tuple(_decide_component(component, policy) for component in components))
