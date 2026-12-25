"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" identifier)?
    primary    := "(" expression ")" | identifier

Operators are case-sensitive, as in the SPDX specification.  Anything the
grammar does not accept -- unbalanced parentheses, a dangling or unknown
operator, stray characters, an empty expression -- raises
:class:`LicenseExpressionError`; the parser never guesses.

:func:`evaluate_inventory` checks each :class:`Component` against a
:class:`LicensePolicy`.  Every license term gets one of the :data:`VERDICTS`:

- ``deny`` if it is on the denylist (the denylist always wins);
- ``allow`` if it is on the allowlist;
- ``review`` if it is on the copyleft-review list;
- ``deny`` otherwise, so unknown licenses fail closed.

A term ``X WITH E`` is looked up as the whole ``"X WITH E"`` first and then as
``X`` alone, so a policy can allow e.g. ``GPL-2.0-only WITH
Classpath-exception-2.0`` while still reviewing plain ``GPL-2.0-only``.
Identifiers match case-insensitively.  ``AND`` takes the worst verdict of its
operands, ``OR`` the best.  A component whose expression does not parse is
denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "VERDICTS",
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

#: Verdicts ordered from best to worst.
VERDICTS: tuple[str, ...] = ("allow", "review", "deny")

_VERDICT_RANK: dict[str, int] = {verdict: rank for rank, verdict in enumerate(VERDICTS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""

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
    """Conjunction: all operands apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(op, Or) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(op) for op in self.operands)


Node = License | And | Or


def _render_operand(node: Node, needs_parens: type) -> str:
    return f"({node})" if isinstance(node, needs_parens) else str(node)


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "identifier"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r}", expression, position
            )
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), position))
        elif match.group("word"):
            word = match.group("word")
            kind = "operator" if word in _OPERATORS else "identifier"
            tokens.append(_Token(kind, word, position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise self._error("empty expression")
        node = self._parse_or()
        if self._peek() is not None:
            raise self._error(f"unexpected {self._describe(self._peek())}")
        return node

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_with()]
        while self._accept_operator("AND"):
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._parse_or()
            self._expect(")")
            if self._peek_operator("WITH"):
                raise self._error("WITH must follow a license identifier")
            return node
        identifier = self._expect("identifier")
        exception = None
        if self._accept_operator("WITH"):
            exception = self._expect("identifier")
        return License(identifier, exception)

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _peek_operator(self, operator: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "operator" and token.value == operator

    def _accept_operator(self, operator: str) -> bool:
        if self._peek_operator(operator):
            self._index += 1
            return True
        return False

    def _expect(self, kind: str) -> str:
        token = self._peek()
        if token is None or token.kind != kind:
            expected = "license identifier" if kind == "identifier" else repr(kind)
            raise self._error(f"expected {expected}, found {self._describe(token)}")
        self._index += 1
        return token.value

    def _describe(self, token: _Token | None) -> str:
        if token is None:
            return "end of expression"
        if token.kind == "identifier":
            return f"identifier {token.value!r} (missing or unknown operator?)"
        return repr(token.value)

    def _error(self, message: str) -> LicenseExpressionError:
        token = self._peek()
        position = token.position if token is not None else len(self._expression)
        return LicenseExpressionError(message, self._expression, position)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; entries are SPDX ids or ``"id WITH exception"`` terms."""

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
        """Build a policy from any iterables, normalising entries for matching."""
        return cls(_normalize_all(allowlist), _normalize_all(denylist), _normalize_all(copyleft_review))

    def license_verdict(self, term: License) -> tuple[str, str]:
        """Return ``(verdict, reason)`` for a single license term."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.identifier)
        for list_name, verdict in (
            ("denylist", "deny"),
            ("allowlist", "allow"),
            ("copyleft_review", "review"),
        ):
            entries = getattr(self, list_name)
            for candidate in candidates:
                if _normalize(candidate) in entries:
                    return verdict, f"{term}: {candidate} is on the {list_name}"
        return "deny", f"{term}: not covered by the policy"


def _normalize(term: str) -> str:
    return " ".join(term.split()).casefold()


def _normalize_all(terms: Iterable[str]) -> frozenset[str]:
    return frozenset(_normalize(term) for term in terms)


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(verdict, reasons)`` for a parsed expression under ``policy``.

    ``reasons`` lists one line per license term in expression order.
    """
    if isinstance(node, License):
        verdict, reason = policy.license_verdict(node)
        return verdict, (reason,)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    verdict = pick((verdict for verdict, _ in results), key=_VERDICT_RANK.__getitem__)
    reasons = tuple(reason for _, operand_reasons in results for reason in operand_reasons)
    return verdict, reasons


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's verdict for one component, with the reasons behind it."""

    name: str
    license: str
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate verdict."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def verdict(self) -> str:
        """The worst component verdict; ``allow`` for an empty inventory."""
        return max((d.verdict for d in self.decisions), key=_VERDICT_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        """True when no component is denied (reviews do not block)."""
        return self.verdict != "deny"

    def by_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        """Decisions with the given verdict, in inventory order."""
        return tuple(d for d in self.decisions if d.verdict == verdict)


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate every component against ``policy``; malformed expressions are denied."""
    decisions = []
    for component in components:
        try:
            verdict, reasons = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            verdict, reasons = "deny", (f"malformed license expression: {error}",)
        decisions.append(ComponentDecision(component.name, component.license, verdict, reasons))
    return GateReport(tuple(decisions))
