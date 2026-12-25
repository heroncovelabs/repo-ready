"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license ["WITH" exception] | "(" expression ")"

Operators are case-sensitive.  Anything else -- stray characters, unbalanced
parentheses, a missing operand or an unknown operator such as ``XOR`` or a
lowercase ``and`` -- raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component's expression against a
:class:`LicensePolicy` and yields one :class:`ComponentDecision` per component.
A single license term is decided as follows (identifiers match
case-insensitively, and a ``WITH`` term is first looked up as the whole
``"<license> WITH <exception>"`` string, then as its base license):

1. on the denylist: ``deny``;
2. on the allowlist: ``allow``;
3. on the copyleft-review list: ``review``;
4. otherwise: ``deny`` (fail-closed for unknown licenses).

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient one.  A component whose expression is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "DEFAULT_COPYLEFT_LICENSES",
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

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

DEFAULT_COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CDDL-1.0",
        "EPL-1.0",
        "EPL-2.0",
        "EUPL-1.2",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
    }
)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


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
    """All operands apply."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = License | And | Or


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def parse(self) -> Node:
        node = self._expression()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception"), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    tokens = _tokenize(text)
    if not tokens:
        raise LicenseExpressionError("empty license expression")
    return _Parser(tokens).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX identifiers."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = DEFAULT_COPYLEFT_LICENSES

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.identifier.casefold())
        for key in keys:
            for decision, names, label in (
                ("deny", self.deny, "denylist"),
                ("allow", self.allow, "allowlist"),
                ("review", self.copyleft_review, "copyleft-review list"),
            ):
                if key in {name.casefold() for name in names}:
                    return decision, f"{term} is on the {label}"
        return "deny", f"{term} is not on the allowlist"


def evaluate_expression(node: Node, policy: LicensePolicy) -> tuple[str, list[str]]:
    """Return the decision for a parsed expression and the reasons behind it."""
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return decision, [reason]
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    decision = pick((result[0] for result in results), key=_DECISION_RANK.__getitem__)
    reasons = [reason for result in results if result[0] == decision for reason in result[1]]
    return decision, reasons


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
    """Per-component decisions; the gate passes only if every one is ``allow``."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        return max(
            (item.decision for item in self.decisions),
            key=_DECISION_RANK.__getitem__,
            default="allow",
        )

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide each ``{"name", "version", "license"}`` component against ``policy``."""
    decisions = []
    for component in components:
        expression = component.get("license") or ""
        try:
            decision, reasons = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reasons = "deny", [f"invalid license expression: {error}"]
        decisions.append(
            ComponentDecision(
                name=component.get("name", ""),
                version=component.get("version", ""),
                expression=expression,
                decision=decision,
                reasons=tuple(reasons),
            )
        )
    return GateReport(tuple(decisions))
