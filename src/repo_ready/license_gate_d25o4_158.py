"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

``AND`` binds tighter than ``OR``, parentheses override both, and the
operators are matched case-sensitively as the SPDX specification requires.
Anything else (empty input, unbalanced parentheses, dangling or unknown
operators such as ``XOR`` or ``&``) raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`.
Each license term gets one of the :data:`DECISIONS`:

- ``deny`` when it is on the denylist or on no list at all (fail-closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

A term ``ID WITH EXCEPTION`` is looked up by its full text first, so a policy
can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while still reviewing
plain ``GPL-2.0-only``; otherwise the bare license id decides.  Identifiers
match case-insensitively.  ``AND`` takes the strictest decision of its
operands and ``OR`` the most lenient one.  A component with a missing or
malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import NoReturn

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


@dataclass(frozen=True)
class License:
    """A license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """``AND`` of two or more operands: all of them apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """``OR`` of two or more operands: any one of them may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_render(operand) for operand in self.operands)


Node = License | Conjunction | Disjunction


def _render(node: Node) -> str:
    """Render an operand, parenthesising compound expressions."""
    return str(node) if isinstance(node, License) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        match = _TOKEN_RE.match(stripped, position)
        if match is None or match.group("bad") is not None:
            raise LicenseExpressionError(f"invalid character at offset {position} in {text!r}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over a token list."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._peek() is not None:
            self._fail(f"unexpected token {self._peek()!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def _fail(self, message: str) -> NoReturn:
        raise LicenseExpressionError(f"{message} in {self._text!r}")

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _primary(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            if self._next() != ")":
                self._fail("missing closing parenthesis")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        return License(identifier, self._identifier(self._next(), "exception identifier"))

    def _identifier(self, token: str | None, kind: str) -> str:
        if token is None:
            self._fail(f"expected {kind} but expression ended")
        if token in _OPERATORS or token in ("(", ")"):
            self._fail(f"expected {kind} but found {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


def evaluate(node: Node, decide: Callable[[License], str]) -> str:
    """Combine per-license decisions: ``AND`` takes the strictest, ``OR`` the most lenient."""
    if isinstance(node, License):
        return decide(node)
    decisions = [evaluate(operand, decide) for operand in node.operands]
    pick = max if isinstance(node, Conjunction) else min
    return pick(decisions, key=_RANK.__getitem__)


def _licenses(node: Node) -> list[License]:
    if isinstance(node, License):
        return [node]
    return [leaf for operand in node.operands for leaf in _licenses(operand)]


def _normalise(values: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(value.split()).casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        """Build a policy, normalising entries for case-insensitive matching."""
        return cls(_normalise(allow), _normalise(deny), _normalise(copyleft_review))

    def decide(self, license: License) -> str:
        """Return the decision for one license term (``deny`` when unlisted)."""
        for key in (str(license).casefold(), license.identifier.casefold()):
            if key in self.deny:
                return "deny"
            if key in self.copyleft_review:
                return "review"
            if key in self.allow:
                return "allow"
        return "deny"


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component.

    Attributes:
        name: Component name.
        expression: The declared license expression (trimmed).
        decision: One of :data:`DECISIONS`.
        reasons: One ``"<term>: <decision>"`` entry per license term, or the
            reason the expression could not be evaluated.
    """

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions in input order."""

    components: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((c.decision for c in self.components), key=_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        """True when every component is allowed."""
        return self.status == "pass"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "status": self.status,
            "components": [component.to_dict() for component in self.components],
        }


def _evaluate_component(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    if not expression:
        return ComponentDecision(name, expression, "deny", ("missing license expression",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", (f"malformed expression: {error}",))
    reasons = tuple(f"{leaf}: {policy.decide(leaf)}" for leaf in _licenses(node))
    return ComponentDecision(name, expression, evaluate(node, policy.decide), reasons)


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license`` keys) against ``policy``."""
    decisions = [
        _evaluate_component(
            str(component.get("name", "")).strip(),
            str(component.get("license") or "").strip(),
            policy,
        )
        for component in components
    ]
    return GateReport(tuple(decisions))
