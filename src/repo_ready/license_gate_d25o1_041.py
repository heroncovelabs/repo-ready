"""Evaluate SPDX license expressions and gate dependency licenses by policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser.  The
grammar, from loosest to tightest binding, is::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

Operators are the upper-case words ``AND``, ``OR`` and ``WITH``.  Anything
else in operator position (``and``, ``XOR``, ``&``, ...), unbalanced
parentheses, missing operands and trailing input all raise
:class:`LicenseExpressionError`: the parser fails closed rather than guessing.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is decided on its own:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (unknown licenses fail closed).

The lists are checked in that order, so the denylist wins over the others.
A ``license WITH exception`` term first looks up the full term (for example
``GPL-2.0-only WITH Classpath-exception-2.0``) and falls back to the bare
license when no list names the full term.  Identifiers match
case-insensitively.  ``AND`` takes the most restrictive decision of its
operands and ``OR`` the least restrictive one.

:func:`evaluate_components` applies the policy to a component inventory and
returns a :class:`LicenseGateReport` with one :class:`ComponentDecision` per
component.  A component whose license is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "Evaluation",
    "License",
    "LicenseExpressionError",
    "LicenseGateReport",
    "LicensePolicy",
    "Or",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)|(?P<bad>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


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
    """Conjunction: every operand applies."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Node, ...]


Node = License | And | Or


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "operator" or "word"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace is left
            break
        position = match.end()
        start = match.start(match.lastgroup)
        value = match.group(match.lastgroup)
        if match.lastgroup == "bad":
            raise LicenseExpressionError(f"unexpected character {value!r} at position {start}")
        kind = "operator" if value in _OPERATORS else match.lastgroup
        tokens.append(_Token(kind, value, start))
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
            self._fail_unexpected(token)
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept(self, kind: str, value: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind and token.value == value:
            self._index += 1
            return True
        return False

    def _expression(self) -> Node:
        operands = [self._and_expression()]
        while self._accept("operator", "OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._primary()]
        while self._accept("operator", "AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Node:
        if self._accept("paren", "("):
            node = self._expression()
            if not self._accept("paren", ")"):
                raise LicenseExpressionError(f"missing ')' {self._where()}")
            return node
        identifier = self._identifier("license identifier")
        if self._accept("operator", "WITH"):
            return License(identifier, self._identifier("exception identifier"))
        return License(identifier)

    def _identifier(self, what: str) -> str:
        token = self._peek()
        if token is None or token.kind != "word":
            raise LicenseExpressionError(f"expected {what} {self._where()}")
        self._index += 1
        return token.value

    def _where(self) -> str:
        token = self._peek()
        if token is None:
            return "at end of expression"
        return f"at position {token.position}, got {token.value!r}"

    def _fail_unexpected(self, token: _Token) -> None:
        if token.kind == "word":
            raise LicenseExpressionError(
                f"unknown operator {token.value!r} at position {token.position}"
            )
        raise LicenseExpressionError(f"unexpected {token.value!r} at position {token.position}")


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(expression).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(str(identifier).split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX license terms."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, source)`` for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.identifier.casefold())
        for key in keys:
            if key in self.deny:
                return "deny", "denylist"
            if key in self.copyleft_review:
                return "review", "copyleft review"
            if key in self.allow:
                return "allow", "allowlist"
        return "deny", "not allowlisted"


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the ``(term, source)`` pairs behind it."""

    decision: str
    causes: tuple[tuple[str, str], ...]


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Decide an expression (string or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        decision, source = policy.decide(node)
        return Evaluation(decision, ((str(node), source),))
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    decision = pick((result.decision for result in results), key=_RANK.__getitem__)
    causes = tuple(
        cause for result in results if result.decision == decision for cause in result.causes
    )
    return Evaluation(decision, causes)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component of the inventory."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class LicenseGateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", "deny", "missing license expression")
    try:
        evaluation = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, "deny", f"malformed license expression: {error}"
        )
    reason = "; ".join(f"{term} ({source})" for term, source in evaluation.causes)
    return ComponentDecision(name, version, expression, evaluation.decision, reason)


def evaluate_components(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> LicenseGateReport:
    """Evaluate components (mappings with ``name``, ``version``, ``license``)."""
    return LicenseGateReport(tuple(_decide_component(c, policy) for c in components))
