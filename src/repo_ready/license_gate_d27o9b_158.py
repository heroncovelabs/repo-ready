"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

Operators are case-sensitive uppercase words.  Anything else -- an unknown
operator such as ``XOR`` or a lowercase ``and``, stray symbols, unbalanced
parentheses, a dangling operator or an empty expression -- raises
:class:`LicenseExpressionError`; nothing malformed is ever silently accepted.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list of license identifiers.  An entry may also be a full ``"<license> WITH
<exception>"`` pair, which takes precedence over the bare license so that,
say, ``GPL-2.0-only`` can be denied while ``GPL-2.0-only WITH
Classpath-exception-2.0`` only needs review.  Identifiers match
case-insensitively.  Each license resolves to a :class:`Decision`:

- ``deny`` when it is on the denylist or on no list at all (fail-closed);
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist.

The denylist wins over the other lists.  ``OR`` lets the consumer pick the
most permissive operand and ``AND`` imposes the most restrictive one.
:func:`evaluate_inventory` applies a policy to every component and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component; a
component whose expression is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "And",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))"
)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally qualified by a ``WITH`` exception."""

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
        return " AND ".join(_render_operand(op) for op in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(op) for op in self.operands)


Node = License | And | Or


def _render_operand(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad"):
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} "
                f"at position {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._peek() is not None:
            raise LicenseExpressionError(f"unknown operator {self._peek()!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._term()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Node:
        token = self._next()
        if token == "(":
            node = self._expression()
            closing = self._next()
            if closing != ")":
                raise LicenseExpressionError(f"expected ')', got {closing!r}")
            return node
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        exception = self._identifier(self._next(), "exception")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in ("(", ")") or token in OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if token.upper() in OPERATORS:
            raise LicenseExpressionError(
                f"unknown operator {token!r}; operators must be uppercase"
            )
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


class Decision(Enum):
    """Policy outcome, ordered from most to least permissive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return list(Decision).index(self)


def _keys(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _keys(self.allow))
        object.__setattr__(self, "deny", _keys(self.deny))
        object.__setattr__(self, "copyleft_review", _keys(self.copyleft_review))

    def classify(self, license_: License) -> tuple[Decision, str]:
        """Return the decision for one license and the reason behind it."""
        candidates = [str(license_)]
        if license_.exception is not None:
            candidates.append(license_.identifier)
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.deny:
                return Decision.DENY, f"{candidate} is denylisted"
            if key in self.copyleft_review:
                return Decision.REVIEW, f"{candidate} requires copyleft review"
            if key in self.allow:
                return Decision.ALLOW, f"{candidate} is allowlisted"
        return Decision.DENY, f"{license_} is not in the allowlist"


@dataclass(frozen=True)
class Verdict:
    """Decision for an expression plus the per-license reasons that led to it."""

    decision: Decision
    reasons: tuple[str, ...]


def _evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return Verdict(decision, (reason,))
    verdicts = [_evaluate(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    chosen = pick(verdicts, key=lambda verdict: verdict.decision.rank)
    if isinstance(node, Or):
        return chosen
    reasons = tuple(
        reason
        for verdict in verdicts
        if verdict.decision is chosen.decision
        for reason in verdict.reasons
    )
    return Verdict(chosen.decision, reasons)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Evaluate an expression (text or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Gate outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: Decision
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate result."""

    components: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(Decision.DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(Decision.REVIEW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return all(c.decision is Decision.ALLOW for c in self.components)

    def _with(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision is decision)


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str):
        return ComponentDecision(
            name, version, "", Decision.DENY, ("missing license expression",)
        )
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, expression, Decision.DENY,
            (f"malformed license expression: {exc}",),
        )
    return ComponentDecision(
        name, version, expression, verdict.decision, verdict.reasons
    )


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Apply ``policy`` to each ``{"name", "version", "license"}`` component."""
    return GateReport(
        tuple(_decide_component(component, policy) for component in components)
    )
