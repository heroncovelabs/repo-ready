"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression such as ``"MIT OR (Apache-2.0 AND GPL-2.0-only WITH
Classpath-exception-2.0)"`` into a tree of :class:`License`, :class:`AndExpr`
and :class:`OrExpr` nodes with a recursive-descent parser.  Precedence follows
the SPDX specification: ``WITH`` binds tighter than ``AND``, which binds
tighter than ``OR``; parentheses override it.  Operators are case-sensitive.
Anything else -- unknown operators such as ``XOR``, stray symbols, unbalanced
parentheses, dangling operators -- raises :class:`LicenseExpressionError`.

:func:`evaluate` reduces a tree to a :class:`Decision` given a classifier for
its license terms: ``OR`` picks the best choice and ``AND`` the worst.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory.  Each component is a mapping with a non-empty string ``name`` and a
string ``license`` holding an SPDX expression.  A term is classified by its
full form (``"GPL-2.0-only WITH Classpath-exception-2.0"``) when the policy
lists it, otherwise by its bare license id; the denylist wins over the
copyleft-review list, which wins over the allowlist, and unlisted terms are
denied.  Malformed components or expressions are denied, never skipped.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum

__all__ = [
    "AndExpr",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "OrExpr",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """An SPDX expression is malformed; ``position`` is the offending offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class Decision(IntEnum):
    """Policy outcome, ordered from worst to best."""

    DENY = 0
    REVIEW = 1
    ALLOW = 2

    def __str__(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class License:
    """A single license term, optionally carrying a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpr:
    """All operands apply."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpr:
    """Any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = License | AndExpr | OrExpr


def _wrap(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "word"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace remains
            break
        start = match.start(match.lastgroup)
        text = match.group(match.lastgroup)
        if match.lastgroup == "bad":
            raise LicenseExpressionError(f"unexpected character {text!r}", start)
        if match.lastgroup == "paren":
            kind = text
        else:
            kind = "operator" if text in _OPERATORS else "word"
        tokens.append(_Token(kind, text, start))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over the grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := with_expr ("AND" with_expr)*
        with_expr := primary ("WITH" word)?
        primary   := "(" or_expr ")" | word
    """

    def __init__(self, expression: str) -> None:
        self._end = len(expression)
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            if token.kind == "word":
                raise LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
            raise LicenseExpressionError(f"unexpected {token.text!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.text == operator:
            self._index += 1
            return True
        return False

    def _expect_word(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what}, got end of expression", self._end)
        if token.kind != "word":
            raise LicenseExpressionError(f"expected {what}, got {token.text!r}", token.position)
        self._index += 1
        return token.text

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._accept_operator("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._accept_operator("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._peek()
        node = self._primary()
        if self._accept_operator("WITH"):
            if token.kind == "(" or not isinstance(node, License):
                raise LicenseExpressionError("WITH must follow a single license", token.position)
            exception = self._expect_word("license exception")
            if exception.endswith("+"):
                raise LicenseExpressionError(f"invalid exception {exception!r}", token.position)
            node = License(node.identifier, exception)
        return node

    def _primary(self) -> Node:
        token = self._peek()
        if token is not None and token.kind == "(":
            self._index += 1
            node = self._or_expr()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise LicenseExpressionError(
                    "expected ')'", self._end if closing is None else closing.position
                )
            self._index += 1
            return node
        return License(self._expect_word("license identifier"))


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise TypeError(f"expression must be a str, got {type(expression).__name__}")
    return _Parser(expression).parse()


def evaluate(node: Node, classify: Callable[[License], Decision]) -> Decision:
    """Reduce ``node``: ``OR`` takes the best operand, ``AND`` the worst."""
    if isinstance(node, License):
        return classify(node)
    decisions = [evaluate(operand, classify) for operand in node.operands]
    return max(decisions) if isinstance(node, OrExpr) else min(decisions)


def _terms(node: Node) -> list[License]:
    if isinstance(node, License):
        return [node]
    return [term for operand in node.operands for term in _terms(operand)]


def _normalize(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License terms (bare ids or ``"<id> WITH <exception>"``), matched case-insensitively."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def classify(self, term: License) -> Decision:
        """Classify one term by its full form if listed, else by its bare id."""
        full = str(term).casefold()
        listed = self.allowlist | self.denylist | self.copyleft_review
        key = full if full in listed else term.identifier.casefold()
        if key in self.denylist:
            return Decision.DENY
        if key in self.copyleft_review:
            return Decision.REVIEW
        if key in self.allowlist:
            return Decision.ALLOW
        return Decision.DENY


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one inventory component."""

    name: str
    expression: str
    decision: Decision
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions, in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is Decision.REVIEW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return all(d.decision is Decision.ALLOW for d in self.decisions)


def _decide(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, Decision.DENY, f"invalid expression: {error}")
    decision = evaluate(node, policy.classify)
    if decision is Decision.ALLOW:
        reason = "allowed by policy"
    else:
        flagged = sorted({str(t) for t in _terms(node) if policy.classify(t) is decision})
        label = "requires copyleft review" if decision is Decision.REVIEW else "denied or unlisted"
        reason = f"{label}: {', '.join(flagged)}"
    return ComponentDecision(name, expression, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of ``components`` against ``policy``."""
    decisions = []
    for index, component in enumerate(components):
        name = component.get("name") if isinstance(component, Mapping) else None
        if not isinstance(name, str) or not name.strip():
            name = f"<component {index}>"
        expression = component.get("license") if isinstance(component, Mapping) else None
        if not isinstance(expression, str):
            decisions.append(
                ComponentDecision(name, "", Decision.DENY, "missing license expression")
            )
            continue
        decisions.append(_decide(name, expression, policy))
    return GateReport(tuple(decisions))
