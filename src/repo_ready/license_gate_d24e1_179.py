"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := license_id [ "WITH" exception_id ] | "(" expression ")"

Operators are case-sensitive, as the SPDX specification requires.  Anything
the grammar does not accept -- an empty expression, unbalanced parentheses, a
stray character, or an unknown operator such as ``XOR``, ``&`` or ``and`` --
raises :class:`LicenseExpressionError`.  Callers never get a partial result.

:func:`evaluate_component` and :func:`evaluate_inventory` apply a
:class:`LicensePolicy` to dependency licenses.  Each license term is decided
on its own, by precedence:

1. ``deny`` if it is on the denylist;
2. ``review`` if it is on the copyleft-review list;
3. ``allow`` if it is on the allowlist;
4. ``deny`` otherwise (fail-closed: unknown licenses are not allowed).

A policy entry may name a bare license (``GPL-2.0-only``) or a license with
an exception (``GPL-2.0-only WITH Classpath-exception-2.0``); the exact
``WITH`` entry takes precedence over the bare license.  Identifiers match
case-insensitively.  ``OR`` takes the most favourable choice and ``AND`` the
least favourable one.  A component with a missing or malformed license is
denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "Verdict",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised for any malformed SPDX license expression."""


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
        return " AND ".join(_wrap(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand, Or) for operand in self.operands)


Node = License | And | Or


def _wrap(node: Node, parenthesize: type) -> str:
    return f"({node})" if isinstance(node, parenthesize) else str(node)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        # The catch-all ``bad`` group guarantees a match while non-space text remains.
        match = _TOKEN_RE.match(text, position)
        if match.group("bad") is not None:
            column = match.start("bad")
            raise LicenseExpressionError(f"unexpected character {text[column]!r} at position {column}")
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        token = self._advance()
        if token == "(":
            node = self._expression()
            if self._advance() != ")":
                raise LicenseExpressionError("expected ')'")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license identifier")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        return License(identifier, self._identifier(self._advance(), "exception identifier"))

    @staticmethod
    def _identifier(token: str, expected: str) -> str:
        if token in _OPERATORS or token in "()":
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


def _as_node(expression: str | Node) -> Node:
    return parse_expression(expression) if isinstance(expression, str) else expression


def satisfies(expression: str | Node, licenses: Iterable[str]) -> bool:
    """Return whether *expression* can be honoured using only *licenses*.

    *licenses* holds bare identifiers or ``"<id> WITH <exception>"`` terms.
    """
    available = {_key(term) for term in licenses}

    def check(node: Node) -> bool:
        if isinstance(node, License):
            return _key(str(node)) in available or (
                node.exception is not None and _key(node.identifier) in available
            )
        results = (check(operand) for operand in node.operands)
        return all(results) if isinstance(node, And) else any(results)

    return check(_as_node(expression))


def _key(term: str) -> str:
    return " ".join(term.split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; see the module docstring for precedence."""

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
        return cls(
            allowlist=frozenset(_key(term) for term in allowlist),
            denylist=frozenset(_key(term) for term in denylist),
            copyleft_review=frozenset(_key(term) for term in copyleft_review),
        )

    def decide(self, license_: License) -> Verdict:
        candidates = [str(license_)]
        if license_.exception is not None:
            candidates.append(license_.identifier)
        for candidate in candidates:
            key = _key(candidate)
            if key in self.denylist:
                return Verdict("deny", f"{candidate} is denylisted")
            if key in self.copyleft_review:
                return Verdict("review", f"{candidate} requires copyleft review")
            if key in self.allowlist:
                return Verdict("allow", f"{candidate} is allowlisted")
        return Verdict("deny", f"{license_} is not allowlisted")


@dataclass(frozen=True)
class Verdict:
    """A policy decision with a human-readable reason."""

    decision: str
    reason: str


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Verdict:
    """Decide *expression* under *policy*: ``OR`` picks the best, ``AND`` the worst."""
    node = _as_node(expression)
    if isinstance(node, License):
        return policy.decide(node)
    verdicts = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    return pick(verdicts, key=lambda verdict: _RANK[verdict.decision])


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The least favourable decision; ``allow`` for an empty inventory."""
        return max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        return self.status == "allow"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component mapping with ``name``, ``version`` and ``license`` keys."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", "deny", "missing license expression")
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, "deny", f"invalid license expression: {error}")
    return ComponentDecision(name, version, expression, verdict.decision, verdict.reason)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory, preserving input order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
