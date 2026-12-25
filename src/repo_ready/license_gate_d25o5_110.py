"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``; operators are case-sensitive)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Anything else (stray or unbalanced parentheses, a missing operand, an
unrecognised operator such as ``and``, ``XOR`` or ``/``, or an invalid
character) raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license is decided as:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise, so unlisted licenses fail closed.

A license with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
first looked up by its full ``WITH`` form, so a policy can allow the excepted
combination while still reviewing the bare license; only when the full form is
not listed does the base license decide.  ``OR`` takes the most permissive
option and ``AND`` the most restrictive one.  Identifiers match
case-insensitively.

:func:`evaluate_inventory` applies the policy to every component and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.  A
component with a missing or malformed expression is denied.  The gate passes
only when every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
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

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least permissive.
_DECISION_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"\s+|(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.:\-]*\+?)")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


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

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = License | And | Or


def _tokenize(text: str) -> list[tuple[str, int]]:
    tokens: list[tuple[str, int]] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LicenseExpressionError(
                f"invalid character {text[position]!r} at position {position}"
            )
        if match.lastgroup is not None:
            tokens.append((match.group(), position))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        if self._index < len(self._tokens):
            token, position = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' at position {position}")
            raise LicenseExpressionError(f"unknown operator {token!r} at position {position}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index][0]
        return None

    def _take(self) -> tuple[str, int]:
        if self._index >= len(self._tokens):
            raise LicenseExpressionError("unexpected end of expression")
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _identifier(self, kind: str) -> str:
        token, position = self._take()
        if token in ("(", ")") or token in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} at position {position}, got {token!r}")
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._take()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._take()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Expression:
        if self._peek() == "(":
            self._take()
            expression = self._expression()
            if self._peek() != ")":
                raise LicenseExpressionError("missing closing ')'")
            self._take()
            return expression
        identifier = self._identifier("license identifier")
        if self._peek() == "WITH":
            self._take()
            return License(identifier, self._identifier("exception identifier"))
        return License(identifier)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries may be bare identifiers or full ``WITH`` forms."""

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
        """Build a policy, normalising entries for case-insensitive lookup."""
        return cls(
            allowlist=frozenset(_normalize(entry) for entry in allowlist),
            denylist=frozenset(_normalize(entry) for entry in denylist),
            copyleft_review=frozenset(_normalize(entry) for entry in copyleft_review),
        )

    def decide(self, key: str) -> Verdict | None:
        """Return the verdict for a listed ``key``, or ``None`` if unlisted."""
        normalized = _normalize(key)
        if normalized in self.denylist:
            return Verdict(DENY, (f"{key} is denylisted",))
        if normalized in self.copyleft_review:
            return Verdict(REVIEW, (f"{key} requires copyleft review",))
        if normalized in self.allowlist:
            return Verdict(ALLOW, (f"{key} is allowlisted",))
        return None


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).casefold()


@dataclass(frozen=True)
class Verdict:
    """A decision with the reasons that produced it."""

    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Decide an expression (or its text) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        return _evaluate_license(expression, policy)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    ranks = [_DECISION_RANK[verdict.decision] for verdict in verdicts]
    if isinstance(expression, Or):
        return verdicts[ranks.index(min(ranks))]
    worst = max(ranks)
    decision = verdicts[ranks.index(worst)].decision
    reasons = tuple(
        reason
        for verdict, rank in zip(verdicts, ranks)
        if rank == worst
        for reason in verdict.reasons
    )
    return Verdict(decision, reasons)


def _evaluate_license(license_: License, policy: LicensePolicy) -> Verdict:
    if license_.exception is not None:
        verdict = policy.decide(str(license_))
        if verdict is not None:
            return verdict
    verdict = policy.decide(license_.identifier)
    if verdict is not None:
        return verdict
    return Verdict(DENY, (f"{license_.identifier} is not allowlisted",))


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if all are allowed."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide each component (a mapping with ``name`` and ``license``)."""
    decisions = []
    for component in components:
        name = component.get("name", "<unnamed>")
        expression = (component.get("license") or "").strip()
        if not expression:
            verdict = Verdict(DENY, ("missing license expression",))
        else:
            try:
                verdict = evaluate_expression(expression, policy)
            except LicenseExpressionError as error:
                verdict = Verdict(DENY, (f"malformed license expression: {error}",))
        decisions.append(ComponentDecision(name, expression, verdict.decision, verdict.reasons))
    return GateReport(tuple(decisions))
