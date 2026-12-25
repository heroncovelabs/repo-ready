"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := term ( "AND" term )*
    term       := "(" expression ")" | license [ "WITH" exception ]

Operators are matched case-sensitively, as the SPDX specification requires.
Anything else (an empty expression, unbalanced parentheses, a dangling or
unknown operator such as ``XOR`` or lowercase ``and``) raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks components against a :class:`LicensePolicy`
and returns a :class:`GateReport` with one :class:`ComponentDecision` each.
Every license leaf is decided ``deny``, ``review`` or ``allow``, in that order
of precedence: denylisted, copyleft-review, allowlisted; anything not listed
is denied (fail-closed).  A leaf with an exception is first looked up by its
full ``"<license> WITH <exception>"`` form, then by the bare license.  ``AND``
takes the strictest operand decision and ``OR`` the most lenient one.  A
component whose expression is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.+:\-]+)|(\S))")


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
class Conjunction:
    """All operands apply (``AND``)."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """Any one operand may be chosen (``OR``)."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = Union[License, Conjunction, Disjunction]


def _render_operand(operand: Expression) -> str:
    return str(operand) if isinstance(operand, License) else f"({operand})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        open_paren, close_paren, word, invalid = match.groups()
        if invalid is not None:
            raise LicenseExpressionError(f"unexpected character {invalid!r} in {text!r}")
        tokens.append(open_paren or close_paren or word)
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._expression()
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError(f"unbalanced ')' in {self._text!r}")
            if token == "(":
                raise LicenseExpressionError(f"missing operator before '(' in {self._text!r}")
            raise LicenseExpressionError(f"unknown operator {token!r} in {self._text!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._text!r}")
        self._pos += 1
        return token

    def _expression(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._term()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _term(self) -> Expression:
        token = self._advance()
        if token == "(":
            expression = self._expression()
            if self._advance() != ")":
                raise LicenseExpressionError(f"expected ')' in {self._text!r}")
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._advance()
        return License(identifier, self._identifier(self._advance(), "exception"))

    def _identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(
                f"expected {kind} identifier, got {token!r} in {self._text!r}"
            )
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(item.casefold() for item in getattr(self, name)))

    def decide(self, license_: License) -> Verdict:
        """Decide a single license leaf."""
        keys = [str(license_).casefold()]
        if license_.exception is not None:
            keys.append(license_.identifier.casefold())
        for key in keys:
            if key in self.denylist:
                return Verdict("deny", (f"{license_} is denylisted",))
            if key in self.copyleft_review:
                return Verdict("review", (f"{license_} requires copyleft review",))
            if key in self.allowlist:
                return Verdict("allow", (f"{license_} is allowlisted",))
        return Verdict("deny", (f"{license_} is not in the allowlist",))


@dataclass(frozen=True)
class Verdict:
    """A decision with the reasons that produced it."""

    decision: str
    reasons: tuple[str, ...]


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Evaluate a parsed (or textual) expression against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        return policy.decide(expression)
    verdicts = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Conjunction):
        decision = max((verdict.decision for verdict in verdicts), key=_RANK.__getitem__)
        reasons = tuple(
            reason for verdict in verdicts if verdict.decision == decision for reason in verdict.reasons
        )
        return Verdict(decision, reasons)
    return min(verdicts, key=lambda verdict: _RANK[verdict.decision])


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def outcome(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = component.get("name", "<unnamed>")
        text = (component.get("license") or "").strip()
        if not text:
            verdict = Verdict("deny", ("no license expression declared",))
        else:
            try:
                verdict = evaluate_expression(text, policy)
            except LicenseExpressionError as exc:
                verdict = Verdict("deny", (f"malformed license expression: {exc}",))
        decisions.append(ComponentDecision(name, text, verdict.decision, verdict.reasons))
    return GateReport(tuple(decisions))
