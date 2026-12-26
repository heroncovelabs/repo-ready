"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST using a recursive-descent parser over this
grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

Operators are case-sensitive upper case.  Anything else -- an unbalanced
parenthesis, a missing operand, an unknown operator such as ``XOR`` or ``/``,
or a ``WITH`` applied to a compound expression -- raises
:class:`LicenseExpressionError`.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Identifiers match case-insensitively; a list entry may be a bare
license (``GPL-2.0-only``) or a license with an exception
(``GPL-2.0-only WITH Classpath-exception-2.0``).  A single license resolves
as follows:

1. denylisted (bare or with its exception): ``deny``;
2. allowlisted together with its exception: ``allow``;
3. on the copyleft-review list: ``review``;
4. allowlisted: ``allow``;
5. anything else: ``deny`` (fail-closed).

``OR`` takes the most favourable option and ``AND`` the least favourable one,
ordered ``allow`` < ``review`` < ``deny``.  :func:`evaluate_inventory` applies
the policy to every component and returns a :class:`GateReport`; a component
with a missing or malformed expression is denied.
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
    "Decision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:+]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")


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
    for match in _TOKEN_RE.finditer(text):
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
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
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._term()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _term(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._expression()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')', got {self._tokens[self._pos - 1]!r}")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license")
            return node
        identifier = self._identifier(token, "license")
        exception = None
        if self._peek() == "WITH":
            self._pos += 1
            exception = self._identifier(self._next("an exception"), "exception")
        return License(identifier, exception)

    def _identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for malformed input.
    """
    return _Parser(text).parse()


@dataclass(frozen=True)
class Decision:
    """Outcome of evaluating an expression: a verdict and the reasons behind it."""

    verdict: str
    reasons: tuple[str, ...]


def _keys(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license identifiers."""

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
        return cls(_keys(allow), _keys(deny), _keys(copyleft_review))

    def decide(self, license_: License) -> Decision:
        """Resolve a single license against the policy."""
        base = license_.identifier.casefold()
        full = str(license_).casefold()
        label = str(license_)
        if base in self.deny or full in self.deny:
            return Decision(DENY, (f"{label}: denylisted",))
        if license_.exception is not None and full in self.allow:
            return Decision(ALLOW, (f"{label}: allowlisted",))
        if base in self.copyleft_review or full in self.copyleft_review:
            return Decision(REVIEW, (f"{label}: copyleft, needs review",))
        if base in self.allow:
            return Decision(ALLOW, (f"{label}: allowlisted",))
        return Decision(DENY, (f"{label}: not on allowlist",))


def _evaluate(node: Node, policy: LicensePolicy) -> Decision:
    if isinstance(node, License):
        return policy.decide(node)
    decisions = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(decisions, key=lambda decision: _RANK[decision.verdict])
    worst = max(decisions, key=lambda decision: _RANK[decision.verdict]).verdict
    reasons = tuple(
        reason for decision in decisions if decision.verdict == worst for reason in decision.reasons
    )
    return Decision(worst, reasons)


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Decision:
    """Evaluate an SPDX expression (text or AST) against ``policy``.

    Raises :class:`LicenseExpressionError` if ``expression`` is malformed.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one inventory component."""

    name: str
    expression: str
    verdict: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions for an inventory."""

    decisions: tuple[ComponentDecision, ...]

    def with_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        """Components whose verdict is ``verdict``, in inventory order."""
        return tuple(decision for decision in self.decisions if decision.verdict == verdict)

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        return max((d.verdict for d in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.status == ALLOW


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        expression = str(component.get("license") or "").strip()
        if not expression:
            decisions.append(ComponentDecision(name, expression, DENY, ("missing license",)))
            continue
        try:
            decision = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            decisions.append(
                ComponentDecision(name, expression, DENY, (f"malformed expression: {error}",))
            )
            continue
        decisions.append(ComponentDecision(name, expression, decision.verdict, decision.reasons))
    return GateReport(tuple(decisions))
