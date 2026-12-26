"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX precedence rules (``WITH`` binds tighter than ``AND``, which binds tighter
than ``OR``; parentheses group)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := license_id | "(" expression ")"

Operators are case-sensitive.  Anything else in operator position (``XOR``,
``and``, ``&``, ...), unbalanced parentheses, or a dangling operator raises
:class:`LicenseExpressionError`; nothing is ever guessed.

:func:`evaluate_expression` scores an expression against a
:class:`LicensePolicy`.  Each license resolves to one of :data:`VERDICTS`:

- ``deny``: on the denylist, or on no list at all (fail-closed);
- ``review``: on the copyleft-review list;
- ``allow``: on the allowlist.

The denylist wins over the review list, which wins over the allowlist.  ``OR``
takes the most permissive option, ``AND`` the most restrictive term.  A
``WITH`` term is first looked up as the full ``"<license> WITH <exception>"``
string, so a policy can allow a specific exception, and otherwise falls back to
the base license.  Matching is case-insensitive.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one :class:`ComponentDecision`
per component.  A component with a missing or malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "VERDICTS",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseDecision",
    "LicenseExpressionError",
    "LicensePolicy",
    "OrExpression",
    "WithException",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Verdicts ordered from most permissive to most restrictive.
VERDICTS: tuple[str, ...] = ("allow", "review", "deny")

_VERDICT_RANK: dict[str, int] = {verdict: rank for rank, verdict in enumerate(VERDICTS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license identifier, e.g. ``MIT`` or ``GPL-2.0+``."""

    identifier: str

    def __str__(self) -> str:
        return self.identifier


@dataclass(frozen=True)
class WithException:
    """A license with an exception, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All terms apply."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class OrExpression:
    """Any one option may be chosen."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = License | WithException | AndExpression | OrExpression


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "word" or "end"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace is left
            break
        kind = match.lastgroup or ""
        start = match.start(kind)
        if kind == "bad":
            raise LicenseExpressionError(
                f"unexpected character {match.group(kind)!r}", expression, start
            )
        tokens.append(_Token(kind, match.group(kind), start))
        position = match.end()
    tokens.append(_Token("end", "", len(expression)))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Expression:
        if self._peek().kind == "end":
            raise self._error("empty expression")
        node = self._parse_or()
        token = self._peek()
        if token.kind != "end":
            if token.text == ")":
                raise self._error("unbalanced ')'")
            raise self._error(f"unknown operator {token.text!r}")
        return node

    def _parse_or(self) -> Expression:
        node = self._parse_and()
        while self._accept_operator("OR"):
            node = OrExpression(node, self._parse_and())
        return node

    def _parse_and(self) -> Expression:
        node = self._parse_with()
        while self._accept_operator("AND"):
            node = AndExpression(node, self._parse_with())
        return node

    def _parse_with(self) -> Expression:
        if self._peek().text == "(":
            self._advance()
            node = self._parse_or()
            if self._peek().text != ")":
                raise self._error("expected ')'")
            self._advance()
            if self._peek().text == "WITH":
                raise self._error("WITH must follow a license identifier")
            return node
        license_ = License(self._expect_identifier("license identifier"))
        if self._accept_operator("WITH"):
            return WithException(license_, self._expect_identifier("exception identifier"))
        return license_

    def _expect_identifier(self, what: str) -> str:
        token = self._peek()
        if token.kind != "word" or token.text in _OPERATORS:
            found = repr(token.text) if token.kind != "end" else "end of expression"
            raise self._error(f"expected {what}, found {found}")
        self._advance()
        return token.text

    def _accept_operator(self, operator: str) -> bool:
        if self._peek().text == operator:
            self._advance()
            return True
        return False

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> None:
        self._index += 1

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, self._peek().position)


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if invalid."""
    return _Parser(expression).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers may also be full ``"<license> WITH <exception>"`` terms."""

    allow: frozenset[str]
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def lookup(self, identifier: str) -> str | None:
        """Return the verdict for one identifier, or ``None`` if it is on no list."""
        key = identifier.casefold()
        if key in self.deny:
            return "deny"
        if key in self.copyleft_review:
            return "review"
        if key in self.allow:
            return "allow"
        return None


@dataclass(frozen=True)
class LicenseDecision:
    """The verdict for an expression and the reason that decided it."""

    verdict: str
    reason: str


def _decide_license(license_: License, policy: LicensePolicy) -> LicenseDecision:
    verdict = policy.lookup(license_.identifier)
    if verdict is None:
        return LicenseDecision("deny", f"{license_} is not on any policy list")
    labels = {"allow": "is allowlisted", "review": "requires copyleft review", "deny": "is denylisted"}
    return LicenseDecision(verdict, f"{license_} {labels[verdict]}")


def evaluate_expression(expression: str | Expression, policy: LicensePolicy) -> LicenseDecision:
    """Evaluate an expression (string or parsed AST) against ``policy``.

    Raises :class:`LicenseExpressionError` for a malformed string expression.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return _decide_license(node, policy)
    if isinstance(node, WithException):
        if policy.lookup(str(node)) is not None:
            return _decide_license(License(str(node)), policy)
        return _decide_license(node.license, policy)
    left = evaluate_expression(node.left, policy)
    right = evaluate_expression(node.right, policy)
    if isinstance(node, OrExpression):
        return min(left, right, key=lambda decision: _VERDICT_RANK[decision.verdict])
    return max(left, right, key=lambda decision: _VERDICT_RANK[decision.verdict])


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component."""

    name: str
    expression: str
    verdict: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions; the gate passes only if nothing is denied."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.verdict != "deny" for decision in self.decisions)

    def by_verdict(self, verdict: str) -> tuple[ComponentDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.verdict == verdict)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license`` keys) against ``policy``."""
    decisions: list[ComponentDecision] = []
    for component in components:
        name = component.get("name", "<unnamed>")
        expression = (component.get("license") or "").strip()
        if not expression:
            decisions.append(ComponentDecision(name, expression, "deny", "no license declared"))
            continue
        try:
            decision = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            decisions.append(ComponentDecision(name, expression, "deny", f"invalid expression: {error}"))
            continue
        decisions.append(ComponentDecision(name, expression, decision.verdict, decision.reason))
    return GateReport(tuple(decisions))
