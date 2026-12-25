"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an immutable syntax tree with a recursive-descent parser:

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := primary ("AND" primary)*
    primary   := "(" or_expr ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR``, ``WITH`` binds tightest and parentheses
group.  Operators are case-sensitive and uppercase, as SPDX requires.  Any
malformed input -- an empty expression, an unbalanced parenthesis, a dangling
operator, a lowercase or unknown operator such as ``XOR`` or ``&&`` -- raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_expression` resolves a tree against a :class:`LicensePolicy`.
Each license is ``deny`` when denylisted, ``review`` when it is on the
copyleft-review list, ``allow`` when allowlisted and ``deny`` otherwise, so an
unlisted license fails closed.  A ``WITH`` term is first looked up by its full
``"<license> WITH <exception>"`` text, then by its base license.  ``OR`` lets
the consumer pick the most permissive option and ``AND`` imposes the most
restrictive one, using the order ``allow < review < deny``.

:func:`evaluate_inventory` applies the policy to every component and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.  A
component whose license is missing or malformed is denied with the reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:\-]*\+?")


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
class AndExpression:
    """All operands apply at once."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_grouped(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpression:
    """The consumer may choose any one operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_grouped(operand) for operand in self.operands)


Expression = License | AndExpression | OrExpression


def _grouped(expression: Expression) -> str:
    if isinstance(expression, License):
        return str(expression)
    return f"({expression})"


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._position = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')' in license expression")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        if self._position < len(self._tokens):
            return self._tokens[self._position]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._position += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._position += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while self._peek() == "AND":
            self._position += 1
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._next("a license or '('")
        if token == "(":
            expression = self._parse_or()
            token = self._next("')'")
            if token != ")":
                raise LicenseExpressionError(f"unknown operator {token!r}")
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._position += 1
        exception = self._identifier(self._next("an exception"), "exception")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"invalid exception {exception!r}")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be uppercase")
        return token


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    for token in tokens:
        if token not in ("(", ")") and token not in _OPERATORS and not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid token {token!r}")
    return tokens


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any syntax error."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers match case-insensitively."""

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
        return cls(_normalize(allowlist), _normalize(denylist), _normalize(copyleft_review))

    def classify(self, license_: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        for key in (str(license_), license_.identifier):
            normalized = key.casefold()
            if normalized in self.denylist:
                return DENY, f"{license_}: denylisted"
            if normalized in self.copyleft_review:
                return REVIEW, f"{license_}: copyleft review required"
            if normalized in self.allowlist:
                return ALLOW, f"{license_}: allowlisted"
        return DENY, f"{license_}: not in allowlist"


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``expression`` and the reasons that drove it."""
    if isinstance(expression, License):
        decision, reason = policy.classify(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    reasons = tuple(reason for result in results if result[0] == decision for reason in result[1])
    return decision, reasons


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        return max((item.decision for item in self.decisions), key=_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one inventory record with ``name``, ``version`` and ``license``."""
    name = str(component.get("name", ""))
    version = component.get("version")
    version = None if version is None else str(version)
    text = component.get("license")
    if not isinstance(text, str) or not text.strip():
        return ComponentDecision(name, version, None, DENY, ("missing license",))
    try:
        expression = parse_expression(text)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, text, DENY, (f"malformed license expression: {error}",))
    decision, reasons = evaluate_expression(expression, policy)
    return ComponentDecision(name, version, str(expression), decision, reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory, keeping the input order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
