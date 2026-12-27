"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX precedence rules: ``WITH`` binds tightest, then ``AND``,
then ``OR``, and parentheses group.  ``WITH`` attaches a license exception to
a single license identifier.  Operators are case-sensitive; anything that is
not ``AND``, ``OR`` or ``WITH`` where an operator is expected (``and``,
``XOR``, ``&``, ...), as well as empty input, unbalanced parentheses and
dangling operators, raises :class:`SpdxExpressionError`.

:func:`evaluate_expression` scores a parsed expression against a
:class:`LicensePolicy`.  Every license term gets one of the :data:`DECISIONS`:

- ``deny``: the license is denylisted, is not on the allowlist, or carries an
  exception the policy does not accept (fail-closed);
- ``review``: the license is on the copyleft-review list and needs a human;
- ``allow``: the license is allowlisted.

``OR`` lets the consumer pick the best option and ``AND`` imposes the worst,
so an ``OR`` takes the least severe decision of its operands and an ``AND``
the most severe one.  License identifiers and exceptions match
case-insensitively.

:func:`evaluate_inventory` applies the policy to a list of component records
(``name``, optional ``version`` and ``license``) and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.  A
missing license or a malformed expression denies the component.  The gate
``status`` is ``fail`` when any component is denied, ``review`` when any needs
review and ``pass`` otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)
_SEVERITY = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)|(?P<bad>\S))"
)


class SpdxExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple["Expression", ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    operands: tuple["Expression", ...]

    def __str__(self) -> str:
        return " OR ".join(_render(operand, None) for operand in self.operands)


Expression = Union[License, And, Or]


def _render(node: Expression, parenthesize: type | None) -> str:
    text = str(node)
    return f"({text})" if parenthesize is not None and isinstance(node, parenthesize) else text


def _tokenize(text: str) -> list[str]:
    tokens = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace is left
            break
        if match.group("bad") is not None:
            raise SpdxExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self) -> str | None:
        token = self._peek()
        self._index += 1
        return token

    def parse(self) -> Expression:
        node = self._or_expression()
        token = self._peek()
        if token == ")":
            raise SpdxExpressionError("unbalanced ')'")
        if token == "WITH":
            raise SpdxExpressionError("'WITH' must follow a single license identifier")
        if token is not None:
            raise SpdxExpressionError(f"unknown operator {token!r}")
        return node

    def _or_expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            node = self._or_expression()
            if self._next() != ")":
                raise SpdxExpressionError("missing ')'")
            return node
        identifier = self._identifier(token, "license identifier")
        if self._peek() != "WITH":
            return License(identifier)
        self._next()
        return License(identifier, self._identifier(self._next(), "exception identifier"))

    @staticmethod
    def _identifier(token: str | None, expected: str) -> str:
        if token is None:
            raise SpdxExpressionError(f"expected {expected}, got end of expression")
        if token in ("(", ")") or token in _OPERATORS:
            raise SpdxExpressionError(f"expected {expected}, got {token!r}")
        if token.upper() in _OPERATORS:
            raise SpdxExpressionError(f"unknown operator {token!r}; operators are uppercase")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`SpdxExpressionError`."""
    if not isinstance(text, str) or not text.strip():
        raise SpdxExpressionError("empty license expression")
    return _Parser(_tokenize(text)).parse()


def _folded(values: Iterable[str]) -> frozenset[str]:
    return frozenset(value.casefold() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _folded(getattr(self, name)))


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str


def _evaluate_license(node: License, policy: LicensePolicy) -> Verdict:
    key = node.identifier.casefold()
    if key in policy.denylist:
        return Verdict(DENY, f"{node.identifier} is denylisted")
    if node.exception is not None and node.exception.casefold() not in policy.allowed_exceptions:
        return Verdict(DENY, f"exception {node.exception} is not allowed")
    if key in policy.copyleft_review:
        return Verdict(REVIEW, f"{node} requires copyleft review")
    if key in policy.allowlist:
        return Verdict(ALLOW, f"{node} is allowlisted")
    return Verdict(DENY, f"{node.identifier} is not on the allowlist")


def evaluate_expression(node: Expression, policy: LicensePolicy) -> Verdict:
    """Return the policy verdict for a parsed expression."""
    if isinstance(node, License):
        return _evaluate_license(node, policy)
    verdicts = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    return pick(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    expression: str | None
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    components: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        decisions = {component.decision for component in self.components}
        if DENY in decisions:
            return "fail"
        if REVIEW in decisions:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, None, DENY, "no license declared")
    try:
        verdict = evaluate_expression(parse_expression(expression), policy)
    except SpdxExpressionError as error:
        return ComponentDecision(name, version, expression, DENY, f"invalid expression: {error}")
    return ComponentDecision(name, version, expression, verdict.decision, verdict.reason)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory against ``policy``."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
