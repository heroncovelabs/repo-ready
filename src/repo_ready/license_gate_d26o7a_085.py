"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over the
grammar::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception_id)?
    primary   := license_id | "(" or_expr ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators are matched case-sensitively as SPDX requires.  Anything else -- an
unbalanced parenthesis, a dangling operator, an unknown operator such as
``XOR`` or ``&``, lowercase ``and`` -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` decides an expression against a
:class:`LicensePolicy`.  Each license term is ``deny`` when denylisted (the
denylist wins over every other list), ``allow`` when allowlisted, ``review``
when listed as copyleft needing review and ``deny`` when it is in no list, so
unknown licenses fail closed.  A ``WITH`` term is looked up as the full
``"License WITH Exception"`` string first and falls back to its base license.
``OR`` lets the consumer pick the least restrictive operand and ``AND``
imposes the most restrictive one, in the order ``allow < review < deny``.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A component with a missing or
malformed license expression is denied with the parse error as its reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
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

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}
_LISTING = {ALLOW: "allowlisted", REVIEW: "copyleft review", DENY: "denylisted"}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression cannot be parsed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally carrying a ``WITH`` exception."""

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

    def __str__(self) -> str:
        return " AND ".join(_grouped(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: the consumer may choose any operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_grouped(operand) for operand in self.operands)


Expression = License | And | Or


def _grouped(node: Expression) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            offending = text[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} in {text!r}"
            )
        tokens.append(match.group(match.lastindex))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError(
                    f"unbalanced ')' in {self._text!r}"
                )
            raise LicenseExpressionError(
                f"unknown operator or unexpected token {token!r} in {self._text!r}"
            )
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(
                f"expected {expected} but expression ended in {self._text!r}"
            )
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        node = self._primary()
        if self._peek() == "WITH":
            self._index += 1
            if not isinstance(node, License):
                raise LicenseExpressionError(
                    f"WITH must follow a single license identifier in {self._text!r}"
                )
            exception = self._identifier("an exception identifier after WITH")
            node = License(node.identifier, exception)
        return node

    def _primary(self) -> Expression:
        if self._peek() == "(":
            self._index += 1
            node = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError(
                    f"expected ')' before {self._tokens[self._index - 1]!r} "
                    f"in {self._text!r}"
                )
            return node
        return License(self._identifier("a license identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(
                f"expected {expected} but found {token!r} in {self._text!r}"
            )
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


def _normalized(entries: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(entry.split()).casefold() for entry in entries)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists consulted by the gate; matching is case-insensitive."""

    allowlist: frozenset[str]
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowlist: Iterable[str],
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowlist", _normalized(allowlist))
        object.__setattr__(self, "denylist", _normalized(denylist))
        object.__setattr__(self, "copyleft_review", _normalized(copyleft_review))

    def classify(self, term: str) -> str | None:
        """Return the decision for ``term`` or ``None`` when it is unlisted."""
        key = term.casefold()
        if key in self.denylist:
            return DENY
        if key in self.allowlist:
            return ALLOW
        if key in self.copyleft_review:
            return REVIEW
        return None


@dataclass(frozen=True)
class Verdict:
    """The decision for an expression and the license terms that drove it."""

    decision: str
    reasons: tuple[str, ...]


def _decide_license(node: License, policy: LicensePolicy) -> Verdict:
    lookups = [str(node)]
    if node.exception is not None:
        lookups.append(node.identifier)
    for term in lookups:
        decision = policy.classify(term)
        if decision is not None:
            return Verdict(decision, (f"{node}: {_LISTING[decision]}",))
    return Verdict(DENY, (f"{node}: not in any policy list",))


def evaluate_expression(
    expression: str | Expression, policy: LicensePolicy
) -> Verdict:
    """Decide a parsed or textual SPDX expression against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return _decide_license(node, policy)
    verdicts = [evaluate_expression(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        return min(verdicts, key=lambda verdict: _SEVERITY[verdict.decision])
    decision = max((verdict.decision for verdict in verdicts), key=_SEVERITY.__getitem__)
    reasons = tuple(
        reason
        for verdict in verdicts
        if verdict.decision == decision
        for reason in verdict.reasons
    )
    return Verdict(decision, reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component."""

    name: str
    version: str | None
    expression: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    components: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        return max(
            (component.decision for component in self.components),
            key=_SEVERITY.__getitem__,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return self.status == ALLOW


def _decide_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    name = str(component.get("name", "<unnamed>"))
    version = component.get("version")
    version = None if version is None else str(version)
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, None, DENY, ("no license declared",))
    try:
        verdict = evaluate_expression(expression, policy)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, DENY, (f"malformed expression: {error}",)
        )
    return ComponentDecision(
        name, version, expression, verdict.decision, verdict.reasons
    )


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) in order."""
    return GateReport(tuple(_decide_component(item, policy) for item in components))
