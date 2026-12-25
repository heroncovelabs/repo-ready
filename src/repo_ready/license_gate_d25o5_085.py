"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar:

- ``WITH`` binds tightest and attaches an exception to a single license id;
- ``AND`` binds tighter than ``OR``;
- parentheses group and may nest arbitrarily.

Operators are case-sensitive and must be upper case.  Any malformed input --
an empty expression, unbalanced parentheses, a dangling operator, an invalid
character, a lower-case or unknown operator such as ``XOR`` -- raises
:class:`LicenseExpressionError`; nothing is ever guessed.

:func:`evaluate` decides whether an expression is satisfied by a predicate
over individual licenses (``OR`` needs one operand, ``AND`` needs all).

:func:`evaluate_inventory` checks each component of a dependency inventory
against a :class:`LicensePolicy` made of an allowlist, a denylist and a
copyleft-review list.  Every license term is classified ``allow``, ``review``
or ``deny``; a term on no list is denied (fail-closed).  A term with an
exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is first looked up
as a whole and then by its bare license id, so a policy can allow a
copyleft license only together with a specific exception.  For a component
the expression is expanded into its alternative license sets: an alternative
takes the worst decision of its terms and the component takes the best
alternative.  A missing or malformed license denies the component.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Decisions ordered from best to worst.
DECISIONS = (ALLOW, REVIEW, DENY)

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"(\s+)|([()])|([A-Za-z0-9.\-:]+\+?)|(.)", re.DOTALL)


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license id, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Conjunction:
    """All operands apply (``AND``)."""

    operands: tuple["Expression", ...]


@dataclass(frozen=True)
class Disjunction:
    """Any one operand may be chosen (``OR``)."""

    operands: tuple["Expression", ...]


Expression = Union[License, Conjunction, Disjunction]


def _tokenize(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(text):
        space, paren, word, other = match.groups()
        if other is not None:
            raise LicenseExpressionError(
                f"invalid character {other!r} at position {match.start()}"
            )
        if space is None:
            tokens.append(paren or word)
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            if token == "(":
                raise LicenseExpressionError("expected operator before '('")
            if token in OPERATORS:
                raise LicenseExpressionError(f"unexpected operator {token!r}")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def _parse_with(self) -> Expression:
        if self._peek() == "(":
            self._advance()
            expression = self._parse_or()
            if self._advance() != ")":
                raise LicenseExpressionError("expected ')'")
            return expression
        identifier = self._parse_identifier("license id")
        if self._peek() == "WITH":
            self._advance()
            return License(identifier, self._parse_identifier("exception id"))
        return License(identifier)

    def _parse_identifier(self, kind: str) -> str:
        token = self._advance()
        if token in ("(", ")") or token in OPERATORS:
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        if token.upper() in OPERATORS:
            raise LicenseExpressionError(
                f"unknown operator {token!r}; operators must be upper case"
            )
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising on any malformed input."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(text).parse()


def evaluate(expression: Expression, accepts: Callable[[License], bool]) -> bool:
    """Return whether ``expression`` is satisfied when ``accepts`` holds."""
    if isinstance(expression, License):
        return accepts(expression)
    if isinstance(expression, Conjunction):
        return all(evaluate(operand, accepts) for operand in expression.operands)
    return any(evaluate(operand, accepts) for operand in expression.operands)


def alternatives(expression: Expression) -> list[tuple[License, ...]]:
    """Expand ``expression`` into the license sets a consumer may choose."""
    if isinstance(expression, License):
        return [(expression,)]
    if isinstance(expression, Disjunction):
        return [
            choice
            for operand in expression.operands
            for choice in alternatives(operand)
        ]
    combined: list[tuple[License, ...]] = [()]
    for operand in expression.operands:
        combined = [
            prefix + tuple(term for term in choice if term not in prefix)
            for prefix in combined
            for choice in alternatives(operand)
        ]
    return combined


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).upper() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """License ids (or ``id WITH exception`` terms) per decision."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        candidates = [str(term)]
        if term.exception is not None:
            candidates.append(term.identifier)
        for candidate in candidates:
            key = candidate.upper()
            if key in self.deny:
                return DENY, f"{candidate} is denylisted"
            if key in self.allow:
                return ALLOW, f"{candidate} is allowlisted"
            if key in self.copyleft_review:
                return REVIEW, f"{candidate} is copyleft and needs review"
        return DENY, f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    licenses: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    components: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst component decision, or ``allow`` for an empty inventory."""
        worst = max(
            (DECISIONS.index(item.decision) for item in self.components), default=0
        )
        return DECISIONS[worst]

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def _decide_alternative(
    choice: tuple[License, ...], policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    verdicts = [policy.classify(term) for term in choice]
    worst = max(DECISIONS.index(decision) for decision, _ in verdicts)
    return DECISIONS[worst], tuple(reason for _, reason in verdicts)


def evaluate_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    """Decide one component; malformed or missing licenses are denied."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    raw = component.get("license")
    expression_text = raw if isinstance(raw, str) else ""
    try:
        expression = parse_expression(raw)  # type: ignore[arg-type]
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression_text, DENY, (), (f"invalid license: {error}",)
        )
    best = min(
        (
            (_decide_alternative(choice, policy), choice)
            for choice in alternatives(expression)
        ),
        key=lambda item: DECISIONS.index(item[0][0]),
    )
    (decision, reasons), choice = best
    return ComponentDecision(
        name,
        version,
        expression_text,
        decision,
        tuple(str(term) for term in choice),
        reasons,
    )


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of ``components`` against ``policy``."""
    return GateReport(
        tuple(evaluate_component(component, policy) for component in components)
    )
