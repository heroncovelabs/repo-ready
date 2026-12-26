"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expression ")" | license_id

so ``WITH`` binds tightest, then ``AND``, then ``OR``, and parentheses group.
Operators are case-sensitive, as the SPDX specification requires.  Anything
the grammar does not accept -- empty input, unbalanced parentheses, a dangling
or doubled operator, stray characters, or an unknown operator such as ``XOR``
or a lowercase ``and`` -- raises :class:`LicenseExpressionError`; the parser
never guesses.

:func:`evaluate_inventory` checks components against a
:class:`LicensePolicy` made of an allowlist, a denylist and a copyleft-review
list.  Each license term gets one of the :data:`DECISIONS`: a term on the
denylist is ``deny``, on the allowlist ``allow``, on the copyleft-review list
``review``, and a term on none of them is ``deny`` (fail-closed).  A term with
an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is first looked
up in full, then by its bare license id.  ``OR`` lets the consumer pick the
best option and ``AND`` imposes the worst, so an expression's decision is the
``OR`` minimum or ``AND`` maximum of its operands in ``allow < review < deny``
order.  A component with a missing or malformed license expression is denied
with the parse error as the reason.  The gate passes when no component is
denied; components needing review are listed separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least permissive.
DECISIONS = (ALLOW, REVIEW, DENY)

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A license id, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[License, And, Or]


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

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._parse_or()
        token = self._peek()
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        if token is not None:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, got end of expression")
        self._pos += 1
        return token

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._pos += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._pos += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Expression:
        primary = self._parse_primary()
        if self._peek() != "WITH":
            return primary
        self._pos += 1
        if not isinstance(primary, License):
            raise LicenseExpressionError("WITH must follow a single license id")
        exception = self._identifier(self._next("an exception id"), "exception id")
        return License(primary.license_id, exception)

    def _parse_primary(self) -> Expression:
        token = self._next("a license id or '('")
        if token == "(":
            expression = self._parse_or()
            closing = self._peek()
            if closing is None:
                raise LicenseExpressionError("unbalanced '('")
            if closing != ")":
                raise LicenseExpressionError(f"unknown operator {closing!r}")
            self._pos += 1
            return expression
        return License(self._identifier(token, "license id"))

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind}, got {token!r}")
        if not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


def satisfies(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be complied with using only ``accepted`` terms.

    A term with an exception is accepted when its full form or its bare license
    id is in ``accepted``; ids match case-insensitively.
    """
    keys = {term.casefold() for term in accepted}
    tree = parse_expression(expression) if isinstance(expression, str) else expression

    def check(node: Expression) -> bool:
        if isinstance(node, License):
            return str(node).casefold() in keys or node.license_id.casefold() in keys
        if isinstance(node, Or):
            return any(check(op) for op in node.operands)
        return all(check(op) for op in node.operands)

    return check(tree)


@dataclass(frozen=True)
class LicensePolicy:
    """License terms sorted into allow, deny and copyleft-review lists."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(t.casefold() for t in getattr(self, name)))

    def decide_term(self, term: License) -> tuple[str, str]:
        """Return the decision and reason for a single license term."""
        candidates = [str(term)] if term.exception is None else [str(term), term.license_id]
        for candidate in candidates:
            key = candidate.casefold()
            if key in self.denylist:
                return DENY, f"{candidate} is denylisted"
            if key in self.allowlist:
                return ALLOW, f"{candidate} is allowlisted"
            if key in self.copyleft_review:
                return REVIEW, f"{candidate} is copyleft and needs review"
        return DENY, f"{term} is not in the policy"

    def decide(self, expression: str | Expression) -> tuple[str, str]:
        """Return the decision and reason for a whole license expression."""
        tree = parse_expression(expression) if isinstance(expression, str) else expression
        if isinstance(tree, License):
            return self.decide_term(tree)
        results = [self.decide(op) for op in tree.operands]
        pick = min if isinstance(tree, Or) else max
        return pick(results, key=lambda result: DECISIONS.index(result[0]))


@dataclass(frozen=True)
class ComponentDecision:
    """The policy outcome for one inventory component."""

    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate result."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)

    @property
    def passed(self) -> bool:
        return not self.denied


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one ``{"name", "version", "license"}`` component, failing closed."""
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    license_text = component.get("license")
    if not isinstance(license_text, str) or not license_text.strip():
        return ComponentDecision(name, version, "", DENY, "no license expression declared")
    try:
        decision, reason = policy.decide(license_text)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, license_text, DENY, f"malformed license expression: {error}")
    return ComponentDecision(name, version, license_text, decision, reason)


def evaluate_inventory(components: Sequence[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory against ``policy``."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
