"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for the SPDX license expression grammar: license identifiers, the ``+``
("or later") suffix, ``[DocumentRef-x:]LicenseRef-y``, ``WITH`` followed by an
exception identifier or ``[DocumentRef-x:]AdditionRef-y``, ``AND``, ``OR`` and
nested parentheses.  Precedence, tightest first, is ``+``, ``WITH``, ``AND``,
``OR``.  Operators are all upper case or all lower case; anything else is an
unknown operator.  License and exception identifiers match
case-insensitively, while ``LicenseRef``/``AdditionRef`` values are
case-sensitive.

Policy semantics, applied to each license term:

1. a matching ``deny`` entry yields ``deny``;
2. otherwise a matching ``review`` (copyleft review) entry yields ``review``,
   unless the term has an exception, the entry has none and the exact term is
   in ``allow``;
3. otherwise an exact ``allow`` entry yields ``allow``;
4. otherwise the term is unlisted and yields ``deny``.

An ``allow`` entry matches only the same license, ``+`` suffix and exception.
A ``deny`` or ``review`` entry without ``+`` or ``WITH`` also matches terms
that have them; each qualifier written in an entry narrows it.  ``AND`` takes
the most restrictive operand and ``OR`` the least restrictive one.

Deliberate limits:

- identifiers are checked for syntax only, not against the SPDX license list
  (unlisted licenses are denied);
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected;
- license versions are not ordered, and ``X+`` is not equated with
  ``X-or-later``;
- expressions are limited to :data:`MAX_EXPRESSION_LENGTH` characters and
  :data:`MAX_NESTING_DEPTH` levels of parentheses.

Malformed expressions raise :class:`LicenseExpressionError`, wrong argument
types raise ``TypeError`` and other invalid values raise ``ValueError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "Component",
    "ComponentDecision",
    "CompoundExpression",
    "ExpressionDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")
MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_TOKEN = re.compile(r"[()]|[^ \t\r\n()]+")
_IDSTRING = r"[A-Za-z0-9.\-]+"
_PLAIN_ID = re.compile(_IDSTRING)
_LICENSE_REF = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?LicenseRef-{_IDSTRING}")
_ADDITION_REF = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?AdditionRef-{_IDSTRING}")
_REF_PREFIXES = ("documentref-", "licenseref-", "additionref-")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})


class LicenseExpressionError(ValueError):
    """A malformed SPDX license expression or an unknown operator."""


def _is_identifier(value: str) -> bool:
    """Return True for a plain (non-reference) license or exception id."""
    lowered = value.lower()
    return (
        _PLAIN_ID.fullmatch(value) is not None
        and lowered not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" and optionally with an exception.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for malformed identifiers or ``+`` on a ``LicenseRef``.
    """

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.license_id, str):
            raise TypeError("license_id must be a string")
        if not isinstance(self.or_later, bool):
            raise TypeError("or_later must be a bool")
        if self.exception is not None and not isinstance(self.exception, str):
            raise TypeError("exception must be a string or None")
        is_ref = _LICENSE_REF.fullmatch(self.license_id) is not None
        if not is_ref and not _is_identifier(self.license_id):
            raise LicenseExpressionError(f"invalid license identifier: {self.license_id!r}")
        if is_ref and self.or_later:
            raise LicenseExpressionError(f"'+' cannot follow a LicenseRef: {self.license_id!r}")
        if self.exception is not None and not (
            _is_identifier(self.exception) or _ADDITION_REF.fullmatch(self.exception)
        ):
            raise LicenseExpressionError(f"invalid exception identifier: {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class CompoundExpression:
    """Two or more operands joined by ``AND`` or ``OR``.

    Raises ``TypeError`` for wrong types and ``ValueError`` for another
    operator or fewer than two operands.
    """

    operator: str
    operands: tuple[LicenseTerm | CompoundExpression, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")
        if not isinstance(self.operands, tuple) or not all(
            isinstance(operand, (LicenseTerm, CompoundExpression)) for operand in self.operands
        ):
            raise TypeError("operands must be a tuple of expressions")
        if self.operator not in ("AND", "OR"):
            raise ValueError(f"operator must be 'AND' or 'OR': {self.operator!r}")
        if len(self.operands) < 2:
            raise ValueError("a compound expression needs at least two operands")

    def __str__(self) -> str:
        parts = (
            f"({operand})" if isinstance(operand, CompoundExpression) else str(operand)
            for operand in self.operands
        )
        return f" {self.operator} ".join(parts)


def _operator(token: str | None) -> str | None:
    """Return the upper-case operator named by ``token``, if it is one."""
    for operator in ("AND", "OR", "WITH"):
        if token in (operator, operator.lower()):
            return operator
    return None


class _Parser:
    """Recursive-descent parser over the tokens of one expression."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._position = 0

    def peek(self) -> str | None:
        if self._position < len(self._tokens):
            return self._tokens[self._position]
        return None

    def _next(self) -> str:
        token = self.peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._position += 1
        return token

    def parse_or(self, depth: int) -> LicenseTerm | CompoundExpression:
        operands = [self._parse_and(depth)]
        while _operator(self.peek()) == "OR":
            self._next()
            operands.append(self._parse_and(depth))
        return operands[0] if len(operands) == 1 else CompoundExpression("OR", tuple(operands))

    def _parse_and(self, depth: int) -> LicenseTerm | CompoundExpression:
        operands = [self._parse_primary(depth)]
        while _operator(self.peek()) == "AND":
            self._next()
            operands.append(self._parse_primary(depth))
        return operands[0] if len(operands) == 1 else CompoundExpression("AND", tuple(operands))

    def _parse_primary(self, depth: int) -> LicenseTerm | CompoundExpression:
        token = self._next()
        if token == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise LicenseExpressionError(
                    f"parentheses nested deeper than {MAX_NESTING_DEPTH} levels"
                )
            node = self.parse_or(depth + 1)
            closing = self._next()
            if closing != ")":
                raise LicenseExpressionError(f"expected ')' or an operator, got {closing!r}")
            return node
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        exception = None
        if _operator(self.peek()) == "WITH":
            self._next()
            exception = self._next()
        return LicenseTerm(license_id, or_later, exception)


def parse_expression(expression: str) -> LicenseTerm | CompoundExpression:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` when ``expression`` is not a string and
    :class:`LicenseExpressionError` when it is empty, too long, nested too
    deeply or malformed.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    tokens = _TOKEN.findall(expression)
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    parser = _Parser(tokens)
    node = parser.parse_or(0)
    leftover = parser.peek()
    if leftover is not None:
        raise LicenseExpressionError(f"unknown or misplaced operator: {leftover!r}")
    return node


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each argument is a list, tuple, set or frozenset of strings such as
    ``"MIT"`` or ``"GPL-2.0-only WITH Classpath-exception-2.0"``; they are
    stored as sorted tuples without duplicates.  Any one list may be empty,
    but not all three.  An entry using ``AND`` or ``OR`` raises ``ValueError``.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    review: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "review"):
            entries = getattr(self, field)
            if not isinstance(entries, (list, tuple, set, frozenset)):
                raise TypeError(f"{field} must be a list, tuple or set of strings")
            if not all(isinstance(entry, str) for entry in entries):
                raise TypeError(f"every {field} entry must be a string")
            ordered = tuple(sorted(set(entries)))
            for entry in ordered:
                if not isinstance(parse_expression(entry), LicenseTerm):
                    raise ValueError(f"{field} entry must be a single license term: {entry!r}")
            object.__setattr__(self, field, ordered)
        if not (self.allow or self.deny or self.review):
            raise ValueError("policy must list at least one license")


def _check_decision(decision: object, reasons: object) -> None:
    if not isinstance(decision, str):
        raise TypeError("decision must be a string")
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}: {decision!r}")
    if not isinstance(reasons, tuple) or not all(isinstance(r, str) for r in reasons):
        raise TypeError("reasons must be a tuple of strings")
    if not reasons or not all(r.strip() for r in reasons):
        raise ValueError("reasons must be non-empty")


@dataclass(frozen=True)
class ExpressionDecision:
    """The decision for an expression and the term reasons that decided it."""

    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_decision(self.decision, self.reasons)


def _check_name_and_license(name: object, license_text: object) -> None:
    if not isinstance(name, str):
        raise TypeError("component name must be a string")
    if not name.strip() or not name.isprintable():
        raise ValueError(f"component name must be non-blank printable text: {name!r}")
    if not isinstance(license_text, str):
        raise TypeError(f"{name}: license must be a string")
    try:
        parse_expression(license_text)
    except LicenseExpressionError as error:
        raise LicenseExpressionError(f"{name}: {error}") from error


@dataclass(frozen=True)
class Component:
    """An inventory component: a name and its SPDX license expression.

    A malformed or empty ``license`` raises :class:`LicenseExpressionError`.
    """

    name: str
    license: str

    def __post_init__(self) -> None:
        _check_name_and_license(self.name, self.license)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one component."""

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_name_and_license(self.name, self.license)
        _check_decision(self.decision, self.reasons)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Component decisions in inventory order; must not be empty."""

    decisions: tuple[ComponentDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.decisions, tuple) or not all(
            isinstance(item, ComponentDecision) for item in self.decisions
        ):
            raise TypeError("decisions must be a tuple of ComponentDecision")
        if not self.decisions:
            raise ValueError("decisions must not be empty")

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(item.decision == "allow" for item in self.decisions)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "components": [item.to_dict() for item in self.decisions],
        }


def _key(identifier: str) -> str:
    """Return the comparison key of a license or exception identifier."""
    if _LICENSE_REF.fullmatch(identifier) or _ADDITION_REF.fullmatch(identifier):
        return identifier
    return identifier.lower()


def _exact(term: LicenseTerm) -> tuple[str, bool, str | None]:
    exception = None if term.exception is None else _key(term.exception)
    return _key(term.license_id), term.or_later, exception


def _covers(entry: LicenseTerm, term: LicenseTerm) -> bool:
    """True when a deny or review ``entry`` applies to ``term``."""
    license_id, or_later, exception = _exact(term)
    entry_id, entry_or_later, entry_exception = _exact(entry)
    return (
        entry_id == license_id
        and (not entry_or_later or or_later)
        and (entry_exception is None or entry_exception == exception)
    )


def _decide_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str]:
    def terms(entries: tuple[str, ...]) -> list[LicenseTerm]:
        parsed = (parse_expression(entry) for entry in entries)
        return [node for node in parsed if isinstance(node, LicenseTerm)]

    if any(_covers(entry, term) for entry in terms(policy.deny)):
        return "deny", f"{term} is on the denylist"
    allowed = any(_exact(entry) == _exact(term) for entry in terms(policy.allow))
    reviews = [entry for entry in terms(policy.review) if _covers(entry, term)]
    if allowed and term.exception is not None:
        reviews = [entry for entry in reviews if entry.exception is not None]
    if reviews:
        return "review", f"{term} requires copyleft review"
    if allowed:
        return "allow", f"{term} is on the allowlist"
    return "deny", f"{term} is not listed in the policy"


def _decide(
    node: LicenseTerm | CompoundExpression, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseTerm):
        decision, reason = _decide_term(node, policy)
        return decision, (reason,)
    results = [_decide(operand, policy) for operand in node.operands]
    choose = max if node.operator == "AND" else min
    decision = choose((result[0] for result in results), key=_RANK.__getitem__)
    reasons = dict.fromkeys(
        reason for outcome, found in results if outcome == decision for reason in found
    )
    return decision, tuple(reasons)


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionDecision:
    """Evaluate one SPDX expression against ``policy``.

    Raises ``TypeError`` for wrong argument types and
    :class:`LicenseExpressionError` for a malformed or empty expression.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return ExpressionDecision(*_decide(parse_expression(expression), policy))


def evaluate_components(
    components: list[Component] | tuple[Component, ...], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component against ``policy``, keeping inventory order.

    ``components`` is a non-empty list or tuple of :class:`Component`; an empty
    inventory raises ``ValueError`` so that the gate cannot pass vacuously.
    Wrong types raise ``TypeError``.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of Component")
    if not all(isinstance(component, Component) for component in components):
        raise TypeError("every component must be a Component")
    if not components:
        raise ValueError("components must not be empty")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decisions = []
    for component in components:
        result = evaluate_expression(component.license, policy)
        decisions.append(
            ComponentDecision(component.name, component.license, result.decision, result.reasons)
        )
    return GateReport(tuple(decisions))
