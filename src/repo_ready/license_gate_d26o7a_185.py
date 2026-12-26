"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, in which ``WITH`` binds tighter than ``AND`` and ``AND``
binds tighter than ``OR``::

    or-expression  = and-expression *( "OR" and-expression )
    and-expression = primary *( "AND" primary )
    primary        = "(" or-expression ")" / license [ "WITH" exception ]

Operators are written in all upper or all lower case.  Anything else, as well
as ``NONE`` and ``NOASSERTION``, raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` applies a :class:`LicensePolicy` to an expression:
``AND`` takes the strictest decision of its operands and ``OR`` the most
permissive one.  :func:`evaluate_inventory` does so for every component.  The
gate fails closed: unlisted, missing and malformed licenses are denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "COPYLEFT_LICENSES",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "And",
    "Component",
    "ComponentDecision",
    "Evaluation",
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

#: Decisions ordered from most permissive to strictest.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

#: Common copyleft licenses, ready to use as ``LicensePolicy.copyleft_review``.
COPYLEFT_LICENSES: tuple[str, ...] = (
    "AGPL-3.0-only",
    "AGPL-3.0-or-later",
    "CDDL-1.0",
    "CDDL-1.1",
    "EPL-1.0",
    "EPL-2.0",
    "EUPL-1.2",
    "GPL-2.0-only",
    "GPL-2.0-or-later",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "MPL-2.0",
    "OSL-3.0",
)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_NON_LICENSES = frozenset({"NONE", "NOASSERTION"})
_MAX_DEPTH = 100

_TOKEN = re.compile(r"[()]|[A-Za-z0-9.:+-]+")
_SPACE = re.compile(r"\s*")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")
_REFERENCE_PREFIX = re.compile(r"(?:DocumentRef|LicenseRef)-", re.IGNORECASE)
_REFERENCE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+", re.IGNORECASE
)
_GNU = re.compile(r"((?:agpl|gfdl|gpl|lgpl)-\d+\.\d+)(-only|-or-later)?")

#: ``(lower-cased identifier, or later, lower-cased exception)``.
_Key = tuple[str, bool, str | None]


class LicenseExpressionError(ValueError):
    """A license expression is malformed or uses an unknown operator.

    Attributes:
        expression: The rejected value.
        position: Zero-based offset of the problem in the expression.
    """

    def __init__(self, message: str, expression: object, position: int = 0) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class License:
    """One license, optionally ``+`` ("or later") and ``WITH`` an exception."""

    identifier: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        text = self.identifier + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """Any one of the operands may be chosen."""

    operands: tuple[Expression, ...]


Expression = License | And | Or


def _tokenize(expression: str) -> list[tuple[str, int]]:
    """Return ``(token, position)`` pairs, operators in upper case.

    The list ends with an empty token marking the end of the expression.
    """
    tokens: list[tuple[str, int]] = []
    position = _SPACE.match(expression).end()
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r}", expression, position
            )
        text = match.group()
        if text.upper() in _OPERATORS:
            if text not in (text.upper(), text.lower()):
                raise LicenseExpressionError(
                    f"unknown operator {text!r}: use all upper or all lower case",
                    expression,
                    position,
                )
            text = text.upper()
        tokens.append((text, position))
        position = _SPACE.match(expression, match.end()).end()
    tokens.append(("", len(expression)))
    return tokens


class _Parser:
    """Recursive-descent parser with one method per grammar rule."""

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Expression:
        if self._peek() == "":
            raise self._error("empty license expression")
        node = self._or_expression(0)
        if self._peek() != "":
            raise self._unexpected()
        return node

    def _peek(self) -> str:
        return self._tokens[self._index][0]

    def _accept(self, token: str) -> bool:
        if self._peek() != token:
            return False
        self._index += 1
        return True

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, self._tokens[self._index][1])

    def _unexpected(self) -> LicenseExpressionError:
        """Describe a token found where an operator or the end belongs."""
        token = self._peek()
        if token in _OPERATORS or token in ("(", ")"):
            return self._error(f"unexpected {token!r}")
        return self._error(f"unknown operator {token!r}: expected AND, OR or WITH")

    def _or_expression(self, depth: int) -> Expression:
        operands = [self._and_expression(depth)]
        while self._accept("OR"):
            operands.append(self._and_expression(depth))
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self, depth: int) -> Expression:
        operands = [self._primary(depth)]
        while self._accept("AND"):
            operands.append(self._primary(depth))
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self, depth: int) -> Expression:
        if self._peek() != "(":
            return self._license()
        if depth >= _MAX_DEPTH:
            raise self._error(f"parentheses nested deeper than {_MAX_DEPTH} levels")
        self._index += 1
        node = self._or_expression(depth + 1)
        if not self._accept(")"):
            raise self._error("missing ')'") if self._peek() == "" else self._unexpected()
        return node

    def _license(self) -> License:
        token = self._word("a license identifier")
        or_later = token.endswith("+")
        identifier = token[:-1] if or_later else token
        if _REFERENCE_PREFIX.match(token):
            valid = _REFERENCE.fullmatch(token) is not None
        else:
            valid = _IDENTIFIER.fullmatch(identifier) is not None
        if or_later and identifier.lower().endswith(("-only", "-or-later")):
            valid = False
        if not valid or identifier.upper() in _NON_LICENSES:
            raise self._error(f"invalid license identifier {token!r}")
        self._index += 1
        if not self._accept("WITH"):
            return License(identifier, or_later)
        exception = self._word("a license exception")
        if _IDENTIFIER.fullmatch(exception) is None or _REFERENCE_PREFIX.match(exception):
            raise self._error(f"invalid license exception {exception!r}")
        self._index += 1
        return License(identifier, or_later, exception)

    def _word(self, expected: str) -> str:
        """Return the current token, which must not be an operator or parenthesis."""
        token = self._peek()
        if token == "" or token in _OPERATORS or token in ("(", ")"):
            raise self._error(f"expected {expected}, found {token or 'end of expression'!r}")
        return token


def parse_expression(expression: str) -> Expression:
    """Parse ``expression`` into :class:`License`, :class:`And` and :class:`Or` nodes.

    Raises :class:`LicenseExpressionError` for anything but a well-formed
    expression, including values that are not strings.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string", expression)
    return _Parser(expression).parse()


def _key(term: License) -> _Key:
    """Return the lookup key of ``term``.

    Deprecated GNU identifiers equal their replacements: ``GPL-2.0`` is
    ``GPL-2.0-only`` and ``GPL-2.0+`` is ``GPL-2.0-or-later``.
    """
    identifier = term.identifier.lower()
    or_later = term.or_later
    gnu = _GNU.fullmatch(identifier)
    if gnu is not None:
        identifier = gnu.group(1)
        or_later = or_later or gnu.group(2) == "-or-later"
    return identifier, or_later, term.exception.lower() if term.exception else None


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses that are allowed, denied or need a copyleft review.

    Every entry is one license, optionally ``WITH`` an exception, matched
    case-insensitively.  The most specific entry decides: a license with an
    exception is looked up with the exception first and then without it, an
    "or later" license as such first and then as the plain version.  An
    allowlisted license with an unlisted exception needs review.  An entry
    found in several lists gets the strictest decision and a license found in
    none is denied.

    Raises ``TypeError`` when a list is a plain string and ``ValueError``
    (:class:`LicenseExpressionError` if malformed) for an invalid entry.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = ()
    _table: dict[_Key, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        table: dict[_Key, str] = {}
        # Stricter lists come later so that they override more permissive ones.
        for name, decision in (
            ("allowlist", ALLOW),
            ("copyleft_review", REVIEW),
            ("denylist", DENY),
        ):
            entries = getattr(self, name)
            if isinstance(entries, (str, bytes)):
                raise TypeError(f"{name} must be a collection of license identifiers")
            entries = tuple(entries)
            object.__setattr__(self, name, entries)
            for entry in entries:
                term = parse_expression(entry)
                if not isinstance(term, License):
                    raise ValueError(f"{name} entry must be a single license: {entry!r}")
                table[_key(term)] = decision
        object.__setattr__(self, "_table", table)

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license."""
        identifier, or_later, exception = _key(term)
        for candidate_exception in (exception, None) if exception else (None,):
            for candidate_later in (True, False) if or_later else (False,):
                decision = self._table.get((identifier, candidate_later, candidate_exception))
                if decision is None:
                    continue
                if decision == ALLOW and candidate_exception != exception:
                    return REVIEW, f"{term}: license is allowlisted but its exception is not"
                return decision, f"{term}: {_REASONS[decision]}"
        return DENY, f"{term}: not covered by the policy"


_REASONS: dict[str, str] = {
    ALLOW: "allowlisted",
    REVIEW: "copyleft license requires review",
    DENY: "denylisted",
}


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the reasons of the deciding licenses."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate(node: Expression, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return Evaluation(decision, (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    choose = max if isinstance(node, And) else min
    decision = choose((result.decision for result in results), key=DECISIONS.index)
    reasons = (
        reason for result in results if result.decision == decision for reason in result.reasons
    )
    return Evaluation(decision, tuple(dict.fromkeys(reasons)))


def evaluate_expression(expression: str, policy: LicensePolicy) -> Evaluation:
    """Evaluate ``expression`` against ``policy``.

    Raises :class:`LicenseExpressionError` when the expression is malformed.
    """
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class Component:
    """An inventory entry; ``license`` is None when none is declared."""

    name: str
    license: str | None
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component.

    Attributes:
        component: The evaluated component.
        decision: One of :data:`DECISIONS`.
        reasons: Human-readable explanations of the decision.
    """

    component: Component
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.component.name,
            "version": self.component.version,
            "license": self.component.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The strictest component decision; ``allow`` for an empty inventory."""
        return max((item.decision for item in self.decisions), key=DECISIONS.index, default=ALLOW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed; pending reviews block."""
        return self.decision == ALLOW

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        counts = {decision: 0 for decision in DECISIONS}
        for item in self.decisions:
            counts[item.decision] += 1
        return {
            "passed": self.passed,
            "decision": self.decision,
            "counts": counts,
            "components": [item.to_dict() for item in self.decisions],
        }


def _components(inventory: Mapping[str, str | None] | Iterable[Component]) -> list[Component]:
    """Normalise and validate the inventory."""
    if isinstance(inventory, Mapping):
        components = [Component(name, license_text) for name, license_text in inventory.items()]
    else:
        components = list(inventory)
    for component in components:
        if not isinstance(component, Component):
            raise TypeError("inventory must be a mapping or an iterable of Component")
        if not isinstance(component.name, str):
            raise TypeError("component name must be a string")
        if not component.name.strip():
            raise ValueError("component name must be a non-empty string")
    return components


def evaluate_inventory(
    inventory: Mapping[str, str | None] | Iterable[Component], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component of ``inventory`` against ``policy``.

    ``inventory`` maps component names to license expressions or is an
    iterable of :class:`Component`.  A missing or malformed license denies its
    component without hiding the decisions for the others.  Entries of the
    wrong type raise ``TypeError`` and empty names ``ValueError``.
    """
    decisions: list[ComponentDecision] = []
    for component in _components(inventory):
        if component.license is None:
            result = Evaluation(DENY, ("no license declared",))
        else:
            try:
                result = evaluate_expression(component.license, policy)
            except LicenseExpressionError as error:
                result = Evaluation(DENY, (f"invalid license expression: {error}",))
        decisions.append(ComponentDecision(component, result.decision, result.reasons))
    return GateReport(tuple(decisions))
