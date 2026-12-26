"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, loosest binding first::

    or-expression   = and-expression *( "OR" and-expression )
    and-expression  = primary *( "AND" primary )
    primary         = "(" or-expression ")" / license [ "WITH" exception ]

Operators may be all upper or all lower case.  Anything else, including mixed
case or unknown operators, raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to every component.
``AND`` takes the strictest decision of its operands and ``OR`` the most lenient
one.  A single license is decided as follows:

- identifiers match case-insensitively; ``GPL-2.0`` means ``GPL-2.0-only`` and
  ``GPL-2.0+`` means ``GPL-2.0-or-later`` (likewise for the other GNU licenses);
- the most specific policy entry wins: an entry naming the exception beats the
  bare license, and an "or later" entry beats the entry for the base version;
- a license on several lists gets the strictest decision;
- an allowlisted license with an exception the policy does not name needs review;
- a license on no list, and a missing or malformed expression, is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

__all__ = [
    "DEFAULT_COPYLEFT_REVIEW",
    "MAX_NESTING",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "Decision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Deepest accepted parenthesis nesting; keeps hostile input off the stack limit.
MAX_NESTING = 50

#: Copyleft licenses sent to review unless a policy says otherwise.
DEFAULT_COPYLEFT_REVIEW: tuple[str, ...] = (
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
_NOT_LICENSES = frozenset({"NONE", "NOASSERTION"})
_TOKEN = re.compile(r"[()]|[^\s()]+")
_ID = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_REFERENCE = re.compile(rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}")
_LICENSE = re.compile(rf"(?!(?:LicenseRef|DocumentRef)-){_ID}\+?")
_EXCEPTION = re.compile(rf"(?:DocumentRef-{_ID}:)?AdditionRef-{_ID}|{_ID}")
_GNU = re.compile(r"((?:agpl|gfdl|gpl|lgpl)-\d+(?:\.\d+)*)(\+|-only|-or-later)?")


class LicenseExpressionError(ValueError):
    """A license expression is missing, malformed or uses an unknown operator.

    Attributes:
        expression: The rejected input.
        position: Zero-based offset of the problem in the expression.
    """

    def __init__(self, message: str, expression: object, position: int = 0) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


class Decision(StrEnum):
    """Outcome of applying a policy."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"


_STRICTNESS: dict[Decision, int] = {decision: rank for rank, decision in enumerate(Decision)}


@dataclass(frozen=True)
class LicenseTerm:
    """One license identifier with an optional ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """Every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(
            str(operand) if isinstance(operand, LicenseTerm) else f"({operand})"
            for operand in self.operands
        )


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(
            f"({operand})" if isinstance(operand, OrExpression) else str(operand)
            for operand in self.operands
        )


Expression = LicenseTerm | AndExpression | OrExpression


class _Parser:
    """Recursive-descent parser over one expression."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = [(match.group(), match.start()) for match in _TOKEN.finditer(text)]
        self._index = 0
        self._depth = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", self._text)
        expression = self._or_expression()
        token, position = self._peek()
        if token == ")":
            raise self._error("unbalanced ')'", position)
        if token == "(":
            raise self._error("expected an operator before '('", position)
        if token.upper() == "WITH":
            raise self._error("WITH must directly follow a single license", position)
        if token:
            raise self._error(f"unknown operator {token!r}; expected AND, OR or WITH", position)
        return expression

    def _error(self, message: str, position: int) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._text, position)

    def _peek(self) -> tuple[str, int]:
        """Return the current token and offset; the token is ``""`` at the end."""
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return "", len(self._text)

    def _accept(self, operator: str) -> bool:
        if self._peek()[0] in (operator, operator.lower()):
            self._index += 1
            return True
        return False

    def _or_expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._accept("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._primary()]
        while self._accept("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self) -> Expression:
        _, position = self._peek()
        if not self._accept("("):
            return self._term()
        if self._depth >= MAX_NESTING:
            raise self._error(f"parentheses nested deeper than {MAX_NESTING}", position)
        self._depth += 1
        expression = self._or_expression()
        self._depth -= 1
        token, end = self._peek()
        if not self._accept(")"):
            found = repr(token) if token else "end of expression"
            raise self._error(f"expected an operator or ')' but found {found}", end)
        return expression

    def _term(self) -> LicenseTerm:
        license_id = self._identifier("license", (_REFERENCE, _LICENSE))
        if self._accept("WITH"):
            return LicenseTerm(license_id, self._identifier("exception", (_EXCEPTION,)))
        return LicenseTerm(license_id)

    def _identifier(self, kind: str, patterns: tuple[re.Pattern[str], ...]) -> str:
        token, position = self._peek()
        if not token or token in "()" or token.upper() in _OPERATORS:
            found = repr(token) if token else "end of expression"
            raise self._error(f"expected {kind} identifier but found {found}", position)
        if token.upper() in _NOT_LICENSES or not any(p.fullmatch(token) for p in patterns):
            raise self._error(f"invalid {kind} identifier {token!r}", position)
        self._index += 1
        return token


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into a tree.

    Raises :class:`LicenseExpressionError` when ``expression`` is not a string,
    is empty, or is not well formed.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string", expression)
    return _Parser(expression).parse()


def _license_keys(license_id: str) -> tuple[str, ...]:
    """Return the lookup keys of a license id, most specific first."""
    key = license_id.lower()
    gnu = _GNU.fullmatch(key)
    if gnu:
        base, suffix = gnu.groups()
        only = f"{base}-only"
        return (f"{base}-or-later", only) if suffix in ("+", "-or-later") else (only,)
    return (key, key[:-1]) if key.endswith("+") else (key,)


def _exception_key(term: LicenseTerm) -> str | None:
    return None if term.exception is None else term.exception.lower()


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses to allow, deny, or send to copyleft review.

    Every entry is one license, optionally ``WITH`` an exception.  A compound or
    malformed entry raises :class:`LicenseExpressionError`; a bare string in
    place of a collection raises ``TypeError``.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = DEFAULT_COPYLEFT_REVIEW
    _index: dict[tuple[str, str | None], Decision] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        # Later lists overwrite earlier ones, so the strictest decision wins.
        for name, decision in (
            ("allowlist", Decision.ALLOW),
            ("copyleft_review", Decision.REVIEW),
            ("denylist", Decision.DENY),
        ):
            entries = getattr(self, name)
            if isinstance(entries, (str, bytes)):
                raise TypeError(f"{name} must be a collection of license identifiers")
            entries = tuple(entries)
            object.__setattr__(self, name, entries)
            for entry in entries:
                term = parse_expression(entry)
                if not isinstance(term, LicenseTerm):
                    raise LicenseExpressionError(f"{name} entry must be a single license", entry)
                self._index[_license_keys(term.license_id)[0], _exception_key(term)] = decision

    def decide(self, expression: str | Expression) -> tuple[Decision, str]:
        """Return the decision for ``expression`` and the reason for it."""
        if not isinstance(expression, (LicenseTerm, AndExpression, OrExpression)):
            expression = parse_expression(expression)
        decision, reasons = self._decide(expression)
        return decision, "; ".join(dict.fromkeys(reasons))

    def _decide(self, expression: Expression) -> tuple[Decision, tuple[str, ...]]:
        if isinstance(expression, LicenseTerm):
            decision, reason = self._decide_term(expression)
            return decision, (reason,)
        results = [self._decide(operand) for operand in expression.operands]
        ranked = max if isinstance(expression, AndExpression) else min
        decision = ranked((result[0] for result in results), key=_STRICTNESS.__getitem__)
        deciding = [reasons for outcome, reasons in results if outcome is decision]
        if isinstance(expression, OrExpression) and decision is not Decision.DENY:
            deciding = deciding[:1]  # the first acceptable alternative is the one chosen
        return decision, tuple(reason for reasons in deciding for reason in reasons)

    def _decide_term(self, term: LicenseTerm) -> tuple[Decision, str]:
        keys = _license_keys(term.license_id)
        exception = _exception_key(term)
        for scope in dict.fromkeys((exception, None)):
            for key in keys:
                decision = self._index.get((key, scope))
                if decision is None:
                    continue
                if decision is Decision.DENY:
                    return decision, f"{term} is denylisted"
                if decision is Decision.REVIEW:
                    return decision, f"{term} requires copyleft review"
                if scope != exception:
                    return Decision.REVIEW, (
                        f"{term.license_id} is allowlisted but exception "
                        f"{term.exception} requires review"
                    )
                return decision, f"{term} is allowlisted"
        return Decision.DENY, f"{term} is not on any policy list"


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied with ``accepted`` licenses.

    An exception must be accepted explicitly, e.g. ``"Apache-2.0 WITH LLVM-exception"``.
    """
    policy = LicensePolicy(allowlist=accepted, copyleft_review=())
    return policy.decide(expression)[0] is Decision.ALLOW


@dataclass(frozen=True)
class Component:
    """An inventory entry; ``license`` is None when none was declared."""

    name: str
    license: str | None
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component and a human-readable reason."""

    component: Component
    decision: Decision
    reason: str

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-ready dict."""
        return {
            "name": self.component.name,
            "version": self.component.version,
            "license": self.component.license,
            "decision": self.decision.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> Decision:
        """The strictest component decision; ``ALLOW`` for an empty inventory."""
        return max(
            (item.decision for item in self.decisions),
            key=_STRICTNESS.__getitem__,
            default=Decision.ALLOW,
        )

    @property
    def passed(self) -> bool:
        """True only when no component is denied or awaiting review."""
        return self.decision is Decision.ALLOW

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        counts = {decision.value: 0 for decision in Decision}
        for item in self.decisions:
            counts[item.decision.value] += 1
        return {
            "passed": self.passed,
            "decision": self.decision.value,
            "counts": counts,
            "components": [item.to_dict() for item in self.decisions],
        }


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a missing or malformed license is denied."""
    if component.license is None:
        return ComponentDecision(component, Decision.DENY, "no license declared")
    try:
        decision, reason = policy.decide(parse_expression(component.license))
    except LicenseExpressionError as error:
        return ComponentDecision(component, Decision.DENY, f"invalid license expression: {error}")
    return ComponentDecision(component, decision, reason)


def evaluate_inventory(
    inventory: Mapping[str, str | None] | Iterable[Component], policy: LicensePolicy
) -> GateReport:
    """Decide every component of ``inventory``.

    ``inventory`` maps component names to license expressions or is an iterable
    of :class:`Component`; any other item raises ``TypeError``.
    """
    if isinstance(inventory, Mapping):
        components = [Component(name, expression) for name, expression in inventory.items()]
    else:
        components = list(inventory)
    for component in components:
        if not isinstance(component, Component):
            raise TypeError("inventory must be a mapping or an iterable of Component")
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
