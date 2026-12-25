"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar::

    expression := and-expr ( "OR" and-expr )*
    and-expr   := with-expr ( "AND" with-expr )*
    with-expr  := license-id [ "WITH" exception-id ]
                | "(" expression ")"

``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.  The
operators are case-sensitive; license and exception identifiers match
case-insensitively.  Anything outside the grammar (an empty expression,
unbalanced parentheses, a dangling operator, an unknown operator such as
``XOR`` or ``/``) raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` answers "is this expression satisfiable with the
accepted licenses?".  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` to every component of an inventory and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.

Each license term of an expression is classified as ``allow``, ``review``
(copyleft that needs a human look) or ``deny``.  The denylist wins over the
copyleft-review list, which wins over the allowlist; unlisted licenses get
:attr:`LicensePolicy.unlisted_decision` (``deny`` by default).  A term with an
exception is first looked up as a whole (``"GPL-2.0-only WITH
Classpath-exception-2.0"``) and falls back to its license id.  ``OR`` picks
the most favourable option and ``AND`` the least favourable one.  Components
with a missing or malformed expression are denied: the gate fails closed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DENY",
    "REVIEW",
    "And",
    "Component",
    "ComponentDecision",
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

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:-]+)|(?P<other>\S))")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


@dataclass(frozen=True)
class License:
    """A license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def keys(self) -> tuple[str, ...]:
        """Normalised policy lookup keys, most specific first."""
        base = self.identifier.casefold()
        if self.exception is None:
            return (base,)
        return (f"{base} with {self.exception.casefold()}", base)

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Conjunction: every operand must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """Disjunction: one operand must be satisfied."""

    operands: tuple[Node, ...]


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(expression.rstrip()):
        if match.group("other") is not None:
            raise LicenseExpressionError(
                f"unknown operator or character {match.group('other')!r} in {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._index < len(self._tokens):
            self._fail_unexpected(self._tokens[self._index])
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected} at end of {self._expression!r}")
        self._index += 1
        return token

    def _fail_unexpected(self, token: str) -> None:
        if token == ")":
            raise LicenseExpressionError(f"unbalanced ')' in {self._expression!r}")
        if token in _OPERATORS:
            raise LicenseExpressionError(f"misplaced operator {token!r} in {self._expression!r}")
        raise LicenseExpressionError(f"unknown operator {token!r} in {self._expression!r}")

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_with()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_with(self) -> Node:
        token = self._next("a license or '('")
        if token == "(":
            node = self._parse_or()
            if self._next("')'") != ")":
                raise LicenseExpressionError(f"expected ')' in {self._expression!r}")
            if self._peek() == "WITH":
                raise LicenseExpressionError(
                    f"WITH must follow a single license id in {self._expression!r}"
                )
            return node
        identifier = self._identifier(token, "license id")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next("an exception id"), "exception id")
        return License(identifier, exception)

    def _identifier(self, token: str, kind: str) -> str:
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(
                f"expected {kind}, found {token!r} in {self._expression!r}"
            )
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a syntax tree."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"license expression must be a string, got {expression!r}")
    return _Parser(expression).parse()


def evaluate_expression(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be satisfied using only *accepted* licenses.

    An accepted entry is a license id or a ``"<license> WITH <exception>"``
    pair; a license id also accepts that license with any exception.
    """
    accepted_keys = {" ".join(entry.split()).casefold() for entry in accepted}

    def satisfied(node: Node) -> bool:
        if isinstance(node, License):
            return any(key in accepted_keys for key in node.keys())
        if isinstance(node, And):
            return all(satisfied(operand) for operand in node.operands)
        return any(satisfied(operand) for operand in node.operands)

    tree = parse_expression(expression) if isinstance(expression, str) else expression
    return satisfied(tree)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists for the gate."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    unlisted_decision: str = DENY

    def __post_init__(self) -> None:
        if self.unlisted_decision not in DECISIONS:
            raise ValueError(f"unlisted_decision must be one of {DECISIONS}")
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = getattr(self, name)
            normalised = frozenset(" ".join(entry.split()).casefold() for entry in entries)
            object.__setattr__(self, name, normalised)

    def classify(self, term: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        for key in term.keys():
            if key in self.denylist:
                return DENY, f"{term} is denylisted"
            if key in self.copyleft_review:
                return REVIEW, f"{term} is copyleft and needs review"
            if key in self.allowlist:
                return ALLOW, f"{term} is allowlisted"
        return self.unlisted_decision, f"{term} is not listed in the policy"


@dataclass(frozen=True)
class Component:
    """One inventory entry: a dependency and its declared SPDX expression."""

    name: str
    version: str = ""
    license: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's decision for one component and the reasons behind it."""

    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def decision(self) -> str:
        """The least favourable component decision (``allow`` when empty)."""
        decisions = (d.decision for d in self.decisions)
        return max(decisions, key=_DECISION_RANK.__getitem__, default=ALLOW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed outright."""
        return self.decision == ALLOW

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = policy.classify(node)
        return decision, (reason,)
    outcomes = [_decide(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    decision = pick((outcome[0] for outcome in outcomes), key=_DECISION_RANK.__getitem__)
    if isinstance(node, Or):
        # Report why the chosen option was chosen.
        reasons = next(rs for d, rs in outcomes if d == decision)
    else:
        reasons = tuple(r for d, rs in outcomes if d == decision for r in rs)
    return decision, reasons


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license or not component.license.strip():
        return ComponentDecision(component, DENY, ("no license expression declared",))
    try:
        tree = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, (f"invalid license expression: {error}",))
    decision, reasons = _decide(tree, policy)
    return ComponentDecision(component, decision, reasons)


def _as_component(entry: Component | Mapping[str, object]) -> Component:
    if isinstance(entry, Component):
        return entry
    license_value = entry.get("license")
    return Component(
        name=str(entry.get("name", "")),
        version=str(entry.get("version", "")),
        license=license_value if isinstance(license_value, str) else None,
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Apply *policy* to every component and return the gate report.

    Mapping entries use the keys ``name``, ``version`` and ``license``.
    """
    return GateReport(tuple(_decide_component(_as_component(c), policy) for c in components))
