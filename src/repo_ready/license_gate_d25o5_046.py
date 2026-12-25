"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser over this
grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license-id ("WITH" exception-id)? | "(" or_expr ")"

Operators must be upper case.  Anything else - an empty expression, an
unbalanced parenthesis, a lower-case or unknown operator such as ``XOR``, a
stray character - raises :class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate` checks whether an expression is satisfied by a set of
accepted licenses.  :func:`evaluate_inventory` applies a
:class:`LicensePolicy` to every component of an inventory and returns a
:class:`GateReport` with one :class:`ComponentDecision` per component.

Each license term is classified as ``deny`` (denylisted), ``review``
(copyleft needing review), ``allow`` (allowlisted) or, when it is on no list,
``deny`` (fail-closed).  A ``X WITH Y`` term is looked up as a whole first and
falls back to its base license ``X``.  ``OR`` keeps the best option, ``AND``
the worst operand.  Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?)|(?P<bad>\S))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license term, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands must be satisfied."""

    operands: tuple[Node, ...]


@dataclass(frozen=True)
class Or:
    """At least one operand must be satisfied."""

    operands: tuple[Node, ...]


Node = License | And | Or


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:  # only trailing whitespace is left
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at offset {match.start('bad')}"
            )
        token = match.group("paren") or match.group("word")
        if token.upper() in _OPERATORS and token not in _OPERATORS:
            raise LicenseExpressionError(f"operator {token!r} must be upper case")
        tokens.append(token)
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expr()
        if self._index < len(self._tokens):
            raise LicenseExpressionError(f"expected an operator, found {self._tokens[self._index]!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, found end of expression")
        self._index += 1
        return token

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        if self._peek() == "(":
            self._index += 1
            node = self._or_expr()
            token = self._next("')'")
            if token != ")":
                raise LicenseExpressionError(f"expected ')', found {token!r}")
            if self._peek() == "WITH":
                raise LicenseExpressionError("WITH must follow a single license identifier")
            return node
        license_id = self._identifier("a license identifier")
        if self._peek() != "WITH":
            return License(license_id)
        self._index += 1
        return License(license_id, self._identifier("an exception identifier"))

    def _identifier(self, expected: str) -> str:
        token = self._next(expected)
        if token in _OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        return token


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(expression).parse()


def _key(text: str) -> str:
    return text.casefold()


def _lookup(term: License, licenses: frozenset[str]) -> bool:
    return _key(str(term)) in licenses or _key(term.license_id) in licenses


def evaluate(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether *expression* is satisfied by the *accepted* licenses.

    An accepted entry is a license identifier or a whole ``X WITH Y`` term; an
    accepted base license also satisfies any ``WITH`` exception on it.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    licenses = frozenset(_key(entry) for entry in accepted)

    def satisfied(current: Node) -> bool:
        if isinstance(current, License):
            return _lookup(current, licenses)
        if isinstance(current, And):
            return all(satisfied(operand) for operand in current.operands)
        return any(satisfied(operand) for operand in current.operands)

    return satisfied(node)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_key(entry) for entry in getattr(self, name)))

    def classify(self, term: License) -> tuple[str, str]:
        """Return the decision for one license term and the reason for it."""
        for key in (_key(str(term)), _key(term.license_id)):
            if key in self.denylist:
                return "deny", f"{term} is denylisted"
            if key in self.copyleft_review:
                return "review", f"{term} requires copyleft review"
            if key in self.allowlist:
                return "allow", f"{term} is allowlisted"
        return "deny", f"{term} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    component: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((_RANK[d.decision] for d in self.decisions), default=0)
        return ("pass", "review", "fail")[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide(node: Node, classify: Callable[[License], tuple[str, str]]) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        decision, reason = classify(node)
        return decision, (reason,)
    results = [_decide(operand, classify) for operand in node.operands]
    pick = max if isinstance(node, And) else min
    decision = pick((result[0] for result in results), key=_RANK.__getitem__)
    reasons = tuple(reason for result in results if result[0] == decision for reason in result[1])
    return decision, reasons


def evaluate_inventory(components: Mapping[str, str], policy: LicensePolicy) -> GateReport:
    """Apply *policy* to every ``{component: license expression}`` entry.

    A component whose expression does not parse is denied (fail-closed).
    Decisions are sorted by component name.
    """
    decisions = []
    for component in sorted(components):
        expression = components[component]
        try:
            decision, reasons = _decide(parse_expression(expression), policy.classify)
        except LicenseExpressionError as error:
            decision, reasons = "deny", (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(component, expression, decision, reasons))
    return GateReport(tuple(decisions))
