"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser for the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := atom ["WITH" exception_id]
    atom       := license_id | "(" expression ")"

so ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are matched
case-sensitively, as the SPDX specification requires.  Any malformed input
(empty expression, unbalanced parentheses, invalid characters, a missing or
unknown operator such as ``XOR`` or lowercase ``and``) raises
:class:`LicenseExpressionError`: the gate fails closed instead of guessing.

:func:`evaluate_expression` rates an expression against a
:class:`LicensePolicy`.  Each license resolves to one of :data:`DECISIONS`:

- ``deny``: on the denylist, or on no list at all (unknown licenses fail
  closed);
- ``review``: on the copyleft-review list and not denied;
- ``allow``: on the allowlist and neither denied nor flagged for review.

``OR`` picks the most permissive option and ``AND`` the most restrictive one.
For ``A WITH E`` the full ``"A WITH E"`` string is looked up first, so a
policy can allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while
still reviewing plain ``GPL-2.0-only``; otherwise ``A`` alone decides.
Identifiers match case-insensitively.

:func:`evaluate_inventory` applies the policy to every component of an
inventory and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component and an overall status of ``fail``
(any denial), ``review`` (any review, no denial) or ``pass``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NoReturn, Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "With",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Possible decisions, from most to least permissive.
DECISIONS = ("allow", "review", "deny")

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:\-]+\+?)|(?P<bad>\S))")
_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier such as ``MIT`` or ``GPL-2.0+``."""

    identifier: str

    def __str__(self) -> str:
        return self.identifier


@dataclass(frozen=True)
class With:
    """A license combined with an exception: ``license WITH exception``."""

    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """A conjunction: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """A disjunction: the licensee may pick any operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = Union[License, With, And, Or]


def _wrap(node: Node) -> str:
    return f"({node})" if isinstance(node, (And, Or)) else str(node)


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    end = len(expression.rstrip())
    while position < end:
        # Always matches: a non-space character remains before ``end``.
        match = _TOKEN_RE.match(expression, position)
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"invalid character {match.group('bad')!r} in license expression {expression!r}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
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
            token = self._tokens[self._index]
            if token == ")":
                self._fail("unbalanced ')'")
            self._fail(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            self._fail(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _fail(self, message: str) -> NoReturn:
        raise LicenseExpressionError(f"{message} in license expression {self._expression!r}")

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
        node = self._parse_atom()
        if self._peek() != "WITH":
            return node
        self._index += 1
        if not isinstance(node, License):
            self._fail("WITH must follow a single license identifier")
        exception = self._next("an exception identifier")
        if exception in _OPERATORS or exception in ("(", ")"):
            self._fail(f"expected an exception identifier after WITH, got {exception!r}")
        return With(node, exception)

    def _parse_atom(self) -> Node:
        token = self._next("a license identifier or '('")
        if token == "(":
            node = self._parse_or()
            if self._next("')'") != ")":
                self._fail("missing ')'")
            return node
        if token == ")" or token in _OPERATORS:
            self._fail(f"expected a license identifier, got {token!r}")
        return License(token)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"license expression must be a string, got {expression!r}")
    return _Parser(expression).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; matching is case-insensitive and the denylist wins."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowlist", _normalize(self.allowlist))
        object.__setattr__(self, "denylist", _normalize(self.denylist))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def lookup(self, identifier: str) -> str | None:
        """Return the decision for one identifier, or ``None`` if unlisted."""
        key = identifier.casefold()
        if key in self.denylist:
            return "deny"
        if key in self.copyleft_review:
            return "review"
        if key in self.allowlist:
            return "allow"
        return None


@dataclass(frozen=True)
class Evaluation:
    """The decision for an expression and the reason behind it."""

    decision: str
    reason: str


def _evaluate_license(identifier: str, policy: LicensePolicy) -> Evaluation | None:
    decision = policy.lookup(identifier)
    if decision is None:
        return None
    reasons = {
        "deny": "is on the denylist",
        "review": "requires copyleft review",
        "allow": "is on the allowlist",
    }
    return Evaluation(decision, f"{identifier} {reasons[decision]}")


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> Evaluation:
    """Evaluate an SPDX expression (string or parsed tree) against ``policy``."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return _evaluate_license(node.identifier, policy) or Evaluation(
            "deny", f"{node.identifier} is not on any policy list"
        )
    if isinstance(node, With):
        return _evaluate_license(str(node), policy) or evaluate_expression(node.license, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    return pick(results, key=lambda result: _RANK[result.decision])


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name`` and ``license``) against ``policy``.

    A component whose expression is missing or malformed is denied.
    """
    decisions = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        expression = component.get("license", "")
        try:
            result = evaluate_expression(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            result = Evaluation("deny", f"invalid license expression: {error}")
        decisions.append(ComponentDecision(name, str(expression), result.decision, result.reason))
    return GateReport(tuple(decisions))
