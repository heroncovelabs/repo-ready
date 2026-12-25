"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar (lowest to highest precedence)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ["WITH" exception-id]
    primary   := "(" or_expr ")" | license-id ["+"]

Operators are case-sensitive and must be upper case.  Anything the grammar does
not accept (unbalanced parentheses, dangling or unknown operators, illegal
characters, empty input) raises :class:`LicenseExpressionError`; nothing is
guessed.

:func:`evaluate_gate` checks a component inventory against a
:class:`LicensePolicy` and returns one :class:`ComponentDecision` per
component.  Every license term resolves to ``allow``, ``review`` (listed for
copyleft review) or ``deny`` (denylisted or not allowlisted).  ``OR`` picks the
most permissive alternative and ``AND`` the most restrictive operand.  A term
with an exception (``X WITH Y``) is matched as a whole first, then by its bare
license.  Components whose expression is missing or malformed are denied, so
the gate fails closed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "And",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "Or",
    "evaluate_gate",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Higher rank is more permissive: OR takes the maximum, AND the minimum.
_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally ``+`` (or later) and ``WITH`` an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    @property
    def license(self) -> str:
        """The license identifier including a trailing ``+`` if present."""
        return self.license_id + ("+" if self.or_later else "")

    def __str__(self) -> str:
        if self.exception is None:
            return self.license
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[LicenseTerm, And, Or]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            break  # only trailing whitespace is left
        tokens.append(match.group("paren") or match.group("word"))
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
        if self._peek() is not None:
            token = self._peek()
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self._index += 1
        return token

    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._index += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._peek() == "AND":
            self._index += 1
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() == "WITH":
            self._index += 1
            if not isinstance(node, LicenseTerm):
                raise LicenseExpressionError("WITH must follow a single license identifier")
            exception = self._next("an exception identifier")
            if exception in _OPERATORS or not _ID_RE.fullmatch(exception):
                raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
            node = LicenseTerm(node.license_id, node.or_later, exception)
        return node

    def _primary(self) -> Node:
        token = self._next("a license identifier or '('")
        if token == "(":
            node = self._or_expr()
            if self._next("')'") != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if token == ")" or token in _OPERATORS:
            raise LicenseExpressionError(f"unexpected {token!r}, expected a license identifier")
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        if not _ID_RE.fullmatch(license_id):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        return LicenseTerm(license_id, or_later)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    return _Parser(expression).parse()


def _fold(node: Node, judge: Callable[[LicenseTerm], str]) -> str:
    if isinstance(node, LicenseTerm):
        return judge(node)
    left = _fold(node.left, judge)
    right = _fold(node.right, judge)
    pick = max if isinstance(node, Or) else min
    return pick(left, right, key=_RANK.__getitem__)


def _terms(node: Node) -> list[LicenseTerm]:
    if isinstance(node, LicenseTerm):
        return [node]
    return _terms(node.left) + _terms(node.right)


def satisfies(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` can be complied with using only ``accepted`` terms.

    A term matches if its full form (``X WITH Y``) or bare license is accepted,
    case-insensitively.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = {item.lower() for item in accepted}

    def judge(term: LicenseTerm) -> str:
        keys = {str(term).lower(), term.license.lower()}
        return ALLOW if keys & accepted_keys else DENY

    return _fold(node, judge) == ALLOW


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX terms.

    Entries are bare licenses (``MIT``) or full terms with an exception
    (``GPL-2.0-only WITH Classpath-exception-2.0``), matched case-insensitively.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allowed", "denied", "copyleft_review"):
            object.__setattr__(self, field, frozenset(item.lower() for item in getattr(self, field)))

    def _lookup(self, key: str) -> str | None:
        if key in self.denied:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None

    def judge(self, term: LicenseTerm) -> str:
        """Return the verdict for one term; unlisted terms are denied."""
        verdict = None
        if term.exception is not None:
            verdict = self._lookup(str(term).lower())
        if verdict is None:
            verdict = self._lookup(term.license.lower())
        return DENY if verdict is None else verdict


@dataclass(frozen=True)
class Component:
    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    def _with(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return self._with(DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return self._with(REVIEW)

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if self.denied:
            return "fail"
        if self.needs_review:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


_REASON_PREFIX = {
    ALLOW: "allowed by",
    REVIEW: "copyleft review required for",
    DENY: "denied or not allowlisted",
}


def _decide(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, str(expression), DENY, f"invalid license expression: {error}")
    decision = _fold(node, policy.judge)
    deciding = sorted({str(term) for term in _terms(node) if policy.judge(term) == decision})
    return ComponentDecision(name, expression, decision, f"{_REASON_PREFIX[decision]}: {', '.join(deciding)}")


def evaluate_gate(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory against ``policy``.

    Components are :class:`Component` objects or mappings with ``name`` and
    ``license`` keys; a missing license is treated as a malformed expression.
    """
    decisions = []
    for component in components:
        if isinstance(component, Mapping):
            name, expression = str(component.get("name", "")), component.get("license", "")
        else:
            name, expression = component.name, component.license
        decisions.append(_decide(name, expression, policy))
    return GateReport(tuple(decisions))
