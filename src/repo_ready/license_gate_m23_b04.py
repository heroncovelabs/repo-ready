"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser implementing::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license_id ("WITH" exception_id)? | "(" expression ")"

so ``WITH`` binds tighter than ``AND``, which binds tighter than ``OR``.
Operators are matched case-sensitively, as the SPDX specification requires;
license and exception identifiers match case-insensitively.  Anything that
does not fit the grammar -- unbalanced parentheses, a missing operand, an
unknown operator such as ``XOR`` or ``and`` -- raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks a list of components against a
:class:`LicensePolicy`.  Every license term gets one of the :data:`DECISIONS`:

- ``deny`` if it is on the denylist, or on no list at all (fail closed);
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is on the allowlist.

The lists are consulted in that order, so the denylist wins over the others.
A ``LICENSE WITH EXCEPTION`` term is first looked up as a whole (for example
``GPL-2.0-only WITH Classpath-exception-2.0``) and otherwise falls back to the
bare license.  ``AND`` takes the strictest decision of its operands and ``OR``
the most lenient one, since the consumer may pick either license.  A component
whose expression is missing or malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicenseId",
    "LicensePolicy",
    "Or",
    "With",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"(?P<paren>[()])|(?P<word>[^\s()]+)")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class LicenseId:
    """A single license identifier, e.g. ``MIT`` or ``GPL-2.0+``."""

    id: str

    def __str__(self) -> str:
        return self.id


@dataclass(frozen=True)
class With:
    """A license identifier combined with a license exception."""

    license: LicenseId
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Both operands apply."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen."""

    left: Expression
    right: Expression

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Expression = Union[LicenseId, With, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "word" or "end"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens = [
        _Token(match.lastgroup, match.group(match.lastgroup), match.start(match.lastgroup))
        for match in _TOKEN_RE.finditer(text)
    ]
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _next(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "word" and token.value == operator:
            self._index += 1
            return True
        return False

    def parse(self) -> Expression:
        expression = self._expression()
        token = self._peek()
        if token.kind == "end":
            return expression
        if token.value == ")":
            raise LicenseExpressionError(f"unbalanced ')' at position {token.position}")
        raise LicenseExpressionError(
            f"unknown operator {token.value!r} at position {token.position}"
        )

    def _expression(self) -> Expression:
        expression = self._and_expression()
        while self._accept_operator("OR"):
            expression = Or(expression, self._and_expression())
        return expression

    def _and_expression(self) -> Expression:
        expression = self._with_expression()
        while self._accept_operator("AND"):
            expression = And(expression, self._with_expression())
        return expression

    def _with_expression(self) -> Expression:
        token = self._next()
        if token.value == "(":
            expression = self._expression()
            closing = self._next()
            if closing.value != ")":
                raise LicenseExpressionError(
                    f"expected ')' at position {closing.position}, found "
                    f"{closing.value or 'end of expression'!r}"
                )
            if self._peek().value == "WITH":
                raise LicenseExpressionError(
                    f"WITH must follow a license identifier at position {self._peek().position}"
                )
            return expression
        license_id = LicenseId(self._identifier(token, _LICENSE_ID_RE, "license"))
        if self._accept_operator("WITH"):
            exception = self._identifier(self._next(), _EXCEPTION_ID_RE, "exception")
            return With(license_id, exception)
        return license_id

    @staticmethod
    def _identifier(token: _Token, pattern: re.Pattern[str], what: str) -> str:
        if token.kind == "end":
            raise LicenseExpressionError(f"expected {what} identifier at end of expression")
        if token.kind != "word" or token.value in _OPERATORS:
            raise LicenseExpressionError(
                f"expected {what} identifier at position {token.position}, found {token.value!r}"
            )
        if not pattern.fullmatch(token.value):
            raise LicenseExpressionError(
                f"invalid {what} identifier {token.value!r} at position {token.position}"
            )
        return token.value


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str) or not text.strip():
        raise LicenseExpressionError("license expression is empty")
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers and ``X WITH Y`` terms match case-insensitively."""

    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide(self, term: str) -> str | None:
        """Return the decision for a single term, or ``None`` if it is unlisted."""
        key = term.casefold()
        if key in self.deny:
            return "deny"
        if key in self.review:
            return "review"
        if key in self.allow:
            return "allow"
        return None


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> str:
    """Return the decision for a parsed expression under ``policy``."""
    if isinstance(expression, LicenseId):
        return policy.decide(expression.id) or "deny"
    if isinstance(expression, With):
        return policy.decide(str(expression)) or evaluate_expression(expression.license, policy)
    left = evaluate_expression(expression.left, policy)
    right = evaluate_expression(expression.right, policy)
    if isinstance(expression, And):
        return max(left, right, key=_RANK.__getitem__)
    return min(left, right, key=_RANK.__getitem__)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if anything is denied, ``review`` if anything needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


_REASONS = {
    "allow": "license expression satisfied by allowlist",
    "review": "copyleft license requires review",
    "deny": "license denied or not on any list",
}


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component given as a mapping with ``name`` and ``license`` keys."""
    name = str(component.get("name", "<unnamed>"))
    raw = component.get("license")
    expression = raw if isinstance(raw, str) else ""
    try:
        decision = evaluate_expression(parse_expression(expression), policy)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, "deny", f"malformed license expression: {error}")
    return ComponentDecision(name, expression, decision, _REASONS[decision])


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory, preserving input order."""
    return GateReport(tuple(evaluate_component(component, policy) for component in components))
