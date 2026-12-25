"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser that
follows the SPDX grammar:

- ``WITH`` binds tightest and attaches an exception to a single license;
- ``AND`` binds tighter than ``OR``;
- parentheses group sub-expressions and may nest arbitrarily.

Operators are matched case-sensitively (as the SPDX specification requires);
license and exception identifiers match case-insensitively.  Anything that
does not fit the grammar -- an unknown operator such as ``XOR`` or ``and``,
a stray character, an unbalanced parenthesis, a dangling operator -- raises
:class:`LicenseExpressionError`.  Nothing malformed is ever accepted.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy` made of an allowlist, a denylist and a copyleft-review
list.  Every license term is ``allow``, ``review`` or ``deny`` (a term on no
list is denied, fail-closed); ``OR`` picks the best operand and ``AND`` the
worst.  Each component gets a :class:`ComponentDecision` stating the decision,
the licenses it relies on and why; a malformed or missing license is denied.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence, Union

__all__ = [
    "LicenseExpressionError",
    "License",
    "And",
    "Or",
    "Expression",
    "Decision",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

OPERATORS = ("AND", "OR", "WITH")

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.\-:]+\+?))")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple["Expression", ...]

    def __str__(self) -> str:
        return " AND ".join(_group(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    operands: tuple["Expression", ...]

    def __str__(self) -> str:
        return " OR ".join(_group(operand) for operand in self.operands)


Expression = Union[License, And, Or]


def _group(expression: Expression) -> str:
    return str(expression) if isinstance(expression, License) else f"({expression})"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped_end = len(text.rstrip())
    while position < stripped_end:
        match = _TOKEN_RE.match(text, position)
        if match is None or match.end() == position:
            offending = text[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} at position {position}"
            )
        tokens.append(match.group("paren") or match.group("word"))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for the SPDX license expression grammar::

        or_expr   := and_expr ("OR" and_expr)*
        and_expr  := primary ("AND" primary)*
        primary   := "(" or_expr ")" | license ["WITH" exception]
    """

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expr()
        if self._peek() is not None:
            token = self._peek()
            if token == ")":
                raise LicenseExpressionError("unbalanced ')'")
            raise LicenseExpressionError(f"unknown operator {token!r}")
        return expression

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._index += 1
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._index += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Expression:
        token = self._next()
        if token == "(":
            expression = self._or_expr()
            if self._peek() != ")":
                raise LicenseExpressionError("missing ')'")
            self._index += 1
            return expression
        identifier = self._identifier(token, "license")
        if self._peek() != "WITH":
            return License(identifier)
        self._index += 1
        exception = self._identifier(self._next(), "exception")
        if exception.endswith("+"):
            raise LicenseExpressionError(f"invalid exception {exception!r}")
        return License(identifier, exception)

    @staticmethod
    def _identifier(token: str, kind: str) -> str:
        if token in OPERATORS or token in ("(", ")"):
            raise LicenseExpressionError(f"expected {kind} identifier, got {token!r}")
        return token


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising LicenseExpressionError if malformed."""
    if not isinstance(text, str):
        raise LicenseExpressionError(f"expression must be a string, got {type(text).__name__}")
    return _Parser(_tokenize(text)).parse()


def evaluate_expression(
    expression: Expression | str, is_acceptable: Callable[[License], bool]
) -> bool:
    """Return whether the expression is satisfiable when each license is judged by ``is_acceptable``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        return is_acceptable(expression)
    results = (evaluate_expression(operand, is_acceptable) for operand in expression.operands)
    return all(results) if isinstance(expression, And) else any(results)


class Decision(enum.IntEnum):
    """Policy outcome, ordered from best to worst."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2

    @property
    def label(self) -> str:
        return self.name.lower()


def _normalize(names: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(name.split()).casefold() for name in names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers.

    Entries may be bare identifiers (``GPL-2.0-only``) or a license with its
    exception (``GPL-2.0-only WITH Classpath-exception-2.0``); the more
    specific entry wins.  Within one entry the denylist beats the review list,
    which beats the allowlist.  Licenses on no list are denied.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize(self.allow))
        object.__setattr__(self, "deny", _normalize(self.deny))
        object.__setattr__(self, "copyleft_review", _normalize(self.copyleft_review))

    def judge(self, license: License) -> tuple[Decision, str]:
        """Return the decision for one license term and the reason for it."""
        keys = [str(license).casefold()]
        if license.exception is not None:
            keys.append(license.identifier.casefold())
        for key in keys:
            if key in self.deny:
                return Decision.DENY, f"{license} is on the denylist"
            if key in self.copyleft_review:
                return Decision.REVIEW, f"{license} requires copyleft review"
            if key in self.allow:
                return Decision.ALLOW, f"{license} is allowed"
        return Decision.DENY, f"{license} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: Decision
    licenses: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "expression": self.expression,
            "decision": self.decision.label,
            "licenses": list(self.licenses),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate outcome."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> Decision:
        return max((c.decision for c in self.components), default=Decision.ALLOW)

    @property
    def passed(self) -> bool:
        return self.decision is Decision.ALLOW

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.label,
            "passed": self.passed,
            "components": [component.to_dict() for component in self.components],
        }


_Term = tuple[License, Decision, str]
_Verdict = tuple[Decision, tuple[_Term, ...]]


def _judge_expression(expression: Expression, policy: LicensePolicy) -> _Verdict:
    """Return the decision and the (license, decision, reason) terms it relies on.

    ``OR`` keeps the best operand (the first on ties); ``AND`` takes the
    worst decision and relies on every operand.
    """
    if isinstance(expression, License):
        decision, reason = policy.judge(expression)
        return decision, ((expression, decision, reason),)
    verdicts = [_judge_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, Or):
        return min(verdicts, key=lambda verdict: verdict[0])
    decision = max(verdict[0] for verdict in verdicts)
    return decision, tuple(term for verdict in verdicts for term in verdict[1])


def _decide_component(component: Mapping, policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    raw = component.get("license")
    expression = raw if isinstance(raw, str) else ""
    if not expression.strip():
        return ComponentDecision(
            name, version, expression, Decision.DENY, (), ("no license declared",)
        )
    try:
        parsed = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(
            name, version, expression, Decision.DENY, (), (f"malformed expression: {error}",)
        )
    decision, terms = _judge_expression(parsed, policy)
    licenses = tuple(str(license) for license, _, _ in terms)
    reasons = tuple(reason for _, term_decision, reason in terms if term_decision == decision)
    return ComponentDecision(name, version, expression, decision, licenses, reasons)


def evaluate_inventory(
    components: Sequence[Mapping], policy: LicensePolicy
) -> GateReport:
    """Decide every component (``name``, ``version``, ``license``) against the policy."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
