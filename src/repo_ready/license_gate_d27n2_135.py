"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree of :class:`License`, :class:`With`,
:class:`And` and :class:`Or` nodes with a recursive-descent parser.
:func:`evaluate_inventory` checks every component of a dependency inventory
against a :class:`LicensePolicy` and returns a :class:`GateReport` holding one
:class:`ComponentDecision` per component.

Grammar
-------
Operators are matched case-sensitively, so ``AND`` binds tighter than ``OR``
and ``WITH`` binds tighter than both::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := primary ("WITH" exception-id)?
    primary   := license-id | "(" or_expr ")"

A license id is made of letters, digits, ``.``, ``-`` and ``:`` (for
``DocumentRef-...:LicenseRef-...``) and may end in ``+`` ("or later").
Anything else -- an empty or unbalanced expression, a missing operand, a
lowercase or made-up operator such as ``and``, ``XOR`` or ``&&``, two ids
without an operator between them -- raises :class:`LicenseExpressionError`
(or its subclass :class:`UnknownOperatorError`).  Nothing is guessed.

Policy decisions
----------------
Every license term gets one of three decisions: ``allow``, ``review`` (a
copyleft license that needs a human sign-off) or ``deny``.  A term
``X WITH Y`` is looked up as the whole term first, so a policy may allow
``GPL-2.0-only WITH Classpath-exception-2.0`` while ``GPL-2.0-only`` alone
needs review; otherwise the license id ``X`` decides.  Lookups ignore case.
A license on several lists takes the strictest one (deny, then review, then
allow), and a license on no list is denied: the policy fails closed.

``AND`` requires every operand, so it takes the strictest decision of its
operands; ``OR`` lets the consumer choose, so it takes the most permissive
one.  A component with a missing or malformed expression is denied.  The gate
passes only when every component is allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence, Tuple, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)

OPERATORS = ("AND", "OR", "WITH")

# Order from most permissive to strictest; AND takes the max, OR the min.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9][A-Za-z0-9.:\-]*\+?)|(?P<other>[^\sA-Za-z0-9()]+))"
)


class LicenseExpressionError(ValueError):
    """A license expression that is not valid SPDX syntax."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


class UnknownOperatorError(LicenseExpressionError):
    """An operator other than ``AND``, ``OR`` or ``WITH``."""


@dataclass(frozen=True)
class License:
    id: str

    def __str__(self) -> str:
        return self.id


@dataclass(frozen=True)
class With:
    license: License
    exception: str

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    terms: Tuple["Node", ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(term, Or) for term in self.terms)


@dataclass(frozen=True)
class Or:
    terms: Tuple["Node", ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(term, And) for term in self.terms)


Node = Union[License, With, And, Or]


def _wrap(node: Node, needs_parens: type) -> str:
    # An OR inside AND needs parentheses to keep its meaning; an AND inside
    # OR does not, but they make nested expressions easier to read.
    return f"({node})" if isinstance(node, needs_parens) else str(node)


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren" or "word"
    value: str
    position: int


def _tokenize(expression: str) -> list:
    tokens = []
    position = 0
    while True:
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            break
        start = match.start(match.lastgroup)
        if match.lastgroup == "other":
            raise UnknownOperatorError(
                f"unknown operator {match.group('other')!r}", expression, start
            )
        tokens.append(_Token(match.lastgroup, match.group(match.lastgroup), start))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise self._error("empty license expression", len(self._expression))
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token.value == ")":
                raise self._error("unbalanced ')'", token.position)
            raise self._operator_error(token)
        return node

    def _parse_or(self) -> Node:
        terms = [self._parse_and()]
        while self._accept("OR"):
            terms.append(self._parse_and())
        return terms[0] if len(terms) == 1 else Or(tuple(terms))

    def _parse_and(self) -> Node:
        terms = [self._parse_with()]
        while self._accept("AND"):
            terms.append(self._parse_with())
        return terms[0] if len(terms) == 1 else And(tuple(terms))

    def _parse_with(self) -> Node:
        token = self._peek()
        if token is not None and token.value == "(":
            self._index += 1
            node = self._parse_or()
            closing = self._peek()
            if closing is None:
                raise self._error("missing ')'", len(self._expression))
            if closing.value != ")":
                raise self._operator_error(closing)
            self._index += 1
            if self._peek_is("WITH"):
                raise self._error(
                    "WITH must follow a single license id", self._peek().position
                )
            return node
        license = License(self._identifier("license id"))
        if not self._accept("WITH"):
            return license
        exception = self._identifier("exception id")
        if exception.endswith("+"):
            raise self._error(
                f"exception id {exception!r} cannot end in '+'",
                self._tokens[self._index - 1].position,
            )
        return With(license, exception)

    def _identifier(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise self._error(f"expected {what}", len(self._expression))
        if token.kind != "word":
            raise self._error(f"expected {what} but found {token.value!r}", token.position)
        if token.value.upper() in OPERATORS:
            raise self._error(
                f"expected {what} but found operator {token.value!r}", token.position
            )
        self._index += 1
        return token.value

    def _operator_error(self, token: _Token) -> LicenseExpressionError:
        if token.kind == "word":
            return UnknownOperatorError(
                f"unknown operator {token.value!r}; expected AND, OR or WITH",
                self._expression,
                token.position,
            )
        return self._error(f"expected an operator before {token.value!r}", token.position)

    def _accept(self, operator: str) -> bool:
        if self._peek_is(operator):
            self._index += 1
            return True
        return False

    def _peek_is(self, operator: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "word" and token.value == operator

    def _peek(self):
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _error(self, message: str, position: int) -> LicenseExpressionError:
        return LicenseExpressionError(message, self._expression, position)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise TypeError("license expression must be a string")
    return _Parser(expression).parse()


def _keys(licenses: Iterable[str]) -> frozenset:
    return frozenset(" ".join(str(item).split()).casefold() for item in licenses)


@dataclass(frozen=True)
class LicensePolicy:
    """License ids (or ``X WITH Y`` terms) that are allowed, denied or need review."""

    allow: frozenset = frozenset()
    deny: frozenset = frozenset()
    review: frozenset = frozenset()

    def __init__(
        self,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allow", _keys(allow))
        object.__setattr__(self, "deny", _keys(deny))
        object.__setattr__(self, "review", _keys(review))

    def _lookup(self, key: str):
        key = key.casefold()
        if key in self.deny:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allow:
            return ALLOW
        return None

    def decide_term(self, term: Union[License, With]) -> Tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        decision = self._lookup(str(term))
        if decision is None and isinstance(term, With):
            decision = self._lookup(term.license.id)
        if decision is None:
            return DENY, f"{term} is not on the allowlist"
        reasons = {
            ALLOW: f"{term} is allowlisted",
            REVIEW: f"{term} is copyleft and requires review",
            DENY: f"{term} is denylisted",
        }
        return decision, reasons[decision]


def evaluate(node: Node, policy: LicensePolicy) -> Tuple[str, str]:
    """Return ``(decision, reason)`` for a parsed expression under ``policy``."""
    if isinstance(node, (License, With)):
        return policy.decide_term(node)
    results = [evaluate(term, policy) for term in node.terms]
    choose = max if isinstance(node, And) else min
    return choose(results, key=lambda result: _RANK[result[0]])


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: Tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(item.decision == ALLOW for item in self.decisions)

    def by_decision(self, decision: str) -> Tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def evaluate_component(
    name: str, expression: object, policy: LicensePolicy
) -> ComponentDecision:
    """Decide one component; missing or malformed expressions are denied."""
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, "", DENY, "no license expression declared")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, expression, DENY, f"invalid expression: {error}")
    decision, reason = evaluate(node, policy)
    return ComponentDecision(name, expression, decision, reason)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every ``{"name": ..., "license": ...}`` component, in input order."""
    return GateReport(
        tuple(
            evaluate_component(str(component.get("name", "")), component.get("license"), policy)
            for component in components
        )
    )
