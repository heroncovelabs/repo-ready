"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``; ``WITH`` binds tightest)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

Operators must be written all upper case or all lower case.  Anything else --
an unknown operator such as ``XOR``, a stray character, unbalanced
parentheses, a missing operand -- raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` classifies an expression against a
:class:`LicensePolicy`.  Each license term gets one of the :data:`DECISIONS`:

- ``deny``: the term is on the denylist, or on no list at all (fail-closed);
- ``review``: the term is a copyleft license that needs a human review;
- ``allow``: the term is on the allowlist.

A term ``X WITH E`` is first looked up as the whole term, so a policy can
allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while denying plain
``GPL-2.0-only``; otherwise the base license ``X`` decides.  ``OR`` picks the
most permissive option and ``AND`` the most restrictive operand.

:func:`evaluate_inventory` applies a policy to a list of :class:`Component`
objects and returns a :class:`GateReport` with one :class:`ComponentDecision`
per component.  A component whose expression cannot be parsed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "DEFAULT_COPYLEFT_LICENSES",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "TermDecision",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_DECISION_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

DEFAULT_COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CDDL-1.0",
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
    }
)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<other>\S))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally qualified by an exception."""

    license: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license
        return f"{self.license} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = LicenseTerm | AndExpression | OrExpression


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op", "id"
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        start = match.start(match.lastgroup) if match.lastgroup else position
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        elif match.group("word"):
            word = match.group("word")
            is_operator = word.upper() in _OPERATORS and word in (word.upper(), word.lower())
            tokens.append(_Token("op" if is_operator else "id", word.upper() if is_operator else word, start))
        elif match.group("other"):
            raise LicenseExpressionError(f"unexpected character {match.group('other')!r}", start)
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", 0)
        expression = self._parse_or()
        token = self._peek()
        if token is not None:
            raise self._unexpected(token)
        return expression

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression", len(self._text))
        self._index += 1
        return token

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "op" and token.value == operator:
            self._index += 1
            return True
        return False

    def _unexpected(self, token: _Token) -> LicenseExpressionError:
        if token.kind == "id":
            return LicenseExpressionError(f"unknown operator {token.value!r}", token.position)
        return LicenseExpressionError(f"unexpected {token.value!r}", token.position)

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while self._accept_operator("AND"):
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_primary(self) -> Expression:
        token = self._advance()
        if token.kind == "(":
            expression = self._parse_or()
            closing = self._peek()
            if closing is None:
                raise LicenseExpressionError("missing ')'", len(self._text))
            if closing.kind != ")":
                raise self._unexpected(closing)
            self._index += 1
            return expression
        if token.kind != "id":
            raise LicenseExpressionError(f"expected license identifier, got {token.value!r}", token.position)
        if not _LICENSE_ID_RE.fullmatch(token.value):
            raise LicenseExpressionError(f"invalid license identifier {token.value!r}", token.position)
        exception = None
        if self._accept_operator("WITH"):
            exception_token = self._advance()
            if exception_token.kind != "id" or not _EXCEPTION_ID_RE.fullmatch(exception_token.value):
                raise LicenseExpressionError(
                    f"expected exception identifier, got {exception_token.value!r}", exception_token.position
                )
            exception = exception_token.value
        return LicenseTerm(token.value, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression; raise :class:`LicenseExpressionError` if malformed."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries match case-insensitively.

    Entries may be bare identifiers (``MIT``) or whole terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = DEFAULT_COPYLEFT_LICENSES
    _allow: frozenset[str] = field(init=False, repr=False, compare=False)
    _deny: frozenset[str] = field(init=False, repr=False, compare=False)
    _review: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_allow", _normalize_all(self.allowlist))
        object.__setattr__(self, "_deny", _normalize_all(self.denylist))
        object.__setattr__(self, "_review", _normalize_all(self.copyleft_review))

    def decide(self, term: LicenseTerm) -> TermDecision:
        """Classify one license term; unlisted terms are denied."""
        keys = [str(term), term.license] if term.exception else [term.license]
        for key in keys:
            normalized = _normalize(key)
            if normalized in self._deny:
                return TermDecision(term, "deny", f"{key} is on the denylist")
            if normalized in self._allow:
                return TermDecision(term, "allow", f"{key} is on the allowlist")
            if normalized in self._review:
                return TermDecision(term, "review", f"{key} is copyleft and requires review")
        return TermDecision(term, "deny", f"{term} is not on the allowlist")


def _normalize(term: str) -> str:
    return " ".join(term.split()).casefold()


def _normalize_all(terms: Iterable[str]) -> frozenset[str]:
    return frozenset(_normalize(term) for term in terms)


@dataclass(frozen=True)
class TermDecision:
    term: LicenseTerm
    decision: str
    reason: str


@dataclass(frozen=True)
class Evaluation:
    """Overall decision plus the term decisions that determined it."""

    decision: str
    terms: tuple[TermDecision, ...]

    @property
    def reason(self) -> str:
        return "; ".join(term.reason for term in self.terms if term.decision == self.decision)


def evaluate_expression(expression: Expression | str, policy: LicensePolicy) -> Evaluation:
    """Evaluate a parsed (or textual) expression against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, LicenseTerm):
        term = policy.decide(expression)
        return Evaluation(term.decision, (term,))
    evaluations = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return min(evaluations, key=lambda evaluation: _DECISION_RANK[evaluation.decision])
    decision = max((evaluation.decision for evaluation in evaluations), key=_DECISION_RANK.__getitem__)
    return Evaluation(decision, tuple(term for evaluation in evaluations for term in evaluation.terms))


@dataclass(frozen=True)
class Component:
    name: str
    license: str
    version: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        if any(d.decision == "deny" for d in self.decisions):
            return "fail"
        if any(d.decision == "review" for d in self.decisions):
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Decide every component; unparseable expressions are denied."""
    decisions = []
    for component in components:
        try:
            evaluation = evaluate_expression(component.license, policy)
        except LicenseExpressionError as error:
            decisions.append(ComponentDecision(component, "deny", f"invalid license expression: {error}"))
            continue
        decisions.append(ComponentDecision(component, evaluation.decision, evaluation.reason))
    return GateReport(tuple(decisions))
