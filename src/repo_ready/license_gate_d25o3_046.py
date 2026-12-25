"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser.  The grammar,
from loosest to tightest binding, is::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]
    license    := SPDX identifier, optionally suffixed with "+"

Operators must be written all upper case or all lower case.  Anything else -
an unknown operator such as ``XOR``, a stray character, unbalanced
parentheses or a missing operand - raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks each component's license expression against
a :class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (fail-closed: unlisted licenses are rejected).

A term ``X WITH E`` is looked up as the full ``"X WITH E"`` string first, so
policies can allow e.g. ``GPL-2.0-only WITH Classpath-exception-2.0`` while
reviewing plain ``GPL-2.0-only``; when the full string is not listed, ``X`` is
used.  ``OR`` takes the most favourable alternative and ``AND`` the least
favourable term.  A component whose expression cannot be parsed is denied.
Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from least to most favourable.
_RANK: dict[str, int] = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+)|(?P<bad>\S))")
_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression; ``position`` is a character offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, e.g. ``GPL-2.0-or-later WITH Classpath-exception-2.0``."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class OrExpression:
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


def _render_operand(operand: Expression) -> str:
    return str(operand) if isinstance(operand, LicenseTerm) else f"({operand})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "id"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:  # only trailing whitespace remains
            break
        position = match.end()
        start = match.start(match.lastgroup)
        if match.group("bad") is not None:
            raise LicenseExpressionError(f"unknown operator or character {match.group('bad')!r}", start)
        if match.group("paren") is not None:
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
            continue
        word = match.group("word")
        if word.upper() in _OPERATORS and word in (word.upper(), word.lower()):
            tokens.append(_Token("operator", word.upper(), start))
        else:
            tokens.append(_Token("id", word, start))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", 0)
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

    def _accept_operator(self, name: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.text == name:
            self._index += 1
            return True
        return False

    def _unexpected(self, token: _Token) -> LicenseExpressionError:
        if token.kind == "id":
            return LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
        return LicenseExpressionError(f"unexpected {token.text!r}", token.position)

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
                raise LicenseExpressionError("missing closing parenthesis", len(self._text))
            if closing.kind != ")":
                raise self._unexpected(closing)
            self._index += 1
            return expression
        if token.kind != "id" or not _LICENSE_ID_RE.fullmatch(token.text):
            raise LicenseExpressionError(f"expected license identifier, got {token.text!r}", token.position)
        exception = None
        if self._accept_operator("WITH"):
            exception_token = self._advance()
            if exception_token.kind != "id" or not _EXCEPTION_ID_RE.fullmatch(exception_token.text):
                raise LicenseExpressionError(
                    f"expected exception identifier, got {exception_token.text!r}", exception_token.position
                )
            exception = exception_token.text
        return LicenseTerm(token.text, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; identifiers may also be full ``"X WITH E"`` terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_normalize(entry) for entry in getattr(self, name)))

    def decide_term(self, term: LicenseTerm) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        full = _normalize(str(term))
        key = full if self._lists(full) else _normalize(term.license_id)
        if key in self.denylist:
            return DENY, f"{term} is denylisted"
        if key in self.copyleft_review:
            return REVIEW, f"{term} requires copyleft review"
        if key in self.allowlist:
            return ALLOW, f"{term} is allowlisted"
        return DENY, f"{term} is not on the allowlist"

    def _lists(self, key: str) -> bool:
        return key in self.allowlist or key in self.denylist or key in self.copyleft_review


def _normalize(identifier: str) -> str:
    return " ".join(identifier.split()).casefold()


def evaluate_expression(expression: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)``: ``OR`` picks the best option, ``AND`` the worst term."""
    if isinstance(expression, LicenseTerm):
        decision, reason = policy.decide_term(expression)
        return decision, (reason,)
    results = [evaluate_expression(operand, policy) for operand in expression.operands]
    if isinstance(expression, OrExpression):
        return max(results, key=lambda result: _RANK[result[0]])
    worst = min((decision for decision, _ in results), key=_RANK.__getitem__)
    return worst, tuple(reason for decision, reasons in results if decision == worst for reason in reasons)


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == REVIEW)

    @property
    def passed(self) -> bool:
        """The gate passes only when every component is allowed."""
        return all(item.decision == ALLOW for item in self.decisions)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Decide every component; mappings need ``name`` and ``license`` keys."""
    decisions = []
    for entry in components:
        component = entry if isinstance(entry, Component) else _component_from_mapping(entry)
        try:
            decision, reasons = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            decision, reasons = DENY, (f"invalid license expression: {error}",)
        decisions.append(ComponentDecision(component, decision, reasons))
    return GateReport(tuple(decisions))


def _component_from_mapping(entry: Mapping[str, str]) -> Component:
    return Component(
        name=str(entry.get("name", "")),
        version=str(entry.get("version", "")),
        license=str(entry.get("license") or ""),
    )
