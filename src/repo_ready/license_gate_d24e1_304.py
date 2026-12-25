"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree with a recursive-descent parser:

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]

``AND`` binds tighter than ``OR`` and parentheses override both.  Operators
are case-sensitive as required by the SPDX specification; anything else in
operator position (``and``, ``XOR``, ``/``, ``&``...) is rejected.  Every
syntax problem raises :class:`LicenseExpressionError`.

:func:`evaluate_inventory` checks a list of :class:`Component` objects against
a :class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  Each license term is decided as:

1. ``deny`` if its license or full ``license WITH exception`` term is on the
   denylist;
2. otherwise the full ``WITH`` term is looked up before the bare license, so a
   policy can allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while still
   reviewing plain ``GPL-2.0-only``;
3. ``allow`` for the allowlist, ``review`` for the copyleft-review list;
4. ``deny`` for anything not listed (fail-closed).

``OR`` takes the most favourable option and ``AND`` the least favourable one.
A component with a missing or malformed expression is denied.  Identifiers
match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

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
    "Verdict",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
# Ordered from most to least favourable.
DECISIONS = (ALLOW, REVIEW, DENY)

_OPERATORS = ("AND", "OR", "WITH")
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<paren>[()])"
    r"|(?P<word>(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?)"
    r"|(?P<other>\S+?(?=[\s()]|$)))"
)


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license term, optionally with a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_render(operand, Or) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = License | And | Or


def _render(node: Node, parenthesize: type) -> str:
    return f"({node})" if isinstance(node, parenthesize) else str(node)


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "AND", "OR", "WITH" or "ID"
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
        start = match.start(match.lastgroup) if match.lastgroup else position
        if match.group("paren"):
            tokens.append(_Token(match.group("paren"), match.group("paren"), start))
        elif match.group("word"):
            word = match.group("word")
            if word in _OPERATORS:
                tokens.append(_Token(word, word, start))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(
                    f"unknown operator {word!r} (operators are upper case)", start
                )
            else:
                tokens.append(_Token("ID", word, start))
        elif match.group("other"):
            raise LicenseExpressionError(
                f"unknown operator or invalid token {match.group('other')!r}", start
            )
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", 0)
        node = self._expression()
        token = self._peek()
        if token is not None:
            if token.kind == "ID":
                raise LicenseExpressionError(
                    f"expected operator before {token.text!r}", token.position
                )
            raise LicenseExpressionError(f"unexpected {token.text!r}", token.position)
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept(self, kind: str) -> _Token | None:
        token = self._peek()
        if token is not None and token.kind == kind:
            self._index += 1
            return token
        return None

    def _expect(self, kind: str, what: str) -> _Token:
        token = self._accept(kind)
        if token is None:
            found = self._peek()
            if found is None:
                raise LicenseExpressionError(
                    f"expected {what} but expression ended", len(self._text)
                )
            raise LicenseExpressionError(
                f"expected {what} but found {found.text!r}", found.position
            )
        return token

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._accept("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._primary()]
        while self._accept("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Node:
        if self._accept("("):
            node = self._expression()
            self._expect(")", "')'")
            return node
        identifier = self._expect("ID", "license identifier").text
        if self._accept("WITH"):
            exception = self._expect("ID", "exception identifier").text
            return License(identifier, exception)
        return License(identifier)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


@dataclass(frozen=True)
class Verdict:
    decision: str
    reasons: tuple[str, ...]


def _normalize_term(value: str) -> str:
    node = parse_expression(value)
    if not isinstance(node, License):
        raise ValueError(f"policy entry {value!r} must be a single license term")
    return str(node).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries are SPDX ids or ``id WITH exception`` terms."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            entries = frozenset(_normalize_term(value) for value in getattr(self, name))
            object.__setattr__(self, name, entries)

    def decide(self, term: License) -> Verdict:
        full = str(term).casefold()
        base = term.identifier.casefold()
        if full in self.denylist or base in self.denylist:
            return Verdict(DENY, (f"{term} is on the denylist",))
        for key in (full, base):
            if key in self.allowlist:
                return Verdict(ALLOW, (f"{term} is on the allowlist",))
            if key in self.copyleft_review:
                return Verdict(REVIEW, (f"{term} requires copyleft review",))
        return Verdict(DENY, (f"{term} is not on the allowlist",))


def evaluate_expression(node: Node, policy: LicensePolicy) -> Verdict:
    """Decide a parsed expression: ``OR`` picks the best option, ``AND`` the worst."""
    if isinstance(node, License):
        return policy.decide(node)
    verdicts = [evaluate_expression(operand, policy) for operand in node.operands]
    ranks = [DECISIONS.index(verdict.decision) for verdict in verdicts]
    if isinstance(node, Or):
        return verdicts[ranks.index(min(ranks))]
    worst = DECISIONS[max(ranks)]
    reasons = tuple(
        reason
        for verdict in verdicts
        if verdict.decision == worst
        for reason in verdict.reasons
    )
    return Verdict(worst, reasons)


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    license: str | None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` or ``allow``."""
        if not self.decisions:
            return ALLOW
        return max((d.decision for d in self.decisions), key=DECISIONS.index)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW

    def summary(self) -> str:
        counts = {decision: 0 for decision in DECISIONS}
        for item in self.decisions:
            counts[item.decision] += 1
        parts = ", ".join(f"{counts[decision]} {decision}" for decision in DECISIONS)
        return f"license gate {self.status}: {parts}"


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if not component.license or not component.license.strip():
        verdict = Verdict(DENY, ("no license declared",))
    else:
        try:
            verdict = evaluate_expression(parse_expression(component.license), policy)
        except LicenseExpressionError as error:
            verdict = Verdict(DENY, (f"invalid license expression: {error}",))
    return ComponentDecision(
        component.name,
        component.version,
        component.license,
        verdict.decision,
        verdict.reasons,
    )


def evaluate_inventory(
    components: Iterable[Component], policy: LicensePolicy
) -> GateReport:
    """Decide every component; malformed or missing licenses are denied."""
    return GateReport(tuple(_decide_component(c, policy) for c in components))
