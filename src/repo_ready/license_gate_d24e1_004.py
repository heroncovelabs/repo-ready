"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small AST with a recursive-descent parser following the
SPDX grammar and precedence (``WITH`` binds tighter than ``AND``, which binds
tighter than ``OR``; parentheses group)::

    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := with_expr ("AND" with_expr)*
    with_expr := license_id ["WITH" exception_id] | "(" or_expr ")"

Operators are matched case-sensitively, as SPDX recommends.  Anything that
does not fit the grammar -- unbalanced parentheses, dangling operators,
unknown operators such as ``XOR`` or ``and``, stray characters -- raises
:class:`LicenseExpressionError`; the parser never guesses.

:class:`LicensePolicy` holds an allowlist, a denylist and a copyleft-review
list.  Each license term gets one of the :data:`DECISIONS`:

- ``deny`` if it is denylisted or not listed anywhere (fail-closed);
- ``review`` if it is on the copyleft-review list;
- ``allow`` if it is allowlisted.

A term with an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) is
first looked up as a whole, then by its license id alone, so a policy may
allow a copyleft license only together with a specific exception.  Lookups
are case-insensitive and a denylist entry wins over the other lists.

``AND`` takes the worst decision of its operands (every license applies),
``OR`` the best (the consumer may pick).  :func:`evaluate_inventory` applies
the policy to every component and returns a :class:`GateReport` whose status
is ``fail`` if any component is denied, ``review`` if any needs review and
``pass`` otherwise.  A component whose expression is malformed is denied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "Verdict",
    "evaluate",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.+:\-]+)|(?P<other>\S))")

_LICENSE_ID_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?")

_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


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
    """Conjunction: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " AND ".join(_render_operand(operand) for operand in self.operands)


@dataclass(frozen=True)
class Or:
    """Disjunction: any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return " OR ".join(_render_operand(operand) for operand in self.operands)


Expression = License | And | Or


def _render_operand(operand: Expression) -> str:
    return str(operand) if isinstance(operand, License) else f"({operand})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "paren", "word" or "end"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while True:
        match = _TOKEN_RE.match(text, position)
        if match is None:
            break
        kind = match.lastgroup
        start = match.start(kind)
        if kind == "other":
            raise LicenseExpressionError(f"unexpected character {match.group(kind)!r}", start)
        tokens.append(_Token(kind, match.group(kind), start))
        position = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Expression:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty expression", 0)
        expression = self._or_expr()
        token = self._peek()
        if token.kind != "end":
            if token.text == ")":
                raise LicenseExpressionError("unbalanced ')'", token.position)
            raise LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
        return expression

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _accept(self, operator: str) -> bool:
        token = self._peek()
        if token.kind == "word" and token.text == operator:
            self._index += 1
            return True
        return False

    def _or_expr(self) -> Expression:
        operands = [self._and_expr()]
        while self._accept("OR"):
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Expression:
        operands = [self._with_expr()]
        while self._accept("AND"):
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Expression:
        token = self._advance()
        if token.text == "(":
            expression = self._or_expr()
            closing = self._advance()
            if closing.text != ")":
                raise LicenseExpressionError("expected ')'", closing.position)
            if self._peek().text == "WITH":
                raise LicenseExpressionError(
                    "WITH must follow a license id", self._peek().position
                )
            return expression
        license_id = self._expect_id(token, _LICENSE_ID_RE, "license id")
        if not self._accept("WITH"):
            return License(license_id)
        exception = self._expect_id(self._advance(), _EXCEPTION_ID_RE, "exception id")
        return License(license_id, exception)

    @staticmethod
    def _expect_id(token: _Token, pattern: re.Pattern[str], what: str) -> str:
        if token.kind == "end":
            raise LicenseExpressionError(f"expected {what}, got end of expression", token.position)
        if token.kind != "word" or token.text in _OPERATORS or not pattern.fullmatch(token.text):
            raise LicenseExpressionError(f"expected {what}, got {token.text!r}", token.position)
        return token.text


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(identifier.split()).casefold() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    allowlist: frozenset[str]
    denylist: frozenset[str]
    copyleft_review: frozenset[str]

    @classmethod
    def build(
        cls,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> LicensePolicy:
        """Create a policy, normalising identifiers for case-insensitive lookup."""
        return cls(_normalize(allowlist), _normalize(denylist), _normalize(copyleft_review))

    def classify(self, term: License) -> Verdict:
        """Return the decision for a single license term."""
        keys = [str(term).casefold()]
        if term.exception is not None:
            keys.append(term.license_id.casefold())
        for key in keys:
            if key in self.denylist:
                return Verdict("deny", (f"{term} is denylisted",))
            if key in self.copyleft_review:
                return Verdict("review", (f"{term} requires copyleft review",))
            if key in self.allowlist:
                return Verdict("allow", (f"{term} is allowlisted",))
        return Verdict("deny", (f"{term} is not in the allowlist",))


@dataclass(frozen=True)
class Verdict:
    """A decision together with the reasons that determined it."""

    decision: str
    reasons: tuple[str, ...]


def evaluate(expression: Expression | str, policy: LicensePolicy) -> Verdict:
    """Evaluate an expression (or its text) against ``policy``."""
    if isinstance(expression, str):
        expression = parse_expression(expression)
    if isinstance(expression, License):
        return policy.classify(expression)
    verdicts = [evaluate(operand, policy) for operand in expression.operands]
    pick = max if isinstance(expression, And) else min
    decision = pick((verdict.decision for verdict in verdicts), key=_RANK.__getitem__)
    deciding = [verdict for verdict in verdicts if verdict.decision == decision]
    if isinstance(expression, Or):
        # Any one option suffices, so report the first best one only.
        deciding = deciding[:1]
    return Verdict(decision, tuple(reason for verdict in deciding for reason in verdict.reasons))


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        worst = max((d.decision for d in self.decisions), key=_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Evaluate components (mappings with ``name``, ``version``, ``license``) against ``policy``."""
    decisions = []
    for component in components:
        expression = component.get("license", "")
        try:
            verdict = evaluate(expression, policy)
        except LicenseExpressionError as error:
            verdict = Verdict("deny", (f"invalid license expression: {error}",))
        decisions.append(
            ComponentDecision(
                name=component.get("name", ""),
                version=component.get("version", ""),
                expression=expression,
                decision=verdict.decision,
                reasons=verdict.reasons,
            )
        )
    return GateReport(tuple(decisions))
