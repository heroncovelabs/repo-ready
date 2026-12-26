"""Evaluate SPDX license expressions and gate dependency inventories on policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into an immutable syntax tree with a recursive-descent parser over
the grammar::

    expression := and-expr ( "OR" and-expr )*
    and-expr   := term ( "AND" term )*
    term       := "(" expression ")" | license-id [ "WITH" exception-id ]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
matched case-sensitively.  Anything that is not a valid SPDX identifier,
operator or parenthesis -- lowercase ``and``, ``XOR``, ``&``, an unbalanced
parenthesis, a dangling operator -- raises :class:`LicenseExpressionError`
instead of being guessed at.

:func:`evaluate_expression` reports whether an expression can be satisfied
with a set of accepted licenses: ``OR`` needs any operand, ``AND`` needs all
of them.  A ``WITH`` term is satisfied by accepting either the full term or
its base license, since an exception only grants extra permissions.

:func:`evaluate_inventory` applies a :class:`LicensePolicy` to every component
of an inventory.  Each license term is classified as ``deny`` (denylist),
``review`` (copyleft-review list) or ``allow`` (allowlist), checked in that
order so the strictest list wins; a license on no list is denied, so unknown
licenses fail closed.  A ``WITH`` term is matched as a whole first (e.g.
``GPL-2.0-only WITH Classpath-exception-2.0``) and falls back to its base
license only when the full term is on no list.  ``OR`` picks the most
permissive alternative and ``AND`` the most restrictive operand.  A component
whose expression is missing or malformed is denied.  Identifiers match
case-insensitively.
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
    "TermDecision",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_LICENSE_ID = re.compile(r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9.\-]+\+?")
_EXCEPTION_ID = re.compile(r"[A-Za-z0-9.\-]+")


class LicenseExpressionError(ValueError):
    """A license expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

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

    def __str__(self) -> str:
        return "(" + " AND ".join(str(operand) for operand in self.operands) + ")"


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        return "(" + " OR ".join(str(operand) for operand in self.operands) + ")"


Expression = LicenseTerm | AndExpression | OrExpression


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", an operator, or "ID"
    text: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens = []
    for match in _TOKEN.finditer(text):
        word = match.group()
        kind = word if word in ("(", ")") or word in _OPERATORS else "ID"
        tokens.append(_Token(kind, word, match.start()))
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
        self._expect_close(None)
        return expression

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept(self, kind: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == kind:
            self._index += 1
            return True
        return False

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(
                f"expected {expected}, got end of expression", len(self._text)
            )
        self._index += 1
        return token

    def _expect_close(self, closer: str | None) -> None:
        """Require *closer* (``")"`` or ``None`` for end of input) after an expression."""
        token = self._peek()
        if token is None:
            if closer is None:
                return
            raise LicenseExpressionError("missing ')'", len(self._text))
        if token.kind == closer:
            self._index += 1
            return
        if token.kind == "ID":
            raise LicenseExpressionError(f"unknown operator {token.text!r}", token.position)
        if token.kind == ")":
            raise LicenseExpressionError("unbalanced ')'", token.position)
        raise LicenseExpressionError(f"unexpected {token.text!r}", token.position)

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while self._accept("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_term()]
        while self._accept("AND"):
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _parse_term(self) -> Expression:
        token = self._next("a license identifier or '('")
        if token.kind == "(":
            expression = self._parse_or()
            self._expect_close(")")
            return expression
        if token.kind != "ID" or not _LICENSE_ID.fullmatch(token.text):
            raise LicenseExpressionError(
                f"expected a license identifier, got {token.text!r}", token.position
            )
        exception = None
        if self._accept("WITH"):
            exception_token = self._next("a license exception identifier")
            if exception_token.kind != "ID" or not _EXCEPTION_ID.fullmatch(exception_token.text):
                raise LicenseExpressionError(
                    f"expected a license exception identifier, got {exception_token.text!r}",
                    exception_token.position,
                )
            exception = exception_token.text
        return LicenseTerm(token.text, exception)


def parse_expression(text: str) -> Expression:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string", 0)
    return _Parser(text).parse()


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _as_tree(expression: str | Expression) -> Expression:
    return parse_expression(expression) if isinstance(expression, str) else expression


def evaluate_expression(expression: str | Expression, accepted: Iterable[str]) -> bool:
    """Return whether *expression* can be satisfied using only *accepted* licenses."""
    keys = {_key(name) for name in accepted}

    def satisfied(node: Expression) -> bool:
        if isinstance(node, LicenseTerm):
            return _key(str(node)) in keys or _key(node.license) in keys
        if isinstance(node, OrExpression):
            return any(satisfied(operand) for operand in node.operands)
        return all(satisfied(operand) for operand in node.operands)

    return satisfied(_as_tree(expression))


@dataclass(frozen=True)
class TermDecision:
    """The policy decision for one license term and the rule that produced it."""

    term: str
    decision: str
    reason: str


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX identifiers or terms."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, field, frozenset(_key(name) for name in getattr(self, field)))

    def classify(self, term: LicenseTerm) -> TermDecision:
        candidates = (str(term), term.license) if term.exception else (term.license,)
        rules = (
            (DENY, self.deny, "denylist"),
            (REVIEW, self.copyleft_review, "copyleft-review list"),
            (ALLOW, self.allow, "allowlist"),
        )
        for candidate in candidates:
            for decision, names, rule in rules:
                if _key(candidate) in names:
                    return TermDecision(str(term), decision, f"{candidate} is on the {rule}")
        return TermDecision(str(term), DENY, f"{term} is not on the allowlist")


@dataclass(frozen=True)
class Component:
    """A dependency and its declared SPDX license expression."""

    name: str
    version: str = ""
    license: str = ""


@dataclass(frozen=True)
class ComponentDecision:
    component: Component
    decision: str
    reason: str
    terms: tuple[TermDecision, ...] = ()


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``"fail"`` if any component is denied, ``"review"`` if any needs review, else ``"pass"``."""
        decisions = {item.decision for item in self.decisions}
        if DENY in decisions:
            return "fail"
        if REVIEW in decisions:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def _decide(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[TermDecision, ...]]:
    if isinstance(node, LicenseTerm):
        term = policy.classify(node)
        return term.decision, (term,)
    results = [_decide(operand, policy) for operand in node.operands]
    if isinstance(node, OrExpression):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    return decision, tuple(term for _, terms in results for term in terms)


def evaluate_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    """Decide one component; a malformed expression is denied."""
    try:
        tree = parse_expression(component.license)
    except LicenseExpressionError as error:
        return ComponentDecision(component, DENY, f"invalid license expression: {error}")
    decision, terms = _decide(tree, policy)
    reason = "; ".join(term.reason for term in terms if term.decision == decision)
    return ComponentDecision(component, decision, reason, terms)


def _as_component(item: Component | Mapping[str, object]) -> Component:
    if isinstance(item, Component):
        return item
    license_expression = item.get("license", "")
    return Component(
        name=str(item.get("name", "")),
        version=str(item.get("version", "")),
        license=license_expression if isinstance(license_expression, str) else "",
    )


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Apply *policy* to each component (a :class:`Component` or a name/version/license mapping)."""
    return GateReport(
        tuple(evaluate_component(_as_component(item), policy) for item in components)
    )
