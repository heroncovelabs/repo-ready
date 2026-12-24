"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over the
grammar::

    expression := and_expr ("OR" and_expr)*
    and_expr   := term ("AND" term)*
    term       := "(" expression ")" | license ["WITH" exception]

so ``AND`` binds tighter than ``OR`` and parentheses group.  Operators are
case-sensitive as SPDX requires; anything that is not a well-formed
expression -- unbalanced parentheses, dangling or lowercase operators,
symbols such as ``&`` or ``/`` -- raises :class:`LicenseExpressionError`
instead of being guessed at.

:func:`evaluate_expression` reports whether an expression can be satisfied
with a set of accepted licenses (``OR`` needs one operand, ``AND`` needs all).
:func:`evaluate_inventory` applies a :class:`LicensePolicy` to a component
inventory and returns one :class:`ComponentDecision` per component:

- ``deny``: a license is on the denylist, is not on the allowlist, or the
  expression is missing or malformed (fail-closed);
- ``review``: a license is on the copyleft-review list;
- ``allow``: every required license is allowlisted.

``OR`` picks the most permissive operand and ``AND`` the most restrictive.
Identifiers match case-insensitively; a policy entry may name a bare license
(``GPL-2.0-only``) or a license with its exception
(``GPL-2.0-only WITH Classpath-exception-2.0``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least permissive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_OPERATORS: frozenset[str] = frozenset({"AND", "OR", "WITH"})

_TOKEN_RE = re.compile(r"\s+|[()]|[^\s()]+")

#: SPDX idstring, optionally ``DocumentRef-...:`` prefixed and ``+`` suffixed.
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


@dataclass(frozen=True)
class License:
    """A single license, optionally qualified by a ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands are required."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(
            f"({operand})" if isinstance(operand, Or) else str(operand)
            for operand in self.operands
        )


@dataclass(frozen=True)
class Or:
    """Any one operand suffices."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = License | And | Or


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "operator" or "identifier"
    value: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _TOKEN_RE.finditer(expression):
        text, position = match.group(), match.start()
        if text.isspace():
            continue
        if text in "()":
            tokens.append(_Token(text, text, position))
        elif text in _OPERATORS:
            tokens.append(_Token("operator", text, position))
        elif text.upper() in _OPERATORS:
            raise LicenseExpressionError(
                f"unknown operator {text!r} (operators are case-sensitive)",
                expression,
                position,
            )
        elif _IDENTIFIER_RE.fullmatch(text):
            tokens.append(_Token("identifier", text, position))
        else:
            raise LicenseExpressionError(
                f"unknown operator or invalid identifier {text!r}", expression, position
            )
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty expression", self._expression, 0)
        node = self._parse_or()
        if self._index < len(self._tokens):
            self._fail(f"unexpected {self._tokens[self._index].value!r}")
        return node

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _accept_operator(self, operator: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "operator" and token.value == operator:
            self._index += 1
            return True
        return False

    def _fail(self, message: str) -> None:
        token = self._peek()
        position = token.position if token is not None else len(self._expression)
        raise LicenseExpressionError(message, self._expression, position)

    def _parse_or(self) -> Node:
        operands = [self._parse_and()]
        while self._accept_operator("OR"):
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _parse_and(self) -> Node:
        operands = [self._parse_term()]
        while self._accept_operator("AND"):
            operands.append(self._parse_term())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _parse_term(self) -> Node:
        token = self._peek()
        if token is None:
            self._fail("expected a license or '('")
        if token.kind == "(":
            self._index += 1
            node = self._parse_or()
            token = self._peek()
            if token is None or token.kind != ")":
                self._fail("expected ')'")
            self._index += 1
            return node
        if token.kind != "identifier":
            self._fail(f"expected a license, got {token.value!r}")
        self._index += 1
        exception = None
        if self._accept_operator("WITH"):
            exception_token = self._peek()
            if exception_token is None or exception_token.kind != "identifier":
                self._fail("expected an exception after 'WITH'")
            self._index += 1
            exception = exception_token.value
        return License(token.value, exception)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("expression must be a string", repr(expression), 0)
    return _Parser(expression).parse()


_Decision = tuple[str, tuple[str, ...]]


def _evaluate(node: Node, decide: Callable[[License], _Decision]) -> _Decision:
    """Combine leaf decisions: ``OR`` takes the best operand, ``AND`` the worst."""
    if isinstance(node, License):
        return decide(node)
    results = [_evaluate(operand, decide) for operand in node.operands]
    if isinstance(node, Or):
        return min(results, key=lambda result: _RANK[result[0]])
    decision = max((result[0] for result in results), key=_RANK.__getitem__)
    return decision, tuple(reason for result in results for reason in result[1])


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(" ".join(str(identifier).split()).casefold() for identifier in identifiers)


def evaluate_expression(expression: str | Node, accepted: Iterable[str]) -> bool:
    """Return whether ``expression`` is satisfiable using only ``accepted`` licenses."""
    node = parse_expression(expression) if isinstance(expression, str) else expression
    accepted_keys = _normalize(accepted)

    def decide(leaf: License) -> _Decision:
        keys = {str(leaf).casefold(), leaf.identifier.casefold()}
        return ("allow" if keys & accepted_keys else "deny"), ()

    return _evaluate(node, decide)[0] == "allow"


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; entries match case-insensitively.

    Precedence per license: denylist, then an allowlisted ``X WITH Y`` entry,
    then copyleft review, then the allowlist; anything else is denied.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def decide(self, leaf: License) -> _Decision:
        """Return the decision and its reason for a single license term."""
        term, identifier = str(leaf).casefold(), leaf.identifier.casefold()
        if term in self.denylist or identifier in self.denylist:
            return "deny", (f"{leaf}: denylisted",)
        if leaf.exception is not None and term in self.allowlist:
            return "allow", (f"{leaf}: allowlisted",)
        if identifier in self.copyleft_review:
            return "review", (f"{leaf}: copyleft license requires review",)
        if identifier in self.allowlist:
            return "allow", (f"{leaf}: allowlisted",)
        return "deny", (f"{leaf}: not on allowlist",)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one inventory component."""

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` if any component is denied, ``review`` if any needs review."""
        worst = max((item.decision for item in self.decisions), key=_RANK.__getitem__, default="allow")
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(item for item in self.decisions if item.decision == decision)


def _decide_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name", ""))
    version = str(component.get("version", ""))
    expression = component.get("license")
    if not isinstance(expression, str) or not expression.strip():
        return ComponentDecision(name, version, "", "deny", ("missing license expression",))
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as error:
        return ComponentDecision(name, version, expression, "deny", (f"malformed expression: {error}",))
    decision, reasons = _evaluate(node, policy.decide)
    return ComponentDecision(name, version, expression, decision, reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> GateReport:
    """Apply ``policy`` to components with ``name``, ``version`` and ``license`` keys."""
    return GateReport(tuple(_decide_component(component, policy) for component in components))
