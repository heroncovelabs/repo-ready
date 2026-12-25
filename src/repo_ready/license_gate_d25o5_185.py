"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small tree using a recursive-descent parser with the SPDX
precedence rules: ``WITH`` binds tightest, then ``AND``, then ``OR``, and
parentheses group explicitly::

    expression := and_expr ("OR" and_expr)*
    and_expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" exception]

Operators are upper case.  Anything else (an unknown operator such as ``XOR``,
a stray character, an unbalanced parenthesis, a dangling operator) raises
:class:`LicenseExpressionError`; nothing is guessed.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy`.  Each license term is classified as ``allow``,
``review`` or ``deny``: a denylisted term is denied, an allowlisted term is
allowed, a copyleft-review term needs review and any other term is denied
(fail-closed).  A term with an exception (``GPL-2.0-only WITH
Classpath-exception-2.0``) is first looked up as a whole, then by its base
license.  ``OR`` picks the best option and ``AND`` the worst one.  A component
with a missing or malformed expression is denied.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "Compound",
    "LicenseExpressionError",
    "LicenseGateReport",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from worst to best.
_DECISION_RANK: dict[str, int] = {DENY: 0, REVIEW: 1, ALLOW: 2}

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+\-]+)|(?P<bad>\S))")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9.\-]+(?::[A-Za-z0-9.\-]+)?\+?")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """An ``AND`` or ``OR`` of two or more sub-expressions."""

    operator: str
    operands: tuple[Node, ...]

    def __str__(self) -> str:
        parts = [str(op) if isinstance(op, LicenseTerm) else f"({op})" for op in self.operands]
        return f" {self.operator} ".join(parts)


Node = LicenseTerm | Compound


def _tokenize(text: str) -> list[tuple[str, int]]:
    tokens: list[tuple[str, int]] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:  # only trailing whitespace remains
            break
        if match.group("bad") is not None:
            raise LicenseExpressionError(
                f"unexpected character {match.group('bad')!r} at position {match.start('bad')}"
            )
        kind = "paren" if match.group("paren") is not None else "word"
        tokens.append((match.group(kind), match.start(kind)))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        if self._index < len(self._tokens):
            token, pos = self._tokens[self._index]
            problem = "unbalanced ')'" if token == ")" else f"unknown operator {token!r}"
            raise LicenseExpressionError(f"{problem} at position {pos}")
        return node

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index][0]
        return None

    def _advance(self, expected: str) -> tuple[str, int]:
        if self._index >= len(self._tokens):
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _binary(self, operator: str, operand: Callable[[], Node]) -> Node:
        operands = [operand()]
        while self._peek() == operator:
            self._index += 1
            operands.append(operand())
        if len(operands) == 1:
            return operands[0]
        return Compound(operator, tuple(operands))

    def _expression(self) -> Node:
        return self._binary("OR", self._and_expression)

    def _and_expression(self) -> Node:
        return self._binary("AND", self._primary)

    def _primary(self) -> Node:
        token, pos = self._advance("a license or '('")
        if token == "(":
            node = self._expression()
            token, pos = self._advance("')'")
            if token != ")":
                raise LicenseExpressionError(f"expected ')', got {token!r} at position {pos}")
            return node
        license_id = self._identifier(token, pos)
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._index += 1
        exception = self._identifier(*self._advance("an exception identifier"))
        return LicenseTerm(license_id, exception)

    @staticmethod
    def _identifier(token: str, pos: int) -> str:
        if token in _OPERATORS or not _IDENTIFIER_RE.fullmatch(token):
            raise LicenseExpressionError(f"expected an identifier, got {token!r} at position {pos}")
        return token


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression, raising :class:`LicenseExpressionError`."""
    return _Parser(text).parse()


def evaluate_expression(node: Node, classify: Callable[[LicenseTerm], str]) -> str:
    """Combine per-term decisions: ``OR`` takes the best, ``AND`` the worst."""
    if isinstance(node, LicenseTerm):
        return classify(node)
    decisions = [evaluate_expression(op, classify) for op in node.operands]
    pick = max if node.operator == "OR" else min
    return pick(decisions, key=_DECISION_RANK.__getitem__)


def _terms(node: Node) -> Iterable[LicenseTerm]:
    if isinstance(node, LicenseTerm):
        yield node
    else:
        for op in node.operands:
            yield from _terms(op)


def _normalize(values: Iterable[str]) -> frozenset[str]:
    return frozenset(str(parse_expression(value)).lower() for value in values)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of license terms.

    Entries are SPDX identifiers, optionally with an exception
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``); matching ignores case.
    """

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def classify(self, term: LicenseTerm) -> str:
        """Return the decision for a single license term."""
        keys = [str(term).lower(), term.license_id.lower()]
        if any(key in self.denylist for key in keys):
            return DENY
        if any(key in self.allowlist for key in keys):
            return ALLOW
        if any(key in self.copyleft_review for key in keys):
            return REVIEW
        return DENY


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one inventory component."""

    name: str
    expression: str
    decision: str
    reason: str
    terms: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class LicenseGateReport:
    """Per-component decisions plus the overall gate status."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``deny`` if any component is denied, else ``review`` if any needs review, else ``allow``."""
        if not self.decisions:
            return ALLOW
        return min((d.decision for d in self.decisions), key=_DECISION_RANK.__getitem__)

    @property
    def passed(self) -> bool:
        return self.status == ALLOW


def _decide(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    if not expression.strip():
        return ComponentDecision(name, expression, DENY, "missing license expression")
    try:
        node = parse_expression(expression)
    except LicenseExpressionError as exc:
        return ComponentDecision(name, expression, DENY, f"malformed license expression: {exc}")
    terms = tuple(dict.fromkeys((str(term), policy.classify(term)) for term in _terms(node)))
    decision = evaluate_expression(node, policy.classify)
    details = ", ".join(f"{term}={verdict}" for term, verdict in terms)
    return ComponentDecision(name, expression, decision, f"{node} evaluates to {decision} ({details})", terms)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> LicenseGateReport:
    """Evaluate components (mappings with ``name`` and ``license`` keys) against ``policy``."""
    decisions = tuple(
        _decide(component.get("name", ""), component.get("license") or "", policy)
        for component in components
    )
    return LicenseGateReport(decisions)
