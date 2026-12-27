"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``AND`` binds tighter than ``OR``, ``WITH`` tighter than both)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := atom ("AND" atom)*
    atom       := "(" expression ")" | license ["WITH" exception]

Operators must be uppercase.  Anything else -- an unknown operator such as
``XOR`` or ``and``, an unbalanced parenthesis, a dangling operator or an
invalid character -- raises :class:`SpdxSyntaxError`; the parser never
guesses.

:func:`evaluate_inventory` checks each component of an inventory against a
:class:`LicensePolicy` and returns a :class:`GateReport` with one
:class:`ComponentDecision` per component.  A single license is decided as:

- ``deny`` when it is on the denylist;
- ``review`` when it is on the copyleft-review list;
- ``allow`` when it is on the allowlist;
- ``deny`` otherwise (unknown licenses fail closed).

``X WITH E`` is first looked up as a whole, so a policy may list e.g.
``GPL-2.0-only WITH Classpath-exception-2.0`` directly; otherwise ``E`` must
be in ``allowed_exceptions`` (else ``deny``) and ``X`` is decided as above.
``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient, since the recipient may pick any one option.  A component with a
missing or malformed expression is denied.  Identifiers match
case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "ComponentDecision",
    "Conjunction",
    "Disjunction",
    "GateReport",
    "License",
    "LicensePolicy",
    "SpdxSyntaxError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions from most lenient to strictest.
DECISIONS = ("allow", "review", "deny")

OPERATORS = ("AND", "OR", "WITH")
MAX_DEPTH = 64

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[A-Za-z0-9.:+-]+)|(?P<bad>\S))")
_LICENSE_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?[A-Za-z0-9.-]+\+?")
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9.-]+")


class SpdxSyntaxError(ValueError):
    """A license expression is malformed or uses an unknown operator."""

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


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
class Conjunction:
    """``AND``: every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(_wrap(operand) for operand in self.operands)


@dataclass(frozen=True)
class Disjunction:
    """``OR``: any one operand may be chosen."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(_wrap(operand) for operand in self.operands)


Node = License | Conjunction | Disjunction


def _wrap(node: Node) -> str:
    return str(node) if isinstance(node, License) else f"({node})"


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "op" or "id"
    text: str
    position: int


def _tokenize(expression: str) -> list[_Token]:
    tokens = []
    for match in _TOKEN_RE.finditer(expression):
        position = match.start(match.lastgroup)
        if match.lastgroup == "bad":
            raise SpdxSyntaxError(f"invalid character {match['bad']!r}", expression, position)
        if match.lastgroup == "paren":
            tokens.append(_Token(match["paren"], match["paren"], position))
            continue
        word = match["word"]
        if word in OPERATORS:
            tokens.append(_Token("op", word, position))
        elif word.upper() in OPERATORS:
            raise SpdxSyntaxError(f"unknown operator {word!r} (operators are uppercase)", expression, position)
        else:
            tokens.append(_Token("id", word, position))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self.expression = expression
        self.tokens = _tokenize(expression)
        self.index = 0
        self.depth = 0

    def error(self, message: str, token: _Token | None = None) -> SpdxSyntaxError:
        position = token.position if token is not None else len(self.expression)
        return SpdxSyntaxError(message, self.expression, position)

    def peek(self) -> _Token | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def accept(self, kind: str, text: str | None = None) -> _Token | None:
        token = self.peek()
        if token is None or token.kind != kind or (text is not None and token.text != text):
            return None
        self.index += 1
        return token

    def unexpected(self, expected: str) -> SpdxSyntaxError:
        token = self.peek()
        if token is None:
            return self.error(f"expected {expected} but the expression ended")
        if token.kind == "id" and expected in ("an operator", "')'"):
            return self.error(f"unknown operator {token.text!r}", token)
        return self.error(f"expected {expected} but found {token.text!r}", token)

    def parse(self) -> Node:
        if not self.tokens:
            raise self.error("empty expression")
        node = self.parse_or()
        if self.peek() is not None:
            raise self.unexpected("an operator")
        return node

    def parse_or(self) -> Node:
        operands = [self.parse_and()]
        while self.accept("op", "OR"):
            operands.append(self.parse_and())
        return operands[0] if len(operands) == 1 else Disjunction(tuple(operands))

    def parse_and(self) -> Node:
        operands = [self.parse_atom()]
        while self.accept("op", "AND"):
            operands.append(self.parse_atom())
        return operands[0] if len(operands) == 1 else Conjunction(tuple(operands))

    def parse_atom(self) -> Node:
        opening = self.accept("(")
        if opening is not None:
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise self.error(f"parentheses nested deeper than {MAX_DEPTH}", opening)
            node = self.parse_or()
            if self.accept(")") is None:
                raise self.unexpected("')'")
            self.depth -= 1
            return node
        token = self.accept("id")
        if token is None:
            raise self.unexpected("a license identifier")
        if not _LICENSE_RE.fullmatch(token.text):
            raise self.error(f"invalid license identifier {token.text!r}", token)
        if self.accept("op", "WITH") is None:
            return License(token.text)
        exception = self.accept("id")
        if exception is None:
            raise self.unexpected("an exception identifier")
        if not _EXCEPTION_RE.fullmatch(exception.text):
            raise self.error(f"invalid exception identifier {exception.text!r}", exception)
        return License(token.text, exception.text)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression; raise :class:`SpdxSyntaxError` if malformed."""
    return _Parser(expression).parse()


def _normalize(identifiers: Iterable[str]) -> frozenset[str]:
    return frozenset(identifier.strip().lower() for identifier in identifiers)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; identifiers are matched case-insensitively."""

    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)
    allowed_exceptions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review", "allowed_exceptions"):
            object.__setattr__(self, name, _normalize(getattr(self, name)))

    def lookup(self, identifier: str) -> tuple[str, str] | None:
        """Return ``(decision, reason)`` if ``identifier`` is listed, else ``None``."""
        key = identifier.lower()
        if key in self.denylist:
            return "deny", f"{identifier} is denylisted"
        if key in self.copyleft_review:
            return "review", f"{identifier} requires copyleft review"
        if key in self.allowlist:
            return "allow", f"{identifier} is allowlisted"
        return None


def _decide_license(node: License, policy: LicensePolicy) -> tuple[str, str]:
    if node.exception is not None:
        listed = policy.lookup(str(node))
        if listed is not None:
            return listed
        if node.exception.lower() not in policy.allowed_exceptions:
            return "deny", f"exception {node.exception} is not allowed"
    listed = policy.lookup(node.identifier)
    if listed is not None:
        return listed
    return "deny", f"{node.identifier} is not allowlisted"


def evaluate_expression(expression: str | Node, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for an expression under ``policy``.

    A string is parsed first and may raise :class:`SpdxSyntaxError`.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    if isinstance(node, License):
        return _decide_license(node, policy)
    results = [evaluate_expression(operand, policy) for operand in node.operands]
    ranks = [DECISIONS.index(decision) for decision, _ in results]
    if isinstance(node, Disjunction):
        best = min(ranks)
        return next(result for result, rank in zip(results, ranks) if rank == best)
    worst = max(ranks)
    reasons = [reason for (_, reason), rank in zip(results, ranks) if rank == worst]
    return DECISIONS[worst], "; ".join(reasons)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's decision for one inventory component."""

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
        """``fail`` if any component is denied, ``review`` if any needs review, else ``pass``."""
        found = {decision.decision for decision in self.decisions}
        if "deny" in found:
            return "fail"
        if "review" in found:
            return "review"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def evaluate_inventory(components: Iterable[Mapping[str, str]], policy: LicensePolicy) -> GateReport:
    """Decide every component (a mapping with ``name`` and ``license``) under ``policy``."""
    decisions = []
    for component in components:
        name = str(component.get("name", "")).strip() or "<unnamed>"
        expression = str(component.get("license") or "").strip()
        if not expression:
            decision, reason = "deny", "no license declared"
        else:
            try:
                decision, reason = evaluate_expression(expression, policy)
            except SpdxSyntaxError as error:
                decision, reason = "deny", f"malformed license expression: {error}"
        decisions.append(ComponentDecision(name, expression, decision, reason))
    return GateReport(tuple(decisions))
