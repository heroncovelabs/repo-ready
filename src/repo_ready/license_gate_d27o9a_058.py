"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a small syntax tree using a recursive-descent parser over
this grammar (``WITH`` binds tightest, then ``AND``, then ``OR``)::

    expression := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := primary ("WITH" exception_id)?
    primary    := "(" expression ")" | license_id

Operators are case-sensitive.  Anything the grammar does not accept -- an
empty expression, unbalanced parentheses, a dangling operator, a lowercase or
unknown operator such as ``XOR`` or ``&`` -- raises
:class:`LicenseExpressionError`, so callers fail closed.

:func:`satisfies` evaluates an expression against a set of acceptable license
identifiers.  :func:`evaluate_inventory` applies a :class:`LicensePolicy`
(allowlist, denylist and copyleft-review list) to each component of an
inventory and returns one :class:`ComponentDecision` per component plus an
overall status in a :class:`GateReport`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DECISIONS",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "With",
    "evaluate_inventory",
    "parse_expression",
    "satisfies",
]

#: Component decisions, from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.+:\-]+))")
_LICENSE_ID_RE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.\-]+:)?[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
)
_EXCEPTION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed."""


@dataclass(frozen=True)
class License:
    """A single license identifier, e.g. ``MIT`` or ``GPL-2.0+``."""

    identifier: str


@dataclass(frozen=True)
class With:
    """A license with an exception, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: License
    exception: str


@dataclass(frozen=True)
class And:
    """Both operands apply (conjunctive licensing)."""

    left: Node
    right: Node


@dataclass(frozen=True)
class Or:
    """Either operand may be chosen (disjunctive licensing)."""

    left: Node
    right: Node


Node = Union[License, With, And, Or]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    end = len(expression.rstrip())
    while position < end:
        match = _TOKEN_RE.match(expression, position)
        if match is None or match.end() == position:
            offending = expression[position:].lstrip()[:1]
            raise LicenseExpressionError(
                f"unexpected character {offending!r} in {expression!r}"
            )
        tokens.append(match.group(match.lastindex or 0))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        if self._index < len(self._tokens):
            token = self._tokens[self._index]
            if token == ")":
                raise self._error("unbalanced ')'")
            raise self._error(f"unknown operator {token!r}")
        return node

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._expression!r}")

    def _peek(self) -> str | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _next(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise self._error(f"expected {expected} but the expression ended")
        self._index += 1
        return token

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() == "OR":
            self._index += 1
            node = Or(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while self._peek() == "AND":
            self._index += 1
            node = And(node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        node = self._parse_primary()
        if self._peek() != "WITH":
            return node
        self._index += 1
        if not isinstance(node, License):
            raise self._error("WITH must follow a single license identifier")
        exception = self._next("an exception identifier")
        if exception in _OPERATORS or not _EXCEPTION_ID_RE.fullmatch(exception):
            raise self._error(f"invalid exception identifier {exception!r}")
        return With(node, exception)

    def _parse_primary(self) -> Node:
        token = self._next("a license identifier or '('")
        if token == "(":
            node = self._parse_or()
            if self._next("')'") != ")":
                raise self._error("expected ')'")
            return node
        if token == ")" or token in _OPERATORS:
            raise self._error(f"unexpected {token!r}")
        if token.upper() in _OPERATORS:
            raise self._error(f"unknown operator {token!r}; operators are uppercase")
        if not _LICENSE_ID_RE.fullmatch(token):
            raise self._error(f"invalid license identifier {token!r}")
        return License(token)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression or raise :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(f"expected a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def _key(identifier: str) -> str:
    return identifier.strip().casefold()


def _leaf_keys(node: License | With) -> tuple[str, ...]:
    """Keys to look up for a leaf: the exact ``X WITH Y`` form first, then ``X``."""
    if isinstance(node, With):
        return (_key(f"{node.license.identifier} WITH {node.exception}"), _key(node.license.identifier))
    return (_key(node.identifier),)


def satisfies(expression: str | Node, allowed: Iterable[str]) -> bool:
    """Return whether *expression* can be complied with using only *allowed* licenses.

    A ``WITH`` term is satisfied by its exact ``X WITH Y`` form or by ``X``.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    allowed_keys = frozenset(_key(item) for item in allowed)

    def evaluate(current: Node) -> bool:
        if isinstance(current, And):
            return evaluate(current.left) and evaluate(current.right)
        if isinstance(current, Or):
            return evaluate(current.left) or evaluate(current.right)
        return any(key in allowed_keys for key in _leaf_keys(current))

    return evaluate(node)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists for the gate; identifiers match case-insensitively.

    An entry may also name a license with an exception, e.g.
    ``"GPL-2.0-only WITH Classpath-exception-2.0"``, which takes precedence
    over the bare license.  The denylist wins over the review list, which
    wins over the allowlist; licenses on no list are denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, frozenset(_key(item) for item in getattr(self, name)))

    def decide_license(self, node: License | With) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license term."""
        label = node.identifier if isinstance(node, License) else (
            f"{node.license.identifier} WITH {node.exception}"
        )
        for key in _leaf_keys(node):
            if key in self.denylist:
                return "deny", f"{label} is on the denylist"
            if key in self.copyleft_review:
                return "review", f"{label} requires copyleft review"
            if key in self.allowlist:
                return "allow", f"{label} is on the allowlist"
        return "deny", f"{label} is not on the allowlist"


@dataclass(frozen=True)
class ComponentDecision:
    """The gate's decision for one component."""

    name: str
    expression: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions and the overall gate status (the worst decision)."""

    decisions: tuple[ComponentDecision, ...]
    status: str

    @property
    def passed(self) -> bool:
        return self.status == "allow"


def _rank(outcome: tuple[str, str]) -> int:
    return DECISIONS.index(outcome[0])


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, Or):
        # The licensee may pick the most favourable option.
        return min(_decide(node.left, policy), _decide(node.right, policy), key=_rank)
    if isinstance(node, And):
        # Every term applies, so the least favourable one decides.
        return max(_decide(node.left, policy), _decide(node.right, policy), key=_rank)
    return policy.decide_license(node)


def evaluate_inventory(
    components: Iterable[Mapping[str, str]], policy: LicensePolicy
) -> GateReport:
    """Apply *policy* to components given as mappings with ``name`` and ``license``.

    A missing or malformed license expression is denied (fail closed).
    """
    decisions: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name", "<unnamed>"))
        expression = component.get("license") or ""
        try:
            decision, reason = _decide(parse_expression(expression), policy)
        except LicenseExpressionError as error:
            decision, reason = "deny", f"invalid license expression: {error}"
        decisions.append(ComponentDecision(name, str(expression), decision, reason))
    status = max((d.decision for d in decisions), key=DECISIONS.index, default="allow")
    return GateReport(tuple(decisions), status)
