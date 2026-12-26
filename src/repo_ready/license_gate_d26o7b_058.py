"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with this grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license_id [ "WITH" exception_id ]

``AND`` binds tighter than ``OR``; ``WITH`` attaches an exception to a single
license id.  Operators are case-insensitive.  Anything that does not fit the
grammar (unbalanced parentheses, dangling operators, unknown operators such as
``XOR``, empty input, nesting beyond :data:`MAX_DEPTH`) raises
:class:`LicenseExpressionError`.

Policy decisions are made per license leaf:

- a leaf of the form ``ID WITH EXCEPTION`` is first looked up as a whole
  (``"GPL-2.0-only WITH CLASSPATH-EXCEPTION-2.0"``); if any list names the
  whole, that list decides;
- otherwise the license id alone decides;
- an id on the denylist is denied (the denylist wins over every other list);
  an id on the copyleft-review list needs review; an id on the allowlist is
  allowed when it is on no other list; an id on no list is denied.

Severities are ``allow`` < ``review`` < ``deny``.  ``OR`` takes the least
severe of its operands (the consumer may pick the best option) and ``AND``
takes the most severe (all operands apply).  Identifiers match in any case.

A component whose license is missing, non-string, empty or malformed is
denied with a reason, and the remaining components are still judged.  The
parser itself raises :class:`LicenseExpressionError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "MAX_DEPTH",
    "LicenseExpressionError",
    "LicenseLeaf",
    "LicenseCompound",
    "LicensePolicy",
    "ExpressionDecision",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

MAX_DEPTH = 64

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-+:]*)
    """,
    re.VERBOSE,
)

_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseLeaf:
    """A license id, optionally qualified with ``WITH exception``."""

    license_id: str
    exception: str | None = None

    @property
    def text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class LicenseCompound:
    """An ``AND`` or ``OR`` over two or more operands."""

    operator: str  # "AND" or "OR"
    operands: tuple["LicenseNode", ...]


LicenseNode = Union[LicenseLeaf, LicenseCompound]


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "lparen", "rparen", "word", "end"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    if not isinstance(text, str):
        raise LicenseExpressionError("license expression must be a string")
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {text[pos]!r} at position {pos}"
            )
        kind = match.lastgroup
        if kind != "ws":
            value = match.group()
            if kind == "word" and value.upper() in _OPERATORS:
                kind = "op"
                value = value.upper()
            tokens.append(_Token(kind, value, pos))
        pos = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0
        self._depth = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def parse(self) -> LicenseNode:
        if self._peek().kind == "end":
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token.kind == "end":
            return node
        if token.kind == "word":
            raise LicenseExpressionError(
                f"unknown operator {token.value!r} at position {token.pos}"
            )
        if token.kind == "rparen":
            raise LicenseExpressionError(
                f"unbalanced ')' at position {token.pos}"
            )
        raise LicenseExpressionError(
            f"unexpected {token.value!r} at position {token.pos}"
        )

    def _parse_or(self) -> LicenseNode:
        return self._parse_chain("OR", self._parse_and)

    def _parse_and(self) -> LicenseNode:
        return self._parse_chain("AND", self._parse_primary)

    def _parse_chain(self, operator: str, parse_operand: Any) -> LicenseNode:
        operands = [parse_operand()]
        while self._peek().kind == "op" and self._peek().value == operator:
            self._advance()
            operands.append(parse_operand())
        if len(operands) == 1:
            return operands[0]
        return LicenseCompound(operator, tuple(operands))

    def _parse_primary(self) -> LicenseNode:
        token = self._peek()
        if token.kind == "lparen":
            self._advance()
            self._depth += 1
            if self._depth > MAX_DEPTH:
                raise LicenseExpressionError(
                    f"expression nested deeper than {MAX_DEPTH} levels"
                )
            node = self._parse_or()
            closing = self._peek()
            if closing.kind != "rparen":
                raise LicenseExpressionError(
                    f"missing ')' to close '(' at position {token.pos}"
                )
            self._advance()
            self._depth -= 1
            return node
        if token.kind == "word":
            self._advance()
            exception = None
            following = self._peek()
            if following.kind == "op" and following.value == "WITH":
                self._advance()
                exc_token = self._peek()
                if exc_token.kind != "word":
                    raise LicenseExpressionError(
                        f"missing exception id after WITH at position "
                        f"{following.pos}"
                    )
                self._advance()
                exception = exc_token.value
            return LicenseLeaf(token.value, exception)
        if token.kind == "end":
            raise LicenseExpressionError("unexpected end of expression")
        if token.kind == "rparen":
            raise LicenseExpressionError(
                f"unexpected ')' at position {token.pos}"
            )
        raise LicenseExpressionError(
            f"unexpected operator {token.value!r} at position {token.pos}"
        )


def parse_expression(text: str) -> LicenseNode:
    """Parse an SPDX license expression into a tree.

    Raises :class:`LicenseExpressionError` on any malformed input.
    """
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Entries are license ids (``"MIT"``) or whole ``ID WITH EXCEPTION``
    strings.  Matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "copyleft_review"):
            values = getattr(self, name)
            object.__setattr__(
                self, name, frozenset(_norm(str(v)) for v in values)
            )

    def decide_key(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for a normalised key, or None."""
        if key in self.denied:
            return DENY, "denylist"
        if key in self.copyleft_review:
            return REVIEW, "copyleft-review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None


def _decide_leaf(leaf: LicenseLeaf, policy: LicensePolicy) -> tuple[str, str]:
    # A whole "ID WITH EXCEPTION" named in any list decides on its own;
    # otherwise the license id alone decides.
    if leaf.exception is not None:
        found = policy.decide_key(_norm(leaf.text))
        if found is not None:
            decision, list_name = found
            return decision, f"{leaf.text}: {decision} ({list_name})"
    found = policy.decide_key(_norm(leaf.license_id))
    if found is None:
        return DENY, f"{leaf.text}: deny (not on any policy list)"
    decision, list_name = found
    return decision, f"{leaf.text}: {decision} ({list_name})"


def _evaluate_node(
    node: LicenseNode, policy: LicensePolicy, reasons: list[str]
) -> str:
    if isinstance(node, LicenseLeaf):
        decision, reason = _decide_leaf(node, policy)
        reasons.append(reason)
        return decision
    decisions = [_evaluate_node(child, policy, reasons) for child in node.operands]
    if node.operator == "OR":
        return min(decisions, key=_SEVERITY.__getitem__)
    return max(decisions, key=_SEVERITY.__getitem__)


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    decision: str
    reasons: tuple[str, ...] = ()


def evaluate_expression(
    expression: str, policy: LicensePolicy
) -> ExpressionDecision:
    """Evaluate one SPDX expression against ``policy``.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    tree = parse_expression(expression)
    reasons: list[str] = []
    decision = _evaluate_node(tree, policy, reasons)
    return ExpressionDecision(expression, decision, tuple(reasons))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reasons: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


def _component_fields(component: Any) -> tuple[str, str, Any]:
    if not isinstance(component, Mapping):
        return "", "", None
    name = component.get("name")
    version = component.get("version")
    return (
        "" if name is None else str(name),
        "" if version is None else str(version),
        component.get("license"),
    )


def evaluate_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    """Judge one inventory record.  Never raises for bad input; it denies."""
    if not isinstance(component, Mapping):
        return ComponentDecision(
            "", "", "", DENY, ("malformed component: expected a mapping",)
        )
    name, version, license_value = _component_fields(component)
    if not isinstance(license_value, str) or not license_value.strip():
        shown = "" if license_value is None else repr(license_value)
        return ComponentDecision(
            name,
            version,
            "" if license_value is None else str(license_value),
            DENY,
            (f"missing or malformed license {shown}".rstrip(),),
        )
    try:
        result = evaluate_expression(license_value, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, license_value, DENY, (f"malformed license: {exc}",)
        )
    return ComponentDecision(
        name, version, license_value, result.decision, result.reasons
    )


@dataclass(frozen=True)
class GateReport:
    components: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(c.passed for c in self.components)

    def count(self, decision: str) -> int:
        return sum(1 for c in self.components if c.decision == decision)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if not c.passed)


def evaluate_inventory(
    components: Iterable[Any], policy: LicensePolicy
) -> GateReport:
    """Judge every component; the gate passes only if all are allowed."""
    decisions = tuple(evaluate_component(c, policy) for c in components)
    return GateReport(decisions)
