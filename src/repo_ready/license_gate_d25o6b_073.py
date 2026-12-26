"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser::

    expr        := or_expr
    or_expr     := and_expr ( "OR" and_expr )*
    and_expr    := with_expr ( "AND" with_expr )*
    with_expr   := atom ( "WITH" exception_id )?
    atom        := license_id | "(" expr ")"

Every license is first decided on its own (or, when a policy list names the
whole ``ID WITH EXCEPTION`` pair, on that pair):

* on the denylist, or on no list at all -> ``deny``
* on the review (copyleft) list          -> ``review``
* on the allowlist                       -> ``allow``

When several lists name the same license the denylist wins. Compound
expressions are then combined by severity: ``OR`` keeps the best part and
``AND`` keeps the worst part (``allow`` < ``review`` < ``deny``).

Malformed expressions raise :class:`SPDXSyntaxError`. Inside a component
inventory such an error is converted into a ``deny`` decision for that
component only, so the remaining components are still judged.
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
    "SPDXSyntaxError",
    "LicenseNode",
    "CompoundNode",
    "LicensePolicy",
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

# Severity ranking used to combine decisions: higher is worse.
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = {"AND", "OR", "WITH"}
_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<lparen>\()
      | (?P<rparen>\))
      | (?P<word>[A-Za-z0-9][A-Za-z0-9.+\-:_]*)
    )
    """,
    re.VERBOSE,
)


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license identifier, optionally qualified by ``WITH``."""

    license_id: str
    exception: str | None = None

    def key(self) -> str:
        """Normalised policy key: ``ID`` or ``ID WITH EXCEPTION`` (upper case)."""
        base = self.license_id.upper()
        if self.exception is None:
            return base
        return f"{base} WITH {self.exception.upper()}"


@dataclass(frozen=True)
class CompoundNode:
    """A binary ``AND`` or ``OR`` expression."""

    operator: str  # "AND" or "OR"
    left: "Node"
    right: "Node"


Node = Union[LicenseNode, CompoundNode]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"expression must be a string, got {type(text).__name__}")
    tokens: list[tuple[str, str]] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None:
            bad = stripped[pos:].lstrip()[:1] or stripped[pos]
            raise SPDXSyntaxError(f"unexpected character {bad!r} at offset {pos}")
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise SPDXSyntaxError(f"unexpected end of expression: {self._text!r}")
        self._pos += 1
        return token

    @staticmethod
    def _operator(token: tuple[str, str] | None) -> str | None:
        if token is None or token[0] != "word":
            return None
        return token[1].upper() if token[1].upper() in _OPERATORS else None

    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._parse_or()
        leftover = self._peek()
        if leftover is not None:
            raise SPDXSyntaxError(
                f"unexpected token {leftover[1]!r} at position {self._pos} in {self._text!r}"
            )
        return node

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._operator(self._peek()) == "OR":
            self._advance()
            node = CompoundNode("OR", node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while self._operator(self._peek()) == "AND":
            self._advance()
            node = CompoundNode("AND", node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        kind, value = self._advance_atom_start()
        if kind == "lparen":
            node: Node = self._parse_or()
            closing = self._peek()
            if closing is None or closing[0] != "rparen":
                raise SPDXSyntaxError(f"missing closing parenthesis in {self._text!r}")
            self._advance()
            return node

        if self._operator(self._peek()) == "WITH":
            self._advance()
            exc_kind, exc_value = self._advance_atom_start()
            if exc_kind != "word" or self._operator((exc_kind, exc_value)):
                raise SPDXSyntaxError(
                    f"WITH must be followed by an exception identifier, got {exc_value!r}"
                )
            return LicenseNode(value, exc_value)
        return LicenseNode(value)

    def _advance_atom_start(self) -> tuple[str, str]:
        token = self._advance()
        kind, value = token
        if kind == "rparen":
            raise SPDXSyntaxError(f"unexpected ')' in {self._text!r}")
        if kind == "word" and value.upper() in _OPERATORS:
            raise SPDXSyntaxError(
                f"expected license identifier before operator {value!r} in {self._text!r}"
            )
        return kind, value


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for empty, malformed, or unknown-operator input.
    """
    return _Parser(_tokenize(text), text if isinstance(text, str) else "").parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _normalise_ids(values: Iterable[str] | None) -> frozenset[str]:
    result = set()
    for value in values or ():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"invalid license id in policy list: {value!r}")
        result.add(" ".join(value.split()).upper())
    return frozenset(result)


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists.

    Entries are license ids (``"MIT"``) or whole ``ID WITH EXCEPTION`` pairs
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``). Matching is case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise_ids(self.allowed))
        object.__setattr__(self, "denied", _normalise_ids(self.denied))
        object.__setattr__(self, "review", _normalise_ids(self.review))

    def decide_key(self, key: str) -> str | None:
        """Return the decision for one policy key, or ``None`` if no list names it."""
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None

    def decide_license(self, node: LicenseNode) -> str:
        """Decide one license, trying the whole ``ID WITH EXC`` pair first."""
        if node.exception is not None:
            whole = self.decide_key(node.key())
            if whole is not None:
                return whole
        alone = self.decide_key(node.license_id.upper())
        return alone if alone is not None else DENY


def _evaluate_node(node: Node, policy: LicensePolicy) -> str:
    if isinstance(node, LicenseNode):
        return policy.decide_license(node)
    left = _evaluate_node(node.left, policy)
    right = _evaluate_node(node.right, policy)
    if node.operator == "OR":
        return min(left, right, key=_SEVERITY.__getitem__)
    return max(left, right, key=_SEVERITY.__getitem__)


def evaluate_expression(text: str, policy: LicensePolicy) -> str:
    """Return ``allow``, ``review`` or ``deny`` for an SPDX expression.

    Raises :class:`SPDXSyntaxError` if the expression is malformed.
    """
    return _evaluate_node(parse_expression(text), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license_expression: Any
    decision: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """The gate passes only when every component is allowed (fail-closed)."""
        return all(d.passed for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def evaluate_component(name: str, license_expression: Any, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component. Missing or malformed licenses are denied with a reason."""
    if license_expression is None or (
        isinstance(license_expression, str) and not license_expression.strip()
    ):
        return ComponentDecision(name, license_expression, DENY, "missing license")
    try:
        decision = evaluate_expression(license_expression, policy)
    except SPDXSyntaxError as exc:
        return ComponentDecision(name, license_expression, DENY, f"malformed license: {exc}")
    reasons = {
        ALLOW: "license allowed by policy",
        REVIEW: "license on copyleft review list",
        DENY: "license denied by policy or not on any list",
    }
    return ComponentDecision(name, license_expression, decision, reasons[decision])


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateReport:
    """Judge every component in an inventory of ``{"name": ..., "license": ...}`` mappings."""
    decisions = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            decisions.append(
                ComponentDecision(f"#{index}", None, DENY, "malformed component entry")
            )
            continue
        name = component.get("name")
        name_text = name if isinstance(name, str) and name else f"#{index}"
        decisions.append(evaluate_component(name_text, component.get("license"), policy))
    return GateReport(tuple(decisions))
