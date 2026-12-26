"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_spdx_expression` turns an SPDX license expression such as
``(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0`` into an
AST using a recursive-descent parser.  Grammar (``AND`` binds tighter than
``OR``, ``WITH`` binds a simple license id to an exception id)::

    expression := and_expr ( OR and_expr )*
    and_expr   := with_expr ( AND with_expr )*
    with_expr  := atom ( WITH exception_id )?
    atom       := license_id | '(' expression ')'

Malformed input, unknown operators and stray characters raise
:class:`SPDXExpressionError`; callers never receive a partial tree.

Every license is first decided on its own (:func:`decide_license`):

- a denylisted license, or one on no list at all, is ``deny``;
- a license on the copyleft review list is ``review``;
- a license on the allowlist is ``allow``;
- when several lists name it, the denylist wins.

For a ``WITH`` term the whole term (``ID WITH EXC``) is looked up first; if no
list names the whole term, the license id alone decides.  Ids are matched
case-insensitively.

Expressions are then combined: ``OR`` takes the best (least restrictive)
decision of its operands, ``AND`` takes the worst.  Ordering is
``allow < review < deny``.

:func:`evaluate_inventory` judges each component of an inventory separately.
A component whose license is missing, non-string or malformed is denied with a
reason, and the remaining components are still judged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "DECISIONS",
    "SPDXExpressionError",
    "License",
    "With",
    "And",
    "Or",
    "Node",
    "parse_spdx_expression",
    "LicensePolicy",
    "ComponentDecision",
    "PolicyReport",
    "decide_license",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
#: Decisions ordered from least to most restrictive.
DECISIONS = (ALLOW, REVIEW, DENY)
_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad tokens."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A simple license id, e.g. ``MIT``."""

    id: str


@dataclass(frozen=True)
class With:
    """A license id qualified by an exception, e.g. ``GPL-2.0-only WITH X``."""

    license: str
    exception: str


@dataclass(frozen=True)
class And:
    operands: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Node", ...]


Node = Union[License, With, And, Or]


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-+:]*)
  | (?P<bad>.)
    """,
    re.VERBOSE,
)
_OPERATORS = {"AND", "OR", "WITH"}


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup
        value = match.group()
        if kind == "ws":
            continue
        if kind == "bad":
            raise SPDXExpressionError(f"unexpected character {value!r} in {text!r}")
        if kind == "word":
            upper = value.upper()
            if upper in _OPERATORS:
                tokens.append((upper, value))
            else:
                tokens.append(("ID", value))
        else:
            assert kind is not None
            tokens.append((kind, value))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos][0] if self._pos < len(self._tokens) else None

    def _next(self) -> tuple[str, str]:
        if self._pos >= len(self._tokens):
            raise SPDXExpressionError(f"unexpected end of expression {self._text!r}")
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _fail(self, message: str) -> SPDXExpressionError:
        return SPDXExpressionError(f"{message} in {self._text!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise self._fail("empty license expression")
        node = self._expression()
        if self._pos != len(self._tokens):
            value = self._tokens[self._pos][1]
            raise self._fail(f"unexpected token {value!r}")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        atom = self._atom()
        if self._peek() == "WITH":
            self._next()
            if not isinstance(atom, License):
                raise self._fail("WITH must follow a simple license id")
            kind, value = self._next()
            if kind != "ID":
                raise self._fail(f"expected exception id after WITH, got {value!r}")
            return With(atom.id, value)
        return atom

    def _atom(self) -> Node:
        kind, value = self._next()
        if kind == "ID":
            return License(value)
        if kind == "lparen":
            node = self._expression()
            if self._peek() != "rparen":
                raise self._fail("missing closing parenthesis")
            self._next()
            return node
        raise self._fail(f"expected license id or '(', got {value!r}")


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXExpressionError` for any malformed input, including
    non-string input, empty input, unknown operators and unbalanced parentheses.
    """
    if not isinstance(text, str):
        raise SPDXExpressionError(f"license expression must be a string, got {type(text).__name__}")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX ids.

    Entries are license ids (``GPL-2.0-only``) or whole ``WITH`` terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).  Matching is
    case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = getattr(self, name)
            object.__setattr__(self, name, frozenset(_norm(v) for v in values))

    def lookup(self, key: str) -> str | None:
        """Return the decision for a single key, or ``None`` if no list names it.

        The denylist is checked first, so it wins over the other lists.
        """
        normalized = _norm(key)
        if normalized in self.denied:
            return DENY
        if normalized in self.review:
            return REVIEW
        if normalized in self.allowed:
            return ALLOW
        return None


def decide_license(node: Node, policy: LicensePolicy) -> str:
    """Decide one license term on its own, without combining operators.

    Only :class:`License` and :class:`With` nodes are accepted.
    """
    if isinstance(node, With):
        whole = policy.lookup(f"{node.license} WITH {node.exception}")
        if whole is not None:
            return whole
        node_id = node.license
    elif isinstance(node, License):
        node_id = node.id
    else:
        raise TypeError("decide_license takes a single license term")
    decision = policy.lookup(node_id)
    return DENY if decision is None else decision


def evaluate_expression(node: Node, policy: LicensePolicy) -> str:
    """Combine per-license decisions over an AST: OR takes the best, AND the worst."""
    if isinstance(node, (License, With)):
        return decide_license(node, policy)
    if isinstance(node, Or):
        return min((evaluate_expression(op, policy) for op in node.operands), key=_RANK.__getitem__)
    if isinstance(node, And):
        return max((evaluate_expression(op, policy) for op in node.operands), key=_RANK.__getitem__)
    raise TypeError(f"unknown AST node: {node!r}")


# --------------------------------------------------------------------------
# Component inventory
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reason: str


@dataclass(frozen=True)
class PolicyReport:
    decisions: tuple[ComponentDecision, ...] = ()

    @property
    def passed(self) -> bool:
        """The gate passes only when every component is ``allow``."""
        return all(d.decision == ALLOW for d in self.decisions)

    def by_decision(self, decision: str) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == decision)


def evaluate_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    """Judge one inventory component. Never raises for a bad license value."""
    name = str(component.get("name", ""))
    version = component.get("version")
    license_value = component.get("license")
    if not isinstance(license_value, str) or not license_value.strip():
        return ComponentDecision(
            name, version, license_value, DENY, "missing or non-string license"
        )
    try:
        node = parse_spdx_expression(license_value)
    except SPDXExpressionError as exc:
        return ComponentDecision(name, version, license_value, DENY, f"malformed license: {exc}")
    decision = evaluate_expression(node, policy)
    reason = {
        ALLOW: "license satisfies allowlist",
        REVIEW: "license requires copyleft review",
        DENY: "license denied by policy or not on any list",
    }[decision]
    return ComponentDecision(name, version, license_value, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> PolicyReport:
    """Judge every component of an inventory independently."""
    return PolicyReport(tuple(evaluate_component(c, policy) for c in components))
