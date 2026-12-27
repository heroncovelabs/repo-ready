"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

* :func:`parse` turns an SPDX license expression (``AND``, ``OR``, ``WITH``
  and parentheses) into an AST with a recursive-descent parser.  Malformed
  input raises :class:`SpdxSyntaxError`; an identifier used where an operator
  belongs raises :class:`UnknownOperatorError` (a subclass).
* :class:`LicensePolicy` holds three lists -- ``allowed``, ``denied`` and
  ``review`` (copyleft review).  Each license is decided on its own: a
  denylisted or unlisted license is denied, a review-listed one needs review,
  an allowlisted one is allowed.  When several lists name the same license the
  denylist wins.  A ``LICENSE WITH EXCEPTION`` pair is looked up as a whole
  first; only when no list names the whole does the license alone decide.
* Leaf decisions are combined with the SPDX semantics: ``OR`` takes the best
  decision of its operands, ``AND`` the worst (``allow < review < deny``).
* :func:`evaluate_inventory` judges every component of an inventory.  A
  component with a missing or malformed license is denied with a reason and
  the remaining components are still judged.

Identifiers match case-insensitively.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence, Union

__all__ = [
    "Decision",
    "LicenseGateError",
    "SpdxSyntaxError",
    "UnknownOperatorError",
    "LicenseNode",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "parse",
    "LicensePolicy",
    "Component",
    "LeafVerdict",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_inventory",
]


class LicenseGateError(Exception):
    """Base class for license gate errors."""


class SpdxSyntaxError(LicenseGateError):
    """The SPDX license expression is malformed (fail-closed)."""


class UnknownOperatorError(SpdxSyntaxError):
    """An identifier appears where an operator (AND, OR, WITH) is required."""


class Decision(enum.IntEnum):
    """Policy verdict; larger is more restrictive."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndNode:
    children: tuple["LicenseNode", ...]


@dataclass(frozen=True)
class OrNode:
    children: tuple["LicenseNode", ...]


LicenseNode = Union[LicenseRef, AndNode, OrNode]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[^\s()]+)
    """,
    re.VERBOSE,
)
_IDENT_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.\-:_]*)\+?")
_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "ident", "AND", "OR", "WITH", "lparen", "rparen", "end"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"license expression must be a string, got {type(text).__name__}")
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:  # pragma: no cover - the word pattern covers all else
            raise SpdxSyntaxError(f"unexpected character {text[pos]!r} at position {pos}")
        kind = match.lastgroup
        value = match.group()
        if kind == "ws":
            pass
        elif kind == "lparen":
            tokens.append(_Token("lparen", value, pos))
        elif kind == "rparen":
            tokens.append(_Token("rparen", value, pos))
        else:
            upper = value.upper()
            if upper in _OPERATORS:  # operators are accepted in any case
                tokens.append(_Token(upper, value, pos))
            elif _IDENT_RE.fullmatch(value):
                tokens.append(_Token("ident", value, pos))
            else:
                raise SpdxSyntaxError(f"invalid license identifier {value!r} at position {pos}")
        pos = match.end()
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    """Grammar::

        expr    := and_expr ( OR and_expr )*
        and_expr:= with_expr ( AND with_expr )*
        with_expr := atom ( WITH ident )?
        atom    := '(' expr ')' | ident
    """

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._i = 0

    def _peek(self) -> _Token:
        return self._tokens[self._i]

    def _advance(self) -> _Token:
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def parse(self) -> LicenseNode:
        if self._peek().kind == "end":
            raise SpdxSyntaxError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok.kind == "end":
            return node
        if tok.kind == "ident":
            raise UnknownOperatorError(f"unknown operator {tok.value!r} at position {tok.pos}")
        if tok.kind == "rparen":
            raise SpdxSyntaxError(f"unbalanced ')' at position {tok.pos}")
        raise SpdxSyntaxError(f"unexpected {tok.value!r} at position {tok.pos}")

    def _expr(self) -> LicenseNode:
        children = [self._and_expr()]
        while self._peek().kind == "OR":
            self._advance()
            children.append(self._and_expr())
        return children[0] if len(children) == 1 else OrNode(tuple(children))

    def _and_expr(self) -> LicenseNode:
        children = [self._with_expr()]
        while self._peek().kind == "AND":
            self._advance()
            children.append(self._with_expr())
        return children[0] if len(children) == 1 else AndNode(tuple(children))

    def _with_expr(self) -> LicenseNode:
        tok = self._peek()
        node = self._atom()
        if self._peek().kind != "WITH":
            return node
        with_tok = self._advance()
        if not isinstance(node, LicenseRef) or node.exception is not None or tok.kind == "lparen":
            raise SpdxSyntaxError(
                f"WITH must follow a single license identifier (position {with_tok.pos})"
            )
        exc = self._peek()
        if exc.kind != "ident":
            raise SpdxSyntaxError(f"expected exception identifier after WITH at position {exc.pos}")
        self._advance()
        return LicenseRef(node.license_id, exc.value)

    def _atom(self) -> LicenseNode:
        tok = self._peek()
        if tok.kind == "ident":
            self._advance()
            return LicenseRef(tok.value)
        if tok.kind == "lparen":
            self._advance()
            node = self._expr()
            close = self._peek()
            if close.kind != "rparen":
                raise SpdxSyntaxError(f"missing ')' for '(' at position {tok.pos}")
            self._advance()
            return node
        if tok.kind == "end":
            raise SpdxSyntaxError("unexpected end of license expression")
        if tok.kind in _OPERATORS:
            raise SpdxSyntaxError(f"operator {tok.value!r} where a license was expected at position {tok.pos}")
        raise SpdxSyntaxError(f"unexpected {tok.value!r} at position {tok.pos}")


def parse(expression: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` (or :class:`UnknownOperatorError`) on any
    malformed input.
    """

    return _Parser(_tokenize(expression)).parse()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _key(text: str) -> str:
    """Normalise an identifier or ``ID WITH EXC`` string for comparison."""

    return " ".join(str(text).split()).casefold()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists of license ids.

    Entries may be plain ids (``"MIT"``) or whole ``ID WITH EXCEPTION`` pairs
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  Matching is
    case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_key(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_key(x) for x in self.denied))
        object.__setattr__(self, "review", frozenset(_key(x) for x in self.review))

    def _lookup(self, key: str) -> tuple[Decision, str] | None:
        # Denylist wins when several lists name the same license.
        if key in self.denied:
            return Decision.DENY, "denylist"
        if key in self.review:
            return Decision.REVIEW, "copyleft-review"
        if key in self.allowed:
            return Decision.ALLOW, "allowlist"
        return None

    def decide(self, ref: LicenseRef) -> tuple[Decision, str]:
        """Decide one license (or ``ID WITH EXC`` pair) on its own."""

        if ref.exception is not None:
            whole = self._lookup(_key(ref.text()))
            if whole is not None:
                return whole
        base = self._lookup(_key(ref.license_id))
        if base is not None:
            return base
        return Decision.DENY, "not on any list"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeafVerdict:
    license: str
    decision: Decision
    source: str


def _evaluate(node: LicenseNode, policy: LicensePolicy, leaves: list[LeafVerdict]) -> Decision:
    if isinstance(node, LicenseRef):
        decision, source = policy.decide(node)
        leaves.append(LeafVerdict(node.text(), decision, source))
        return decision
    results = [_evaluate(child, policy, leaves) for child in node.children]
    if isinstance(node, OrNode):
        return min(results)  # OR: consumer picks the least restrictive option
    return max(results)  # AND: all parts apply, so the most restrictive wins


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[Decision, tuple[LeafVerdict, ...]]:
    """Parse and evaluate one expression; return the decision and leaf verdicts."""

    leaves: list[LeafVerdict] = []
    decision = _evaluate(parse(expression), policy, leaves)
    return decision, tuple(leaves)


@dataclass(frozen=True)
class Component:
    name: str
    license: str | None = None
    version: str | None = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: Decision
    reason: str
    leaves: tuple[LeafVerdict, ...] = ()

    @property
    def passed(self) -> bool:
        return self.decision is Decision.ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (review or deny fails)."""

        return all(d.passed for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def _coerce(item: Union[Component, Mapping[str, Any]]) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(
            name=str(item.get("name", "")),
            license=item.get("license"),
            version=item.get("version"),
        )
    raise TypeError(f"unsupported inventory item: {type(item).__name__}")


def _judge(component: Component, policy: LicensePolicy) -> ComponentDecision:
    expr = component.license
    if expr is None or not str(expr).strip():
        return ComponentDecision(
            component.name, component.version, expr, Decision.DENY, "missing license"
        )
    try:
        decision, leaves = evaluate_expression(str(expr), policy)
    except SpdxSyntaxError as exc:
        return ComponentDecision(
            component.name, component.version, expr, Decision.DENY, f"malformed license: {exc}"
        )
    reason = "; ".join(f"{leaf.license}: {leaf.decision.name.lower()} ({leaf.source})" for leaf in leaves)
    return ComponentDecision(component.name, component.version, expr, decision, reason, leaves)


def evaluate_inventory(
    components: Iterable[Union[Component, Mapping[str, Any]]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge every component of an inventory against ``policy``.

    Malformed or missing licenses are denied with a reason; other components
    are still evaluated.
    """

    decisions: Sequence[ComponentDecision] = tuple(_judge(_coerce(c), policy) for c in components)
    return GateReport(tuple(decisions))
