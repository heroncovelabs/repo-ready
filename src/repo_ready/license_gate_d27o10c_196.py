"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with this grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id | "(" expression ")"

``AND`` binds tighter than ``OR``; ``WITH`` binds tightest and applies to a
single license id.  Operators are recognised case-insensitively, identifiers
match case-insensitively.  Any malformed input raises
:class:`SpdxSyntaxError`; nothing is ever guessed.

Policy decisions per license (:data:`ALLOW`, :data:`REVIEW`, :data:`DENY`):

- a whole ``ID WITH EXCEPTION`` string named on any list decides on its own;
  otherwise the license id alone decides;
- an id on the denylist is denied, even if it is also on another list;
- an id on the review (copyleft review) list needs review;
- an id on the allowlist is allowed;
- an id on no list is denied (fail-closed).

Expressions combine with the best outcome for ``OR`` (allow beats review beats
deny) and the worst outcome for ``AND``.  So ``AGPL-3.0-only OR WTFPL`` is
denied when neither half is allowed.

:func:`evaluate_inventory` judges every component.  A component whose license
is missing, empty or malformed is denied with a reason; the other components
are still judged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxSyntaxError",
    "LicenseNode",
    "License",
    "And",
    "Or",
    "parse_spdx",
    "Policy",
    "ComponentDecision",
    "InventoryReport",
    "Component",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Lower rank is better for the consumer.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_ID_RE = re.compile(r"[A-Za-z0-9.\-+:_]+")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad ids."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by ``WITH`` an exception."""

    license_id: str
    exception: Optional[str] = None

    def key(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"

    def __str__(self) -> str:
        return self.key()


@dataclass(frozen=True)
class And:
    left: "LicenseNode"
    right: "LicenseNode"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: "LicenseNode"
    right: "LicenseNode"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


LicenseNode = Union[License, And, Or]


# ---------------------------------------------------------------------------
# Tokenizer and parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "LPAREN", "RPAREN"
    text: str
    pos: int


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("LPAREN", ch, i))
            i += 1
        elif ch == ")":
            tokens.append(_Token("RPAREN", ch, i))
            i += 1
        else:
            m = _ID_RE.match(source, i)
            if m is None:
                raise SpdxSyntaxError(
                    f"unexpected character {ch!r} at position {i} in {source!r}"
                )
            word = m.group(0)
            upper = word.upper()
            if upper in ("AND", "OR", "WITH"):
                tokens.append(_Token(upper, word, i))
            else:
                tokens.append(_Token("ID", word, i))
            i = m.end()
    return tokens


class _Parser:
    def __init__(self, source: str, tokens: Sequence[_Token]) -> None:
        self._source = source
        self._tokens = list(tokens)
        self._index = 0

    def _peek(self) -> Optional[_Token]:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> _Token:
        tok = self._tokens[self._index]
        self._index += 1
        return tok

    def _error(self, message: str, tok: Optional[_Token]) -> SpdxSyntaxError:
        where = "end of expression" if tok is None else f"position {tok.pos}"
        return SpdxSyntaxError(f"{message} at {where} in {self._source!r}")

    def parse(self) -> LicenseNode:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            raise self._error(f"unexpected token {leftover.text!r}", leftover)
        return node

    def _expression(self) -> LicenseNode:
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> LicenseNode:
        node = self._with_expr()
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> LicenseNode:
        tok = self._peek()
        if tok is not None and tok.kind == "ID":
            self._advance()
            exception: Optional[str] = None
            nxt = self._peek()
            if nxt is not None and nxt.kind == "WITH":
                self._advance()
                exc = self._peek()
                if exc is None or exc.kind != "ID":
                    raise self._error("expected exception id after WITH", exc)
                self._advance()
                exception = exc.text
            return License(tok.text, exception)
        if tok is not None and tok.kind == "LPAREN":
            self._advance()
            node = self._expression()
            close = self._peek()
            if close is None or close.kind != "RPAREN":
                raise self._error("expected ')'", close)
            self._advance()
            return node
        raise self._error("expected license id or '('", tok)


def parse_spdx(expression: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for empty input, unbalanced parentheses,
    dangling or doubled operators, operators such as ``XOR`` used as ids, and
    characters outside the SPDX id alphabet.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(
            f"license expression must be a string, not {type(expression).__name__}"
        )
    if not expression.strip():
        raise SpdxSyntaxError("empty license expression")
    return _Parser(expression, _tokenize(expression)).parse()


# ---------------------------------------------------------------------------
# Policy evaluation
# ---------------------------------------------------------------------------


def _norm(ids: Iterable[str]) -> frozenset[str]:
    out = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"invalid license id in policy list: {item!r}")
        out.add(" ".join(item.split()).upper())
    return frozenset(out)


@dataclass(frozen=True)
class Policy:
    """Allow, denylist and copyleft-review lists of SPDX ids (case-insensitive).

    Ids may be plain (``GPL-2.0-only``) or whole ``ID WITH EXCEPTION`` strings.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def from_lists(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> "Policy":
        return cls(_norm(allowed), _norm(denied), _norm(copyleft_review))

    def _named(self, key: str) -> bool:
        return key in self.allowed or key in self.denied or key in self.copyleft_review

    def _classify_key(self, key: str) -> str:
        if key in self.denied:
            return DENY
        if key in self.copyleft_review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return DENY  # on no list: fail closed

    def classify_license(self, lic: License) -> str:
        """Decide one license. Whole ``ID WITH EXC`` is looked up first."""
        if lic.exception is not None:
            whole = " ".join(lic.key().split()).upper()
            if self._named(whole):
                return self._classify_key(whole)
        return self._classify_key(lic.license_id.upper())

    def decide(self, node: LicenseNode) -> str:
        if isinstance(node, License):
            return self.classify_license(node)
        left = self.decide(node.left)
        right = self.decide(node.right)
        if isinstance(node, Or):
            return min(left, right, key=_RANK.__getitem__)
        return max(left, right, key=_RANK.__getitem__)


def evaluate_expression(expression: str, policy: Policy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for one SPDX expression.

    Raises :class:`SpdxSyntaxError` if the expression is malformed.
    """
    node = parse_spdx(expression)
    decision = policy.decide(node)
    return decision, f"{expression.strip()} -> {decision}"


@dataclass(frozen=True)
class Component:
    name: str
    license: Optional[str] = None
    version: Optional[str] = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Optional[str]
    decision: str
    reason: str


@dataclass(frozen=True)
class InventoryReport:
    decisions: tuple[ComponentDecision, ...] = ()
    overall: str = ALLOW

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.overall == ALLOW

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == decision]


def _judge_component(component: Component, policy: Policy) -> ComponentDecision:
    raw = component.license
    if raw is None or not isinstance(raw, str) or not raw.strip():
        return ComponentDecision(
            component.name, raw, DENY, "missing license; denied (fail-closed)"
        )
    try:
        decision, reason = evaluate_expression(raw, policy)
    except SpdxSyntaxError as exc:
        return ComponentDecision(
            component.name, raw, DENY, f"malformed license: {exc}"
        )
    return ComponentDecision(component.name, raw, decision, reason)


def evaluate_inventory(
    components: Iterable[Union[Component, Mapping[str, object]]],
    policy: Policy,
) -> InventoryReport:
    """Judge each component; overall is deny > review > allow.

    Mappings with ``name`` and ``license`` keys are accepted as well.  Errors
    on one component never stop the others from being judged.
    """
    decisions: list[ComponentDecision] = []
    for item in components:
        if isinstance(item, Component):
            comp = item
        elif isinstance(item, Mapping):
            comp = Component(
                name=str(item.get("name", "")),
                license=item.get("license"),  # type: ignore[arg-type]
            )
        else:
            comp = Component(name=repr(item), license=None)
        decisions.append(_judge_component(comp, policy))

    overall = ALLOW
    for d in decisions:
        if _RANK[d.decision] > _RANK[overall]:
            overall = d.decision
    return InventoryReport(tuple(decisions), overall)
