"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` parses an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) with a recursive-descent parser.  Anything that is
  not well formed raises :class:`LicenseExpressionError`; the parser never
  guesses.
- :func:`evaluate_expression` judges a parsed or textual expression against a
  :class:`LicensePolicy`.  Every license is first decided on its own: the
  denylist wins, then the copyleft-review list, then the allowlist, and a
  license on no list is denied.  ``A WITH E`` is looked up as a whole first; if
  no list names the whole, the base license alone decides.  ``OR`` keeps the
  best decision of its operands and ``AND`` the worst.
- :func:`evaluate_inventory` judges every component of an inventory and
  returns one :class:`ComponentDecision` per component.  A missing or malformed
  license denies that component with a reason, and the others are still judged.

License ids and exception ids match case-insensitively.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Tuple, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseNode",
    "License",
    "WithException",
    "And",
    "Or",
    "LicensePolicy",
    "LeafDecision",
    "ExpressionDecision",
    "Component",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Severity ranks: higher is worse.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

# Maximum parenthesis nesting accepted; deeper input fails closed instead of
# exhausting the Python recursion limit.
MAX_DEPTH = 64

_OPERATORS = {"AND", "OR", "WITH"}
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+_:\-]*\Z")
_WORD_RE = re.compile(r"[^\s()]+")


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX expression or an unknown operator."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, e.g. ``MIT`` or ``GPL-2.0-only+``."""

    id: str

    def text(self) -> str:
        return self.id


@dataclass(frozen=True)
class WithException:
    """``license WITH exception``."""

    license: License
    exception: str

    def text(self) -> str:
        return f"{self.license.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "LicenseNode"
    right: "LicenseNode"

    def text(self) -> str:
        return f"({self.left.text()} AND {self.right.text()})"


@dataclass(frozen=True)
class Or:
    left: "LicenseNode"
    right: "LicenseNode"

    def text(self) -> str:
        return f"({self.left.text()} OR {self.right.text()})"


LicenseNode = Union[License, WithException, And, Or]


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "LP", "RP", "AND", "OR", "WITH"
    value: str
    pos: int


def _tokenize(text: str) -> list:
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, not {type(text).__name__}"
        )
    tokens = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token("LP", ch, i))
            i += 1
        elif ch == ")":
            tokens.append(_Token("RP", ch, i))
            i += 1
        else:
            m = _WORD_RE.match(text, i)
            word = m.group(0)
            upper = word.upper()
            if upper in _OPERATORS:
                tokens.append(_Token(upper, word, i))
            elif _ID_RE.match(word):
                tokens.append(_Token("ID", word, i))
            else:
                raise LicenseExpressionError(
                    f"invalid token {word!r} at position {i} in {text!r}"
                )
            i = m.end()
    return tokens


class _Parser:
    """Grammar::

        expr    := and_expr ( OR and_expr )*
        and_expr := with_expr ( AND with_expr )*
        with_expr := primary ( WITH EXCEPTION_ID )?
        primary := '(' expr ')' | LICENSE_ID
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0
        self._depth = 0

    def _peek(self) -> Optional[_Token]:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._text!r}")

    def parse(self) -> LicenseNode:
        if not self._tokens:
            raise self._error("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            raise self._unexpected(tok)
        return node

    def _unexpected(self, tok: _Token) -> LicenseExpressionError:
        if tok.kind == "ID":
            return self._error(
                f"unknown or missing operator {tok.value!r} at position {tok.pos}"
            )
        if tok.kind == "RP":
            return self._error(f"unbalanced ')' at position {tok.pos}")
        if tok.kind in _OPERATORS:
            return self._error(f"unexpected operator {tok.value!r} at position {tok.pos}")
        return self._error(f"unexpected token {tok.value!r} at position {tok.pos}")

    def _expr(self) -> LicenseNode:
        node = self._and_expr()
        while (nxt := self._peek()) is not None and nxt.kind == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> LicenseNode:
        node = self._with_expr()
        while (nxt := self._peek()) is not None and nxt.kind == "AND":
            self._advance()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> LicenseNode:
        node = self._primary()
        nxt = self._peek()
        if nxt is not None and nxt.kind == "WITH":
            if not isinstance(node, License):
                raise self._error(
                    f"WITH must follow a license id, not a group, at position {nxt.pos}"
                )
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                raise self._error(f"missing exception id after WITH at position {nxt.pos}")
            self._advance()
            node = WithException(node, exc.value)
        return node

    def _primary(self) -> LicenseNode:
        tok = self._peek()
        if tok is None:
            raise self._error("unexpected end of expression")
        if tok.kind == "LP":
            self._advance()
            self._depth += 1
            if self._depth > MAX_DEPTH:
                raise self._error(f"nesting deeper than {MAX_DEPTH} levels")
            node = self._expr()
            closing = self._peek()
            if closing is None or closing.kind != "RP":
                raise self._error(f"missing ')' for '(' at position {tok.pos}")
            self._advance()
            self._depth -= 1
            return node
        if tok.kind == "ID":
            self._advance()
            return License(tok.value)
        raise self._unexpected(tok)


def parse_expression(text: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input, including
    empty text, unbalanced parentheses, a dangling or unknown operator, a
    ``WITH`` without an exception id, and invalid characters.
    """
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------


def _norm(item: str) -> str:
    return " ".join(str(item).split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list.

    Entries are license ids (``MIT``) or whole ``LICENSE WITH EXCEPTION``
    strings (``GPL-2.0-only WITH Classpath-exception-2.0``).  Matching is
    case-insensitive.
    """

    allowed: frozenset = frozenset()
    denied: frozenset = frozenset()
    copyleft_review: frozenset = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(x) for x in self.denied))
        object.__setattr__(
            self, "copyleft_review", frozenset(_norm(x) for x in self.copyleft_review)
        )

    def classify(self, key: str) -> Tuple[str, str]:
        """Decide one normalised key on its own; return (status, source list)."""
        if key in self.denied:
            return DENY, "denylist"
        if key in self.copyleft_review:
            return REVIEW, "copyleft-review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return DENY, "not on any list"


@dataclass(frozen=True)
class LeafDecision:
    """Decision for one license or ``license WITH exception`` leaf."""

    expression: str
    status: str
    source: str


@dataclass(frozen=True)
class ExpressionDecision:
    """Decision for a whole expression with the leaves that were judged."""

    expression: str
    status: str
    leaves: Tuple[LeafDecision, ...] = ()


def _decide_leaf(node: LicenseNode, policy: LicensePolicy) -> LeafDecision:
    if isinstance(node, WithException):
        whole = _norm(node.text())
        whole_hits = []
        if whole in policy.denied:
            whole_hits.append((DENY, "denylist"))
        if whole in policy.copyleft_review:
            whole_hits.append((REVIEW, "copyleft-review list"))
        if whole in policy.allowed:
            whole_hits.append((ALLOW, "allowlist"))
        if whole_hits:
            status, source = min(whole_hits, key=lambda h: -_RANK[h[0]])
            return LeafDecision(node.text(), status, f"{source} (whole expression)")
        status, source = policy.classify(_norm(node.license.id))
        return LeafDecision(node.text(), status, f"{source} (base license)")
    status, source = policy.classify(_norm(node.id))
    return LeafDecision(node.text(), status, source)


def _judge(node: LicenseNode, policy: LicensePolicy, leaves: list) -> str:
    if isinstance(node, (License, WithException)):
        leaf = _decide_leaf(node, policy)
        leaves.append(leaf)
        return leaf.status
    if isinstance(node, Or):
        left = _judge(node.left, policy, leaves)
        right = _judge(node.right, policy, leaves)
        return min(left, right, key=_RANK.__getitem__)  # best
    if isinstance(node, And):
        left = _judge(node.left, policy, leaves)
        right = _judge(node.right, policy, leaves)
        return max(left, right, key=_RANK.__getitem__)  # worst
    raise LicenseExpressionError(f"unknown expression node {type(node).__name__}")


def evaluate_expression(
    expression: Union[str, LicenseNode], policy: LicensePolicy
) -> ExpressionDecision:
    """Judge an SPDX expression (text or parsed AST) against ``policy``.

    Raises :class:`LicenseExpressionError` if the text is malformed.
    """
    node = parse_expression(expression) if isinstance(expression, str) else expression
    leaves: list = []
    status = _judge(node, policy, leaves)
    return ExpressionDecision(node.text(), status, tuple(leaves))


# --------------------------------------------------------------------------
# Inventory gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    name: str
    license: Optional[str] = None


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Optional[str]
    status: str
    reason: str
    leaves: Tuple[LeafDecision, ...] = ()


@dataclass(frozen=True)
class GateReport:
    decisions: Tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (fail-closed)."""
        return all(d.status == ALLOW for d in self.decisions)

    def counts(self) -> dict:
        out = {ALLOW: 0, REVIEW: 0, DENY: 0}
        for d in self.decisions:
            out[d.status] += 1
        return out


def _as_component(item: Union[Component, Mapping]) -> Component:
    if isinstance(item, Component):
        return item
    if isinstance(item, Mapping):
        return Component(str(item.get("name", "")), item.get("license"))
    raise TypeError(f"unsupported component {type(item).__name__}")


def _decide_component(comp: Component, policy: LicensePolicy) -> ComponentDecision:
    lic = comp.license
    if lic is None or not isinstance(lic, str) or not lic.strip():
        return ComponentDecision(
            comp.name, lic, DENY, "missing license: no license declared"
        )
    try:
        decision = evaluate_expression(lic, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            comp.name, lic, DENY, f"malformed license expression: {exc}"
        )
    reasons = "; ".join(f"{leaf.expression} {leaf.status} ({leaf.source})"
                        for leaf in decision.leaves)
    return ComponentDecision(
        comp.name,
        lic,
        decision.status,
        f"{decision.status}: {reasons}",
        decision.leaves,
    )


def evaluate_inventory(
    components: Iterable[Union[Component, Mapping]], policy: LicensePolicy
) -> GateReport:
    """Judge every component; one decision per component, in input order."""
    return GateReport(
        tuple(_decide_component(_as_component(c), policy) for c in components)
    )
