"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with this grammar::

    expr      := and_expr ( "OR" and_expr )*
    and_expr  := with_expr ( "AND" with_expr )*
    with_expr := primary ( "WITH" exception-id )?
    primary   := license-id | "(" expr ")"

``AND`` binds tighter than ``OR``; ``WITH`` attaches an exception to a single
simple license id.  Operators and identifiers are case-insensitive.  Malformed
input raises :class:`SPDXSyntaxError`; unrecognised operators (``XOR``, ``&&``,
``|``...) raise :class:`UnknownOperatorError`, a subclass of it.

Policy decisions are per license, not per expression text:

- a ``WITH`` pair (``"GPL-2.0-only WITH Classpath-exception-2.0"``) is looked
  up as a whole first; if no list names the whole, the license id alone decides;
- a license on the denylist is denied even if it is also allowed or reviewed;
- a license on the copyleft-review list needs review;
- a license on the allowlist is allowed;
- a license on no list is denied (fail-closed).

Expressions combine with ``OR`` taking the best outcome of its operands and
``AND`` the worst, ordering ``allow`` < ``review`` < ``deny``.  A component
whose license is missing or malformed is denied with a reason; the other
components are still judged.  The gate passes only when every component is
``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "parse_spdx_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class LicenseExpressionError(ValueError):
    """Base class for license expression errors."""


class SPDXSyntaxError(LicenseExpressionError):
    """The expression is malformed."""


class UnknownOperatorError(SPDXSyntaxError):
    """The expression uses an operator that is not AND, OR or WITH."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A simple license id, optionally with a ``WITH`` exception id."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]

# ---------------------------------------------------------------------------
# Tokenizer and parser
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+:_-]*")
_OPERATOR_CHARS = set("&|!^~*/\\")
_KEYWORDS = {"AND", "OR", "WITH"}

# Token kinds
_ID, _KW, _LPAREN, _RPAREN, _END = "ID", "KW", "(", ")", "END"


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(_Token(_LPAREN, ch, i))
            i += 1
        elif ch == ")":
            tokens.append(_Token(_RPAREN, ch, i))
            i += 1
        elif ch in _OPERATOR_CHARS:
            raise UnknownOperatorError(f"unknown operator {ch!r} at position {i} in {text!r}")
        else:
            m = _ID_RE.match(text, i)
            if m is None:
                raise SPDXSyntaxError(f"unexpected character {ch!r} at position {i} in {text!r}")
            word = m.group(0)
            kind = _KW if word.upper() in _KEYWORDS else _ID
            tokens.append(_Token(kind, word, i))
            i = m.end()
    tokens.append(_Token(_END, "", n))
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.index = 0

    def _peek(self) -> _Token:
        return self.tokens[self.index]

    def _advance(self) -> _Token:
        tok = self.tokens[self.index]
        self.index += 1
        return tok

    def _fail(self, message: str, tok: _Token) -> SPDXSyntaxError:
        where = "end of expression" if tok.kind == _END else f"{tok.value!r} at position {tok.pos}"
        return SPDXSyntaxError(f"{message} at {where} in {self.text!r}")

    def parse(self) -> Node:
        if self._peek().kind == _END:
            raise self._fail("empty expression", self._peek())
        node = self._expr()
        tok = self._peek()
        if tok.kind != _END:
            if tok.kind == _RPAREN:
                raise self._fail("unbalanced ')'", tok)
            if tok.kind == _ID and tok.value.isalpha() and tok.value.isupper():
                raise UnknownOperatorError(
                    f"unknown operator {tok.value!r} at position {tok.pos} in {self.text!r}"
                )
            raise self._fail("expected an operator", tok)
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while self._is_keyword("OR"):
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._is_keyword("AND"):
            self._advance()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        tok = self._peek()
        if tok.kind == _LPAREN:
            self._advance()
            node = self._expr()
            close = self._peek()
            if close.kind != _RPAREN:
                raise self._fail("expected ')'", close)
            self._advance()
            return node
        if tok.kind != _ID:
            raise self._fail("expected a license id or '('", tok)
        self._advance()
        if self._is_keyword("WITH"):
            self._advance()
            exc = self._peek()
            if exc.kind != _ID:
                raise self._fail("expected an exception id after WITH", exc)
            self._advance()
            return License(tok.value, exc.value)
        return License(tok.value)

    def _is_keyword(self, word: str) -> bool:
        tok = self._peek()
        return tok.kind == _KW and tok.value.upper() == word


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for unrecognised operators.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm(ids: Iterable[str]) -> frozenset[str]:
    out = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"invalid license id in policy: {item!r}")
        out.add(item.strip().upper())
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Entries are either a license id (``"MIT"``) or a whole ``WITH`` pair
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``).  Matching is
    case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _norm(self.allowed))
        object.__setattr__(self, "denied", _norm(self.denied))
        object.__setattr__(self, "copyleft_review", _norm(self.copyleft_review))

    def decide_name(self, name: str) -> tuple[str, str] | None:
        """Decide one name (id or whole pair) alone; ``None`` if on no list."""
        key = " ".join(name.split()).upper()
        if key in self.denied:
            return DENY, "denylist"
        if key in self.copyleft_review:
            return REVIEW, "copyleft review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None

    def decide_license(self, lic: License) -> tuple[str, str]:
        """Decide one simple license, trying the whole ``WITH`` pair first."""
        if lic.exception is not None:
            whole = self.decide_name(str(lic))
            if whole is not None:
                return whole
        alone = self.decide_name(lic.license_id)
        if alone is None:
            return DENY, "not on any policy list"
        return alone


def _combine(op: type, left: tuple[str, str], right: tuple[str, str]) -> tuple[str, str]:
    # Decision of the whole node is picked from the operands by rank.
    pick_left = (_RANK[left[0]] <= _RANK[right[0]]) if op is Or else (_RANK[left[0]] >= _RANK[right[0]])
    return left if pick_left else right


def _evaluate_node(node: Node, policy: LicensePolicy, trace: list[tuple[str, str, str]]) -> tuple[str, str]:
    if isinstance(node, License):
        decision, why = policy.decide_license(node)
        trace.append((str(node), decision, why))
        return decision, why
    left = _evaluate_node(node.left, policy, trace)
    right = _evaluate_node(node.right, policy, trace)
    return _combine(type(node), left, right)


@dataclass(frozen=True)
class ExpressionResult:
    """Outcome of evaluating one expression, with per-license trace."""

    expression: str
    decision: str
    leaves: tuple[tuple[str, str, str], ...]

    @property
    def reason(self) -> str:
        return "; ".join(f"{lic}: {dec} ({why})" for lic, dec, why in self.leaves)


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionResult:
    """Evaluate an SPDX expression against the policy.

    Raises the parser's errors for malformed expressions.
    """
    node = parse_spdx_expression(expression)
    trace: list[tuple[str, str, str]] = []
    decision, _ = _evaluate_node(node, policy, trace)
    return ExpressionResult(expression, decision, tuple(trace))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateReport:
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.components)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if not c.passed)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Decide one component record with ``name``, ``version`` and ``license``.

    A missing, empty or malformed license is denied with a reason and never raises.
    """
    name = component.get("name")
    name_text = name if isinstance(name, str) and name.strip() else "<unnamed>"
    version = component.get("version")
    version_text = version if isinstance(version, str) else None
    raw = component.get("license")

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(name_text, version_text, None, DENY, "missing license")
    if not isinstance(raw, str):
        return ComponentDecision(
            name_text, version_text, None, DENY, f"malformed license: expected a string, got {type(raw).__name__}"
        )
    try:
        result = evaluate_expression(raw, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(name_text, version_text, raw, DENY, f"malformed license: {exc}")
    return ComponentDecision(name_text, version_text, raw, result.decision, result.reason)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Judge every component; the gate passes only if all are allowed."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))
