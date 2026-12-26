"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression (``MIT``,
``Apache-2.0 OR GPL-2.0-only``, ``GPL-2.0-only WITH Classpath-exception-2.0``,
nested parentheses) into an AST using a recursive-descent parser with the
grammar::

    expr    := and_expr ( "OR" and_expr )*
    and_expr := with_expr ( "AND" with_expr )*
    with_expr := primary ( "WITH" exception-id )?
    primary := "(" expr ")" | license-id "+"?

``AND`` binds tighter than ``OR``.  ``WITH`` attaches an exception to a single
license id.  Anything that does not fit the grammar, including unknown
operators, raises :class:`SpdxSyntaxError` (fail-closed).

Policy decisions (see :class:`LicensePolicy`):

- each license is decided on its own first.  A ``LICENSE WITH EXCEPTION``
  term is looked up as a whole; if no list names the whole, the bare license
  decides.  Deny when the id is on the denylist or on no list at all, review
  when it is on the copyleft-review list, allow when it is on the allowlist.
  When several lists name the same id the most restrictive one wins.
- ``OR`` takes the best outcome of its operands (allow < review < deny),
  ``AND`` takes the worst.
- a component whose license is missing, empty or malformed is denied with a
  reason, and the other components are still judged.

Identifiers match case-insensitively; operator keywords are accepted in any
case as well.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxSyntaxError",
    "LicenseNode",
    "LicenseRef",
    "CompoundNode",
    "parse_expression",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally with ``+`` and a ``WITH`` exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def key(self) -> str:
        """Canonical text of the id (``GPL-2.0-only+``), without exception."""
        return self.license_id + ("+" if self.or_later else "")

    def text(self) -> str:
        base = self.key()
        if self.exception is not None:
            return f"{base} WITH {self.exception}"
        return base


@dataclass(frozen=True)
class CompoundNode:
    """``AND`` or ``OR`` over two or more operands."""

    operator: str  # "AND" or "OR"
    operands: tuple["LicenseNode", ...]

    def text(self) -> str:
        return f" {self.operator} ".join(_wrap(o) for o in self.operands)


LicenseNode = LicenseRef | CompoundNode


def _wrap(node: "LicenseNode") -> str:
    if isinstance(node, CompoundNode):
        return f"({node.text()})"
    return node.text()


# ---------------------------------------------------------------------------
# Tokenizer and parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<ident>[A-Za-z0-9][A-Za-z0-9.\-:_]*\+?)
  | (?P<bad>.)
    """,
    re.VERBOSE,
)

_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "ident", "op", "(", ")", "end"
    value: str
    pos: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _TOKEN_RE.finditer(expression):
        kind = match.lastgroup
        text = match.group()
        pos = match.start()
        if kind == "ws":
            continue
        if kind == "bad":
            raise SpdxSyntaxError(f"unexpected character {text!r} at position {pos}")
        if kind == "lparen":
            tokens.append(_Token("(", text, pos))
        elif kind == "rparen":
            tokens.append(_Token(")", text, pos))
        else:
            if text.upper() in _OPERATORS:
                tokens.append(_Token("op", text.upper(), pos))
            else:
                tokens.append(_Token("ident", text, pos))
    tokens.append(_Token("end", "", len(expression)))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._text = expression
        self._tokens = _tokenize(expression)
        self._i = 0

    def _peek(self) -> _Token:
        return self._tokens[self._i]

    def _advance(self) -> _Token:
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def _error(self, message: str, tok: _Token) -> SpdxSyntaxError:
        where = "end of expression" if tok.kind == "end" else f"{tok.value!r} at position {tok.pos}"
        return SpdxSyntaxError(f"{message} ({where}) in {self._text!r}")

    def parse(self) -> LicenseNode:
        if self._peek().kind == "end":
            raise SpdxSyntaxError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok.kind != "end":
            raise self._error("unexpected token", tok)
        return node

    def _expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._peek().kind == "op" and self._peek().value == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else CompoundNode("OR", tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._with_expr()]
        while self._peek().kind == "op" and self._peek().value == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else CompoundNode("AND", tuple(operands))

    def _with_expr(self) -> LicenseNode:
        starts_group = self._peek().kind == "("
        node = self._primary()
        if self._peek().kind == "op" and self._peek().value == "WITH":
            if starts_group or not isinstance(node, LicenseRef):
                raise self._error("WITH must follow a license id", self._peek())
            self._advance()
            exc = self._peek()
            if exc.kind != "ident" or exc.value.endswith("+"):
                raise self._error("expected exception id after WITH", exc)
            self._advance()
            if node.exception is not None:
                raise self._error("only one WITH exception is allowed per license", exc)
            node = LicenseRef(node.license_id, node.or_later, exc.value)
        return node

    def _primary(self) -> LicenseNode:
        tok = self._peek()
        if tok.kind == "(":
            self._advance()
            node = self._expr()
            close = self._peek()
            if close.kind != ")":
                raise self._error("expected ')'", close)
            self._advance()
            return node
        if tok.kind == "ident":
            self._advance()
            or_later = tok.value.endswith("+")
            license_id = tok.value[:-1] if or_later else tok.value
            if not license_id:
                raise self._error("empty license id", tok)
            return LicenseRef(license_id, or_later)
        if tok.kind == "op":
            raise self._error(f"unexpected operator {tok.value}", tok)
        raise self._error("expected license id or '('", tok)


def parse_expression(expression: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for anything malformed, including unknown
    operators, unbalanced parentheses, dangling operators and empty input.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"license expression must be a string, not {type(expression).__name__}")
    return _Parser(expression).parse()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _norm_set(ids: Iterable[str] | None) -> frozenset[str]:
    return frozenset(str(i).strip().upper() for i in (ids or ()) if str(i).strip())


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Entries may be bare ids (``GPL-2.0-only``) or whole ``LICENSE WITH
    EXCEPTION`` terms (``GPL-2.0-only WITH Classpath-exception-2.0``).  All
    matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] | None = None,
        denied: Iterable[str] | None = None,
        copyleft_review: Iterable[str] | None = None,
    ) -> None:
        object.__setattr__(self, "allowed", _norm_set(allowed))
        object.__setattr__(self, "denied", _norm_set(denied))
        object.__setattr__(self, "copyleft_review", _norm_set(copyleft_review))

    def _lists_naming(self, key: str) -> list[str]:
        key = _norm_key(key)
        found = []
        if key in self.denied:
            found.append(DENY)
        if key in self.copyleft_review:
            found.append(REVIEW)
        if key in self.allowed:
            found.append(ALLOW)
        return found

    def decide_id(self, key: str) -> tuple[str, str]:
        """Decide one id (or whole ``X WITH Y`` term) on its own.

        Returns ``(decision, reason)``.  Denylist beats review, review beats
        allow; an id on no list is denied.
        """
        listed = self._lists_naming(key)
        if not listed:
            return DENY, f"{key} is not on any license list"
        best = max(listed, key=_RANK.__getitem__)
        if best == DENY:
            return DENY, f"{key} is on the denylist"
        if best == REVIEW:
            return REVIEW, f"{key} requires copyleft review"
        return ALLOW, f"{key} is on the allowlist"

    def decide_term(self, ref: LicenseRef) -> tuple[str, str]:
        """Decide a license term; a whole ``X WITH Y`` entry takes precedence."""
        if ref.exception is not None:
            whole = f"{ref.key()} WITH {ref.exception}"
            if self._lists_naming(whole):
                return self.decide_id(whole)
            decision, reason = self.decide_id(ref.key())
            return decision, f"{reason} (exception {ref.exception} not listed separately)"
        return self.decide_id(ref.key())


def _norm_key(key: str) -> str:
    # Normalise whitespace and case so "gpl-2.0-only with  x" matches.
    return " ".join(key.split()).upper()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _eval_node(node: LicenseNode, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, LicenseRef):
        return policy.decide_term(node)
    results = [_eval_node(op, policy) for op in node.operands]
    if node.operator == "OR":
        # OR lets the consumer choose: the least restrictive option wins.
        decision, reason = min(results, key=lambda r: _RANK[r[0]])
        return decision, f"OR chose: {reason}"
    # AND imposes every operand: the most restrictive one wins.
    decision, reason = max(results, key=lambda r: _RANK[r[0]])
    return decision, f"AND limited by: {reason}"


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, str]:
    """Parse and evaluate an expression. Returns ``(decision, reason)``.

    Raises :class:`SpdxSyntaxError` if the expression is malformed.
    """
    return _eval_node(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: object
    decision: str  # allow | review | deny
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (review and deny fail)."""
        return all(d.passed for d in self.decisions)

    def by_decision(self, decision: str) -> list[ComponentDecision]:
        return [d for d in self.decisions if d.decision == decision]


def evaluate_component(component: Mapping, policy: LicensePolicy) -> ComponentDecision:
    """Judge one component mapping with ``name``, ``version`` and ``license``.

    Never raises for a bad license: missing, empty or malformed expressions
    are denied with a reason.
    """
    name = component.get("name") if isinstance(component, Mapping) else None
    version = component.get("version") if isinstance(component, Mapping) else None
    lic = component.get("license") if isinstance(component, Mapping) else None
    name_s = str(name) if name is not None else "<unnamed>"
    version_s = None if version is None else str(version)

    def deny(reason: str) -> ComponentDecision:
        return ComponentDecision(name_s, version_s, lic, DENY, reason)

    if not isinstance(component, Mapping):
        return deny("component is not a mapping")
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return deny("license is missing")
    if not isinstance(lic, str):
        return deny(f"license must be a string, not {type(lic).__name__}")
    try:
        decision, reason = evaluate_expression(lic, policy)
    except SpdxSyntaxError as exc:
        return deny(f"malformed license expression: {exc}")
    return ComponentDecision(name_s, version_s, lic, decision, reason)


def evaluate_inventory(components: Iterable[Mapping], policy: LicensePolicy) -> GateReport:
    """Judge every component; a bad one never stops the others from being judged."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))
