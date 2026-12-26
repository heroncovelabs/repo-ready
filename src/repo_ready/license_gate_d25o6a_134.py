"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression such as
``"(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"`` into a
small syntax tree using a recursive-descent parser.  Grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception-id )?
    primary    := license-id | "(" expression ")"

``AND`` binds tighter than ``OR``; parentheses group.  ``WITH`` attaches an
exception to a single license id.  Operators are upper case, identifiers match
case-insensitively.  Malformed input raises :class:`LicenseExpressionSyntaxError`;
an unrecognised word in operator position (``MIT XOR Apache-2.0``) raises
:class:`UnknownOperatorError`.  Both derive from :class:`LicenseExpressionError`.

:class:`LicensePolicy` holds three lists of ids: ``allowed``, ``denied`` and
``review`` (copyleft review).  Each license is decided on its own:

- a whole ``ID WITH EXCEPTION`` term named in any list decides on its own;
- otherwise the bare license id decides;
- on several lists the denylist wins, then the review list, then the allowlist;
- a license on no list is denied.

Combined decisions use ``allow < review < deny``: ``OR`` takes the best (lowest)
of its operands and ``AND`` the worst (highest).

:func:`evaluate_inventory` judges every component of an inventory.  A component
whose license is missing or malformed is denied with a reason and the other
components are still judged.  The gate passes only when no component is denied
or sent to review.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseExpressionSyntaxError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "Node",
    "parse_expression",
    "LicensePolicy",
    "ExpressionDecision",
    "ComponentDecision",
    "LicenseGateResult",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class LicenseExpressionError(ValueError):
    """Base class for every error raised for a bad license expression."""


class LicenseExpressionSyntaxError(LicenseExpressionError):
    """The expression is malformed (empty, unbalanced, dangling operator, ...)."""


class UnknownOperatorError(LicenseExpressionError):
    """A word appears where an SPDX operator is expected but is not one."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A license id, optionally with a ``WITH`` exception id."""

    id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple["Node", ...]

    def __str__(self) -> str:
        return "(" + " AND ".join(str(o) for o in self.operands) + ")"


@dataclass(frozen=True)
class Or:
    operands: tuple["Node", ...]

    def __str__(self) -> str:
        return "(" + " OR ".join(str(o) for o in self.operands) + ")"


Node = Union[License, And, Or]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------

# An id: letters/digits first, then letters, digits, '.', '-', '+', ':' (for
# DocumentRef-x:LicenseRef-y). A trailing '+' ("or later") is part of the id.
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")
_WORD_RE = re.compile(r"[^\s()]+")

_OPERATORS = ("AND", "OR", "WITH")


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "(", ")"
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
            tokens.append(_Token("(", ch, i))
            i += 1
        elif ch == ")":
            tokens.append(_Token(")", ch, i))
            i += 1
        else:
            m = _WORD_RE.match(text, i)
            assert m is not None  # ch is not space or paren
            word = m.group(0)
            if word in _OPERATORS:
                tokens.append(_Token(word, word, i))
            elif re.fullmatch(r"[A-Za-z]+", word):
                # Purely alphabetic word that is not an SPDX operator ("XOR",
                # "and", "NOT"). Treated as an unknown operator when it sits
                # where an operator or a lone license is not possible.
                tokens.append(_Token("WORD", word, i))
            elif _ID_RE.fullmatch(word):
                tokens.append(_Token("ID", word, i))
            else:
                raise LicenseExpressionSyntaxError(
                    f"invalid character sequence {word!r} at position {i}"
                )
            i = m.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    # helpers -------------------------------------------------------------
    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _error(self, message: str) -> LicenseExpressionSyntaxError:
        return LicenseExpressionSyntaxError(
            f"{message} in license expression {self._text!r}"
        )

    def _describe(self, tok: _Token | None) -> str:
        if tok is None:
            return "end of expression"
        return f"{tok.value!r} at position {tok.pos}"

    def _unexpected(self, tok: _Token | None, expected: str) -> Exception:
        if tok is not None and tok.kind == "WORD":
            return UnknownOperatorError(
                f"unknown operator {tok.value!r} at position {tok.pos} "
                f"in license expression {self._text!r}"
            )
        return self._error(f"expected {expected}, got {self._describe(tok)}")

    # grammar -------------------------------------------------------------
    def parse(self) -> Node:
        if not self._tokens:
            raise self._error("empty license expression")
        node = self._expression()
        tok = self._peek()
        if tok is not None:
            raise self._unexpected(tok, "end of expression")
        return node

    def _expression(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() is not None and self._peek().kind == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() is not None and self._peek().kind == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Node:
        node = self._primary()
        if self._peek() is not None and self._peek().kind == "WITH":
            if not isinstance(node, License) or node.exception is not None:
                raise self._error("WITH must follow a single license id")
            self._advance()
            tok = self._peek()
            if tok is None or tok.kind not in ("ID", "WORD"):
                raise self._unexpected(tok, "exception id after WITH")
            self._advance()
            node = License(node.id, tok.value)
        return node

    def _primary(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "ID":
            self._advance()
            return License(tok.value)
        if tok is not None and tok.kind == "WORD":
            # Alphabetic words are license ids too ("MIT", "Unlicense"). Only
            # after AND, OR or '(' does a word followed by more input read as
            # an unknown operator ("MIT AND NOT Apache-2.0").
            prev = self._tokens[self._pos - 1] if self._pos > 0 else None
            nxt = self._tokens[self._pos + 1] if self._pos + 1 < len(self._tokens) else None
            after_operator = prev is not None and prev.kind in ("AND", "OR", "(")
            followed_by_more = nxt is not None and nxt.kind not in (")", "AND", "OR", "WITH")
            if after_operator and followed_by_more:
                raise self._unexpected(tok, "license id")
            self._advance()
            return License(tok.value)
        if tok is not None and tok.kind == "(":
            self._advance()
            inner = self._expression()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise self._unexpected(closing, "')'")
            self._advance()
            return inner
        raise self._unexpected(tok, "license id or '('")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for unrecognised operators.  Non-string input
    raises :class:`LicenseExpressionSyntaxError` too.
    """
    if not isinstance(text, str):
        raise LicenseExpressionSyntaxError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _key(text: str) -> str:
    """Normalise an id or ``ID WITH EXCEPTION`` term for list lookup."""
    return " ".join(text.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Entries are matched case-insensitively.  An entry may also be a whole
    ``ID WITH EXCEPTION`` term, which then takes precedence over the bare id.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", frozenset(_key(s) for s in allowed))
        object.__setattr__(self, "denied", frozenset(_key(s) for s in denied))
        object.__setattr__(self, "review", frozenset(_key(s) for s in review))

    def lists_naming(self, key: str) -> list[str]:
        """Return which lists name ``key`` (already normalised)."""
        found = []
        if key in self.denied:
            found.append(DENY)
        if key in self.review:
            found.append(REVIEW)
        if key in self.allowed:
            found.append(ALLOW)
        return found


def _decide_names(policy: LicensePolicy, key: str) -> tuple[str | None, str]:
    """Return (decision, reason) for a name, or (None, '') when on no list."""
    if key in policy.denied:
        return DENY, f"{key} is on the denylist"
    if key in policy.review:
        return REVIEW, f"{key} is on the copyleft review list"
    if key in policy.allowed:
        return ALLOW, f"{key} is on the allowlist"
    return None, ""


@dataclass(frozen=True)
class ExpressionDecision:
    """Decision for one expression, with the reason that decided it."""

    decision: str  # ALLOW, REVIEW or DENY
    reason: str


def _decide_license(lic: License, policy: LicensePolicy) -> ExpressionDecision:
    if lic.exception is not None:
        whole = _key(str(lic))
        decision, reason = _decide_names(policy, whole)
        if decision is not None:
            return ExpressionDecision(decision, reason)
    decision, reason = _decide_names(policy, _key(lic.id))
    if decision is not None:
        return ExpressionDecision(decision, reason)
    return ExpressionDecision(DENY, f"{_key(lic.id)} is on no policy list")


def _evaluate_node(node: Node, policy: LicensePolicy) -> ExpressionDecision:
    if isinstance(node, License):
        return _decide_license(node, policy)
    parts = [_evaluate_node(child, policy) for child in node.operands]
    if isinstance(node, Or):
        # OR: the consumer may pick the best operand.
        best = min(parts, key=lambda p: _RANK[p.decision])
        return ExpressionDecision(best.decision, f"OR picks: {best.reason}")
    # AND: every operand applies, so the worst one decides.
    worst = max(parts, key=lambda p: _RANK[p.decision])
    return ExpressionDecision(worst.decision, f"AND requires: {worst.reason}")


def evaluate_expression(text: str, policy: LicensePolicy) -> ExpressionDecision:
    """Parse and decide one license expression.

    Raises the parser's :class:`LicenseExpressionError` subclasses on bad input.
    """
    return _evaluate_node(parse_expression(text), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str  # ALLOW, REVIEW or DENY
    reason: str


def evaluate_component(
    component: Mapping[str, Any], policy: LicensePolicy
) -> ComponentDecision:
    """Judge one component mapping with ``name``, ``version`` and ``license``.

    A missing, non-string, or malformed license is denied with a reason; this
    function never raises for bad input.
    """
    name = component.get("name")
    name_text = str(name) if name not in (None, "") else "<unnamed>"
    version = component.get("version")
    version_text = None if version is None else str(version)
    lic = component.get("license")
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(
            name_text, version_text, None, DENY, "license is missing"
        )
    try:
        result = evaluate_expression(lic, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name_text, version_text, str(lic), DENY, f"invalid license: {exc}"
        )
    return ComponentDecision(
        name_text, version_text, lic, result.decision, result.reason
    )


@dataclass(frozen=True)
class LicenseGateResult:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def evaluate_inventory(
    components: Sequence[Mapping[str, Any]], policy: LicensePolicy
) -> LicenseGateResult:
    """Judge every component; the gate passes only if all are allowed."""
    return LicenseGateResult(
        tuple(evaluate_component(c, policy) for c in components)
    )
