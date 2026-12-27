"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) into an AST with a recursive-descent parser.
  Malformed expressions and unknown operators raise
  :class:`LicenseExpressionError` (or its subclass
  :class:`UnknownOperatorError`); the parser never guesses.
- :class:`LicensePolicy` holds three lists: ``allowed``, ``denied`` and
  ``copyleft_review``.  Ids match case-insensitively.
- Each license is decided on its own: a ``denied`` entry, or an id on no list
  at all, is ``deny``; a ``copyleft_review`` entry is ``review``; an
  ``allowed`` entry is ``allow``.  When several lists name the same id the
  denylist wins, then review, then allow.
- A ``LICENSE WITH EXCEPTION`` term is looked up as a whole first, so a policy
  may allow ``GPL-2.0-only WITH Classpath-exception-2.0`` while denying
  ``GPL-2.0-only``.  If no list names the whole term, the license alone decides.
- Combining: ``OR`` keeps the best (least restrictive) decision of its operands,
  ``AND`` keeps the worst.  Ordering is ``allow < review < deny``.
- :func:`evaluate_components` judges every component of an inventory.  A
  component with a missing or malformed license is denied with a reason and the
  remaining components are still judged.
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
    "LicenseExpressionError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "Node",
    "parse_expression",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "decide_expression",
    "evaluate_components",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Ordering for combining decisions: lower is less restrictive.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class LicenseExpressionError(ValueError):
    """Raised for a malformed SPDX license expression."""


class UnknownOperatorError(LicenseExpressionError):
    """Raised when an alphabetic word is used where an operator belongs."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, optionally with a ``WITH`` exception id."""

    id: str
    exception: str | None = None

    def to_string(self) -> str:
        if self.exception is None:
            return self.id
        return f"{self.id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"

    def to_string(self) -> str:
        return f"({self.left.to_string()} AND {self.right.to_string()})"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"

    def to_string(self) -> str:
        return f"({self.left.to_string()} OR {self.right.to_string()})"


Node = Union[License, And, Or]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([^\s()]+))")
_LICENSE_ID_RE = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9.\-]*\+?"
    r"|DocumentRef-[A-Za-z0-9.\-]+:LicenseRef-[A-Za-z0-9.\-]+)$"
)
_EXCEPTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*$")
_ALPHA_WORD_RE = re.compile(r"^[A-Za-z]+$")
_KEYWORDS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "LP", "RP", "WORD"
    text: str


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    text = expression.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise LicenseExpressionError(
                f"unexpected character {text[pos:].lstrip()[:1]!r} at offset {pos}"
            )
        if match.group(1):
            tokens.append(_Token("LP", "("))
        elif match.group(2):
            tokens.append(_Token("RP", ")"))
        else:
            tokens.append(_Token("WORD", match.group(3)))
        pos = match.end()
    return tokens


class _Parser:
    """Grammar::

        expr     := and_expr ( OR and_expr )*
        and_expr := term ( AND term )*
        term     := primary ( WITH exception )?
        primary  := LICENSE_ID | '(' expr ')'
    """

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _is_keyword(self, token: _Token | None, keyword: str) -> bool:
        return (
            token is not None
            and token.kind == "WORD"
            and token.text.upper() == keyword
        )

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expr()
        leftover = self._peek()
        if leftover is not None:
            self._raise_unexpected(leftover)
        return node

    def _raise_unexpected(self, token: _Token) -> None:
        if token.kind == "WORD" and _ALPHA_WORD_RE.match(token.text):
            raise UnknownOperatorError(
                f"unknown operator {token.text!r} in license expression"
            )
        raise LicenseExpressionError(f"unexpected token {token.text!r}")

    def _expr(self) -> Node:
        node = self._and_expr()
        while self._is_keyword(self._peek(), "OR"):
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._term()
        while self._is_keyword(self._peek(), "AND"):
            self._advance()
            node = And(node, self._term())
        return node

    def _term(self) -> Node:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("expected a license id, found end of expression")
        if token.kind == "LP":
            self._advance()
            node = self._expr()
            closing = self._peek()
            if closing is None or closing.kind != "RP":
                raise LicenseExpressionError("missing closing parenthesis")
            self._advance()
            if self._is_keyword(self._peek(), "WITH"):
                raise LicenseExpressionError(
                    "WITH may only follow a license id, not a parenthesised group"
                )
            return node
        if token.kind == "RP":
            raise LicenseExpressionError("unexpected ')'")
        # token is a WORD: a license id, possibly with WITH.
        if token.text.upper() in _KEYWORDS:
            raise LicenseExpressionError(f"expected a license id, found {token.text!r}")
        self._advance()
        if not _LICENSE_ID_RE.match(token.text):
            raise LicenseExpressionError(f"malformed license id {token.text!r}")
        if not self._is_keyword(self._peek(), "WITH"):
            return License(token.text)
        self._advance()
        exc = self._peek()
        if exc is None or exc.kind != "WORD" or exc.text.upper() in _KEYWORDS:
            raise LicenseExpressionError(
                f"WITH must be followed by an exception id after {token.text!r}"
            )
        self._advance()
        if not _EXCEPTION_ID_RE.match(exc.text):
            raise LicenseExpressionError(f"malformed exception id {exc.text!r}")
        return License(token.text, exc.text)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` on any malformed input and
    :class:`UnknownOperatorError` for an unknown alphabetic operator.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, not {type(expression).__name__}"
        )
    if not expression.strip():
        raise LicenseExpressionError("empty license expression")
    return _Parser(_tokenize(expression)).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm(entry: str) -> str:
    return " ".join(entry.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Entries may be plain license ids or whole ``ID WITH EXCEPTION`` terms.
    Matching is case-insensitive.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    copyleft_review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(e) for e in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(e) for e in self.denied))
        object.__setattr__(
            self, "copyleft_review", frozenset(_norm(e) for e in self.copyleft_review)
        )

    def lookup(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for *key*, or ``None`` if unlisted.

        When several lists name the key the denylist wins, then review, then allow.
        """
        k = _norm(key)
        if k in self.denied:
            return DENY, "denied"
        if k in self.copyleft_review:
            return REVIEW, "copyleft_review"
        if k in self.allowed:
            return ALLOW, "allowed"
        return None


def _best(a: str, b: str) -> str:
    return a if _RANK[a] <= _RANK[b] else b


def _worst(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


def _decide_leaf(node: License, policy: LicensePolicy) -> tuple[str, str]:
    if node.exception is not None:
        whole = policy.lookup(node.to_string())
        if whole is not None:
            decision, list_name = whole
            return decision, f"{node.to_string()} is on the {list_name} list"
    alone = policy.lookup(node.id)
    if alone is None:
        return DENY, f"{node.id} is on no policy list"
    decision, list_name = alone
    return decision, f"{node.id} is on the {list_name} list"


def _decide(node: Node, policy: LicensePolicy) -> tuple[str, str]:
    if isinstance(node, License):
        return _decide_leaf(node, policy)
    left_decision, left_reason = _decide(node.left, policy)
    right_decision, right_reason = _decide(node.right, policy)
    if isinstance(node, Or):
        decision = _best(left_decision, right_decision)
        op = "OR"
    else:
        decision = _worst(left_decision, right_decision)
        op = "AND"
    return decision, f"({left_reason}) {op} ({right_reason})"


def decide_expression(expression: str, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for an SPDX expression.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    return _decide(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str  # ALLOW, REVIEW or DENY
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only if every component is allowed."""
        return all(d.passed for d in self.decisions)

    @property
    def failing(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def evaluate_components(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateReport:
    """Judge every component of an inventory against *policy*.

    Each component is a mapping with ``name``, optional ``version`` and
    ``license`` (an SPDX expression).  A missing, non-string, empty or
    malformed license denies that component with a reason; other components
    are still judged.
    """
    results: list[ComponentDecision] = []
    for component in components:
        name = str(component.get("name") or "<unnamed>")
        version = component.get("version")
        license_value = component.get("license")
        if license_value is None or (
            isinstance(license_value, str) and not license_value.strip()
        ):
            decision, reason = DENY, "license is missing"
        elif not isinstance(license_value, str):
            decision = DENY
            reason = f"license must be a string, not {type(license_value).__name__}"
        else:
            try:
                decision, reason = decide_expression(license_value, policy)
            except LicenseExpressionError as exc:
                decision, reason = DENY, f"malformed license {license_value!r}: {exc}"
        results.append(
            ComponentDecision(
                name=name,
                version=None if version is None else str(version),
                license=license_value,
                decision=decision,
                reason=reason,
            )
        )
    return GateReport(tuple(results))
