"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

* :func:`parse_license_expression` parses an SPDX license expression with
  ``AND``, ``OR``, ``WITH`` and nested parentheses using a recursive-descent
  parser.  Precedence is ``WITH`` > ``AND`` > ``OR``.  ``WITH`` attaches an
  exception to a single license identifier.  Malformed input, unknown
  operators, or excessive nesting raise :class:`LicenseExpressionError`
  (fail-closed).

* :class:`LicensePolicy` holds three lists: ``allowed``, ``denied`` and
  ``review`` (copyleft review).  Each license is decided on its own first:
  a license on the denylist (or on no list at all) is ``deny``, one on the
  review list is ``review``, one on the allowlist is ``allow``; the denylist
  wins when several lists match.  A ``WITH`` term is looked up as a whole
  (``"GPL-2.0-only WITH Classpath-exception-2.0"``) first; if no list names
  the whole, the license alone decides.  Identifiers match case-insensitively.

* The decisions are then combined: ``OR`` takes the best (lowest) decision,
  ``AND`` takes the worst (highest).  Ranking: ``allow`` < ``review`` < ``deny``.

* :func:`evaluate_inventory` judges every component of a dependency
  inventory.  A component whose license is missing, malformed or unparsable is
  denied with a reason, and the remaining components are still judged.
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
    "LicenseRef",
    "And",
    "Or",
    "LicensePolicy",
    "Evaluation",
    "ComponentDecision",
    "GateReport",
    "parse_license_expression",
    "evaluate_expression",
    "evaluate_component",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

#: Maximum parenthesis nesting accepted by the parser (fail-closed guard
#: against stack exhaustion).
MAX_NESTING_DEPTH = 64

_OPERATORS = ("AND", "OR", "WITH")
_ID_RE = re.compile(r"[A-Za-z0-9.:_\-]+\+?")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX license expressions or unknown operators."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally ``+`` and/or ``WITH`` an exception."""

    license_id: str
    plus: bool = False
    exception: str | None = None

    def base_key(self) -> str:
        return self.license_id + ("+" if self.plus else "")

    def __str__(self) -> str:
        text = self.base_key()
        if self.exception is not None:
            text += f" WITH {self.exception}"
        return text


@dataclass(frozen=True)
class And:
    terms: tuple["Node", ...]

    def __str__(self) -> str:
        return "(" + " AND ".join(str(t) for t in self.terms) + ")"


@dataclass(frozen=True)
class Or:
    terms: tuple["Node", ...]

    def __str__(self) -> str:
        return "(" + " OR ".join(str(t) for t in self.terms) + ")"


Node = Union[LicenseRef, And, Or]


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "OP", "LPAREN", "RPAREN"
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
            tokens.append(_Token("LPAREN", ch, i))
            i += 1
        elif ch == ")":
            tokens.append(_Token("RPAREN", ch, i))
            i += 1
        else:
            m = _ID_RE.match(text, i)
            if m is None:
                raise LicenseExpressionError(
                    f"unexpected character {ch!r} at position {i}"
                )
            value = m.group(0)
            kind = "OP" if value in _OPERATORS else "ID"
            tokens.append(_Token(kind, value, i))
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

    def _next(self) -> _Token | None:
        tok = self._peek()
        if tok is not None:
            self._pos += 1
        return tok

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} in {self._text!r}")

    def _describe(self, tok: _Token) -> str:
        return f"{tok.value!r} at position {tok.pos}"

    # grammar -------------------------------------------------------------
    # expr      := and_expr ( "OR" and_expr )*
    # and_expr  := with_expr ( "AND" with_expr )*
    # with_expr := atom ( "WITH" exception-id )?
    # atom      := license-id | "(" expr ")"
    def parse(self) -> Node:
        if not self._tokens:
            raise self._error("empty license expression")
        node = self._parse_or(0)
        tok = self._peek()
        if tok is not None:
            if tok.kind == "ID" and tok.value.upper() in _OPERATORS:
                raise self._error(
                    f"operator {tok.value!r} must be upper case at position {tok.pos}"
                )
            if tok.kind == "ID":
                raise self._error(f"unknown operator {self._describe(tok)}")
            if tok.kind == "RPAREN":
                raise self._error(f"unbalanced ')' at position {tok.pos}")
            raise self._error(f"unexpected token {self._describe(tok)}")
        return node

    def _parse_or(self, depth: int) -> Node:
        terms = [self._parse_and(depth)]
        while self._is_op("OR"):
            self._next()
            terms.append(self._parse_and(depth))
        return terms[0] if len(terms) == 1 else Or(tuple(terms))

    def _parse_and(self, depth: int) -> Node:
        terms = [self._parse_with(depth)]
        while self._is_op("AND"):
            self._next()
            terms.append(self._parse_with(depth))
        return terms[0] if len(terms) == 1 else And(tuple(terms))

    def _parse_with(self, depth: int) -> Node:
        atom = self._parse_atom(depth)
        if not self._is_op("WITH"):
            return atom
        # A parenthesised group, e.g. "(MIT) WITH x", is not a license identifier.
        if self._tokens[self._pos - 1].kind == "RPAREN" or not isinstance(atom, LicenseRef):
            raise self._error(f"WITH must follow a license identifier at position {self._peek().pos}")
        self._next()
        exc = self._next()
        if exc is None:
            raise self._error("missing exception identifier after 'WITH'")
        if exc.kind != "ID" or exc.value.endswith("+"):
            raise self._error(f"expected exception identifier, got {self._describe(exc)}")
        if exc.value.upper() in _OPERATORS:
            raise self._error(f"expected exception identifier, got {self._describe(exc)}")
        return LicenseRef(atom.license_id, atom.plus, exc.value)

    def _parse_atom(self, depth: int) -> Node:
        tok = self._next()
        if tok is None:
            raise self._error("unexpected end of expression")
        if tok.kind == "ID":
            if tok.value.upper() in _OPERATORS:  # lower-case operator words are typos, not ids
                raise self._error(f"unexpected operator {self._describe(tok)}")
            plus = tok.value.endswith("+")
            ident = tok.value[:-1] if plus else tok.value
            return LicenseRef(ident, plus)
        if tok.kind == "LPAREN":
            if depth + 1 > MAX_NESTING_DEPTH:
                raise self._error(f"parentheses nested deeper than {MAX_NESTING_DEPTH}")
            node = self._parse_or(depth + 1)
            close = self._next()
            if close is None or close.kind != "RPAREN":
                raise self._error(f"missing ')' for '(' at position {tok.pos}")
            return node
        if tok.kind == "OP":
            raise self._error(f"expected license identifier, got operator {self._describe(tok)}")
        raise self._error(f"expected license identifier, got {self._describe(tok)}")

    def _is_op(self, name: str) -> bool:
        tok = self._peek()
        return tok is not None and tok.kind == "OP" and tok.value == name


def parse_license_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` on any malformed input.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm(entry: str) -> str:
    """Normalise a policy/license key: collapse whitespace, upper-case."""
    return " ".join(entry.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license keys."""

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = getattr(self, name)
            object.__setattr__(self, name, frozenset(_norm(v) for v in values))

    def list_decision(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for a key, or ``None`` if unlisted.

        The denylist wins over the review list, which wins over the allowlist.
        """
        k = _norm(key)
        if k in self.denied:
            return DENY, "denylist"
        if k in self.review:
            return REVIEW, "review list"
        if k in self.allowed:
            return ALLOW, "allowlist"
        return None


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    decision: str
    reasons: tuple[str, ...]


def _lookup_license(ref: LicenseRef, policy: LicensePolicy) -> Evaluation:
    # 1. The whole "ID WITH EXCEPTION" term, if some list names it.
    candidates: list[str] = []
    if ref.exception is not None:
        candidates.append(f"{ref.base_key()} WITH {ref.exception}")
    # 2. The license alone (with its "+" if present).
    candidates.append(ref.base_key())
    # 3. Plain id for "X+" when only "X" is listed.
    if ref.plus:
        candidates.append(ref.license_id)

    for key in candidates:
        found = policy.list_decision(key)
        if found is not None:
            decision, list_name = found
            return Evaluation(decision, (f"{key}: {decision} ({list_name})",))
    return Evaluation(DENY, (f"{ref}: deny (not on any policy list)",))


def evaluate_expression(expression: Node | str, policy: LicensePolicy) -> Evaluation:
    """Evaluate an SPDX expression (text or AST) against a policy.

    ``OR`` yields the best decision of its terms, ``AND`` the worst.
    Raises :class:`LicenseExpressionError` if the text is malformed.
    """
    node = parse_license_expression(expression) if isinstance(expression, str) else expression
    return _evaluate_node(node, policy)


def _evaluate_node(node: Node, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, LicenseRef):
        return _lookup_license(node, policy)
    if isinstance(node, (And, Or)):
        results = [_evaluate_node(t, policy) for t in node.terms]
        if isinstance(node, Or):
            best = min(_RANK[r.decision] for r in results)
        else:
            best = max(_RANK[r.decision] for r in results)
        decision = next(d for d, rank in _RANK.items() if rank == best)
        reasons: list[str] = []
        for r in results:
            if _RANK[r.decision] == best:
                reasons.extend(r.reasons)
        return Evaluation(decision, tuple(reasons))
    raise TypeError(f"unknown node type {type(node).__name__}")  # pragma: no cover


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.decision != DENY


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)

    @property
    def passed(self) -> bool:
        return not self.denied


def evaluate_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    """Judge one component (mapping with ``name``, ``version``, ``license``).

    Never raises for bad license data: a missing or malformed license is denied
    with a reason.
    """
    if not isinstance(component, Mapping):
        return ComponentDecision(
            name=str(component), version=None, license=None, decision=DENY,
            reasons=("component is not a mapping",),
        )
    name = component.get("name")
    name_text = name if isinstance(name, str) else repr(name)
    version = component.get("version")
    version_text = version if isinstance(version, str) else None
    license_value = component.get("license")

    if license_value is None:
        reason = "missing license"
        return ComponentDecision(name_text, version_text, None, DENY, (reason,))
    if not isinstance(license_value, str):
        return ComponentDecision(
            name_text, version_text, license_value, DENY,
            (f"malformed license expression: license must be a string, got {type(license_value).__name__}",),
        )
    try:
        evaluation = evaluate_expression(license_value, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name_text, version_text, license_value, DENY,
            (f"malformed license expression: {exc}",),
        )
    return ComponentDecision(
        name_text, version_text, license_value, evaluation.decision, evaluation.reasons
    )


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateReport:
    """Judge every component of an inventory; order is preserved."""
    return GateReport(tuple(evaluate_component(c, policy) for c in components))
