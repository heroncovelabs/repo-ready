"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

* :func:`parse_expression` turns an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) into a tree using a recursive-descent parser.
  Malformed text and unknown operators raise :class:`SPDXSyntaxError` (or its
  subclass :class:`UnknownOperatorError`); nothing is guessed.
* Each simple license is decided first against :class:`LicensePolicy`:
  deny if it is on the denylist or on no list at all, review if it is on the
  copyleft review list, allow if it is on the allowlist.  When several lists
  match, the denylist wins, then review.
* Compound expressions are combined on that order: ``OR`` takes the best
  decision of its operands, ``AND`` the worst.
* ``LICENSE WITH EXCEPTION`` is first looked up as a whole (for example
  ``GPL-2.0-only WITH Classpath-exception-2.0``); if no list names the whole,
  the license alone decides.
* :func:`evaluate_inventory` judges every component separately.  A component
  with a missing or malformed license is denied with a reason, and the other
  components are still judged.

Identifiers match case-insensitively.  The gate passes only when every
component is allowed; a copyleft review item is not a pass.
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
    "LicenseExpressionError",
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "License",
    "And",
    "Or",
    "Node",
    "LicensePolicy",
    "Verdict",
    "ComponentDecision",
    "GateResult",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}
_RESERVED = frozenset({"AND", "OR", "WITH"})
_ID_RE = re.compile(r"[A-Za-z0-9.\-+:_]+")


class LicenseExpressionError(ValueError):
    """Base class for license expression problems."""


class SPDXSyntaxError(LicenseExpressionError):
    """The expression is malformed (fail-closed; never guessed)."""


class UnknownOperatorError(SPDXSyntaxError):
    """The expression uses an operator this evaluator does not know."""


# ---------------------------------------------------------------------------
# Expression tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A simple license identifier, optionally with ``WITH`` exception."""

    identifier: str
    exception: str | None = None


@dataclass(frozen=True)
class And:
    operands: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Node", ...]


Node = Union[License, And, Or]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


@dataclass
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "(", ")"
    text: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "()":
            tokens.append(_Token(ch, ch, i))
            i += 1
            continue
        match = _ID_RE.match(text, i)
        if match is None:
            raise SPDXSyntaxError(f"unexpected character {ch!r} at position {i}")
        word = match.group(0)
        upper = word.upper()
        if upper in _RESERVED:
            # Operators are matched case-insensitively; anything else is an id.
            kind = upper
        else:
            kind = "ID"
        tokens.append(_Token(kind, word, i))
        i = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _fail(self, message: str) -> SPDXSyntaxError:
        return SPDXSyntaxError(f"{message} in expression {self._text!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise self._fail("empty expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            if tok.kind == "ID":
                raise UnknownOperatorError(
                    f"unknown operator {tok.text!r} at position {tok.pos} in expression {self._text!r}"
                )
            raise self._fail(f"unexpected {tok.text!r} at position {tok.pos}")
        return node

    # expr := and_expr ( OR and_expr )*
    def _expr(self) -> Node:
        operands = [self._and_expr()]
        while self._peek() is not None and self._peek().kind == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    # and_expr := with_expr ( AND with_expr )*
    def _and_expr(self) -> Node:
        operands = [self._with_expr()]
        while self._peek() is not None and self._peek().kind == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    # with_expr := primary ( WITH ID )?   -- WITH applies to a simple license only
    def _with_expr(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "(":
            self._advance()
            inner = self._expr()
            close = self._peek()
            if close is None or close.kind != ")":
                raise self._fail("missing ')'")
            self._advance()
            nxt = self._peek()
            if nxt is not None and nxt.kind == "WITH":
                raise self._fail("WITH may only follow a simple license, not a parenthesised group")
            return inner
        ident = self._primary_id()
        nxt = self._peek()
        if nxt is not None and nxt.kind == "WITH":
            self._advance()
            exc = self._primary_id()
            return License(ident, exc)
        return License(ident)

    def _primary_id(self) -> str:
        tok = self._peek()
        if tok is None:
            raise self._fail("unexpected end of expression")
        if tok.kind != "ID":
            raise self._fail(f"expected a license id but found {tok.text!r} at position {tok.pos}")
        self._advance()
        return tok.text


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises :class:`SPDXSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for unrecognised operators.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(text.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft review list of SPDX ids.

    Entries are compared case-insensitively.  An entry may also name a whole
    ``LICENSE WITH EXCEPTION`` pair, e.g. ``"GPL-2.0-only WITH Classpath-exception-2.0"``.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "copyleft_review"):
            values = frozenset(_norm(v) for v in getattr(self, name))
            object.__setattr__(self, name, values)

    def lookup(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for a normalised key, or ``None``.

        The denylist is checked first, then review, then allowlist.
        """
        if key in self.denied:
            return DENY, "denylist"
        if key in self.copyleft_review:
            return REVIEW, "copyleft review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str


def _decide_license(lic: License, policy: LicensePolicy) -> Verdict:
    if lic.exception is not None:
        whole = _norm(f"{lic.identifier} WITH {lic.exception}")
        hit = policy.lookup(whole)
        if hit is not None:
            decision, listname = hit
            return Verdict(decision, f"{whole} is on the {listname}")
    key = _norm(lic.identifier)
    hit = policy.lookup(key)
    if hit is None:
        return Verdict(DENY, f"{key} is on no policy list (fail-closed)")
    decision, listname = hit
    return Verdict(decision, f"{key} is on the {listname}")


def _evaluate(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, License):
        return _decide_license(node, policy)
    verdicts = [_evaluate(child, policy) for child in node.operands]
    if isinstance(node, Or):
        return min(verdicts, key=lambda v: _RANK[v.decision])
    # And: the worst operand decides.
    return max(verdicts, key=lambda v: _RANK[v.decision])


def evaluate_expression(expression: str, policy: LicensePolicy) -> Verdict:
    """Parse and evaluate a license expression.  Raises on malformed input."""
    return _evaluate(parse_expression(expression), policy)


# ---------------------------------------------------------------------------
# Inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only if every component is allowed (review and deny both fail)."""
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def violations(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def _judge_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    name = component.get("name")
    name_text = name if isinstance(name, str) and name else "<unnamed>"
    version = component.get("version")
    version_text = version if isinstance(version, str) else None
    lic = component.get("license")
    base = dict(name=name_text, version=version_text, license=lic)
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(**base, decision=DENY, reason="license is missing")
    try:
        verdict = evaluate_expression(lic, policy) if isinstance(lic, str) else None
    except LicenseExpressionError as exc:
        return ComponentDecision(**base, decision=DENY, reason=f"malformed license: {exc}")
    if verdict is None:
        return ComponentDecision(
            **base, decision=DENY, reason=f"malformed license: expected a string, not {type(lic).__name__}"
        )
    return ComponentDecision(**base, decision=verdict.decision, reason=verdict.reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateResult:
    """Judge each component (mapping with ``name``, ``version``, ``license``).

    Every component gets its own decision; a malformed one never stops the rest.
    """
    decisions = tuple(_judge_component(c, policy) for c in components)
    return GateResult(decisions)
