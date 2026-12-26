"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed with a recursive-descent parser implementing the
grammar (precedence: WITH > AND > OR)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id "+"? | "(" expression ")"

Each individual license is decided first against the policy (denylist wins,
unknown ids are denied). OR then takes the best decision of its operands and
AND takes the worst. A ``LICENSE WITH EXCEPTION`` pair is looked up as a whole
before falling back to the license alone.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad tokens."""


class Decision(enum.IntEnum):
    """Ordered from best (ALLOW) to worst (DENY)."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")
_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "PLUS", "LPAREN", "RPAREN"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    if not isinstance(text, str):
        raise SPDXSyntaxError("license expression must be a string")
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(_Token("LPAREN", ch, i))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Token("RPAREN", ch, i))
            i += 1
            continue
        if ch == "+":
            tokens.append(_Token("PLUS", ch, i))
            i += 1
            continue
        match = _ID_RE.match(text, i)
        if match is None:
            raise SPDXSyntaxError(f"unexpected character {ch!r} at position {i}")
        word = match.group(0)
        upper = word.upper()
        if upper in _OPERATORS:
            tokens.append(_Token(upper, word, i))
        else:
            tokens.append(_Token("ID", word, i))
        i = match.end()
    return tokens


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    license_id: str
    or_later: bool = False
    exception: Optional[str] = None

    @property
    def text(self) -> str:
        out = self.license_id + ("+" if self.or_later else "")
        if self.exception is not None:
            out += f" WITH {self.exception}"
        return out


@dataclass(frozen=True)
class AndNode:
    left: Any
    right: Any


@dataclass(frozen=True)
class OrNode:
    left: Any
    right: Any


# ---------------------------------------------------------------------------
# Recursive-descent parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> Optional[_Token]:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise SPDXSyntaxError("unexpected end of expression")
        self._pos += 1
        return tok

    def parse(self) -> Any:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            raise SPDXSyntaxError(
                f"unexpected token {leftover.value!r} at position {leftover.pos}"
            )
        return node

    def _expression(self) -> Any:
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            node = OrNode(node, self._and_expr())
        return node

    def _and_expr(self) -> Any:
        node = self._with_expr()
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            node = AndNode(node, self._with_expr())
        return node

    def _with_expr(self) -> Any:
        tok = self._peek()
        if tok is not None and tok.kind == "LPAREN":
            self._advance()
            node = self._expression()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise SPDXSyntaxError("missing closing parenthesis")
            self._advance()
            return node
        if tok is None or tok.kind != "ID":
            found = "end of expression" if tok is None else repr(tok.value)
            raise SPDXSyntaxError(f"expected license identifier, found {found}")
        self._advance()
        or_later = False
        nxt = self._peek()
        if nxt is not None and nxt.kind == "PLUS":
            self._advance()
            or_later = True
        exception = None
        nxt = self._peek()
        if nxt is not None and nxt.kind == "WITH":
            self._advance()
            exc = self._peek()
            if exc is None or exc.kind != "ID":
                found = "end of expression" if exc is None else repr(exc.value)
                raise SPDXSyntaxError(f"expected exception identifier, found {found}")
            self._advance()
            exception = exc.value
        return License(tok.value, or_later, exception)


def parse_spdx_expression(text: str) -> Any:
    """Parse an SPDX license expression into an AST.

    Raises SPDXSyntaxError for any malformed input.
    """
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _norm(item: str) -> str:
    return " ".join(str(item).split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists. Ids are case-insensitive.

    Entries may be a single license id (``"MIT"``) or a whole expression
    with exception (``"GPL-2.0-only WITH Classpath-exception-2.0"``).
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> "LicensePolicy":
        return cls(
            allowed=frozenset(_norm(x) for x in allowed),
            denied=frozenset(_norm(x) for x in denied),
            copyleft_review=frozenset(_norm(x) for x in copyleft_review),
        )

    def decide_key(self, key: str) -> Optional[Decision]:
        """Decision for a single named key, or None if no list names it."""
        k = _norm(key)
        if k in self.denied:
            return Decision.DENY
        if k in self.copyleft_review:
            return Decision.REVIEW
        if k in self.allowed:
            return Decision.ALLOW
        return None

    def decide_license(self, lic: License) -> Decision:
        if lic.exception is not None:
            whole = self.decide_key(lic.text)
            if whole is not None:
                return whole
        alone = self.decide_key(lic.license_id + ("+" if lic.or_later else ""))
        return alone if alone is not None else Decision.DENY


def evaluate_ast(node: Any, policy: LicensePolicy) -> Decision:
    if isinstance(node, License):
        return policy.decide_license(node)
    if isinstance(node, AndNode):
        return max(evaluate_ast(node.left, policy), evaluate_ast(node.right, policy))
    if isinstance(node, OrNode):
        return min(evaluate_ast(node.left, policy), evaluate_ast(node.right, policy))
    raise SPDXSyntaxError(f"unknown expression node {type(node).__name__}")


def evaluate_expression(text: str, policy: LicensePolicy) -> Decision:
    """Parse and evaluate an SPDX expression against the policy.

    Raises SPDXSyntaxError for malformed expressions (fail-closed: callers
    must not treat a parse error as an allow).
    """
    return evaluate_ast(parse_spdx_expression(text), policy)


# ---------------------------------------------------------------------------
# Component inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Any
    decision: Decision
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """Gate passes only when every component is ALLOW (fail-closed)."""
        return all(d.decision is Decision.ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision is not Decision.ALLOW)


def _component_decision(name: str, raw: Any, policy: LicensePolicy) -> ComponentDecision:
    if raw is None:
        return ComponentDecision(name, raw, Decision.DENY, "license missing")
    if not isinstance(raw, str) or not raw.strip():
        return ComponentDecision(name, raw, Decision.DENY, "license missing or malformed")
    try:
        decision = evaluate_expression(raw, policy)
    except SPDXSyntaxError as exc:
        return ComponentDecision(name, raw, Decision.DENY, f"malformed license: {exc}")
    reason = {
        Decision.ALLOW: "allowed by policy",
        Decision.REVIEW: "copyleft license requires review",
        Decision.DENY: "denied by policy or not on any policy list",
    }[decision]
    return ComponentDecision(name, raw, decision, reason)


def evaluate_inventory(
    components: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge each component ({"name": ..., "license": ...}) independently.

    A component with a missing or malformed license is denied with a reason;
    the remaining components are still judged.
    """
    decisions: list[ComponentDecision] = []
    for index, comp in enumerate(components):
        if not isinstance(comp, Mapping):
            decisions.append(
                ComponentDecision(f"#{index}", None, Decision.DENY, "component is not a mapping")
            )
            continue
        name = str(comp.get("name") or f"#{index}")
        decisions.append(_component_decision(name, comp.get("license"), policy))
    return GateReport(decisions=tuple(decisions))


__all__ = [
    "Decision",
    "SPDXSyntaxError",
    "License",
    "AndNode",
    "OrNode",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "parse_spdx_expression",
    "evaluate_ast",
    "evaluate_expression",
    "evaluate_inventory",
]
