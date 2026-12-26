"""SPDX license expression evaluator and dependency license policy gate.

Expressions are parsed by a recursive-descent parser with the SPDX grammar::

    expression := or_expr
    or_expr    := and_expr ("OR" and_expr)*
    and_expr   := with_expr ("AND" with_expr)*
    with_expr  := license_id ("WITH" exception_id)? | "(" expression ")"

``WITH`` binds tighter than ``AND`` and ``AND`` binds tighter than ``OR``.
Operators are upper-case keywords as in SPDX; identifiers match case-insensitively.
Anything that does not fit the grammar (unbalanced parentheses, unknown
operators, stray characters, dangling operators) raises
:class:`SPDXSyntaxError`.

Policy decisions are per license term:

- a ``WITH`` term is looked up as a whole (``"X WITH Y"``) first; only if no
  list names the whole does the license ``X`` alone decide;
- a term on the denylist is denied; a term on no list is denied (fail-closed);
- a term on the review list needs review; a term on the allowlist is allowed;
- when several lists name a term, the denylist wins.

Combination: ``OR`` takes the best verdict of its operands and ``AND`` the
worst (``allow`` < ``review`` < ``deny``).

Pure standard library.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "SPDXSyntaxError",
    "Verdict",
    "LicenseId",
    "WithException",
    "AndExpr",
    "OrExpr",
    "LicenseNode",
    "LicensePolicy",
    "LeafDecision",
    "ExpressionDecision",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

MAX_NESTING_DEPTH = 64

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+:_-]*")
_KEYWORDS = frozenset({"AND", "OR", "WITH"})


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad nesting."""


class Verdict(enum.Enum):
    """Outcome for one license term or a whole expression, best to worst."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def rank(self) -> int:
        return _RANK[self]


_RANK = {Verdict.ALLOW: 0, Verdict.REVIEW: 1, Verdict.DENY: 2}


@dataclass(frozen=True)
class LicenseId:
    """A single license identifier such as ``MIT`` or ``GPL-2.0-only+``."""

    id: str


@dataclass(frozen=True)
class WithException:
    """``license WITH exception`` (the exception is an SPDX exception id)."""

    license: str
    exception: str


@dataclass(frozen=True)
class AndExpr:
    operands: tuple["LicenseNode", ...]


@dataclass(frozen=True)
class OrExpr:
    operands: tuple["LicenseNode", ...]


LicenseNode = Union[LicenseId, WithException, AndExpr, OrExpr]


# ---------------------------------------------------------------------------
# Tokenizer and parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "ID", "AND", "OR", "WITH"
    text: str
    pos: int

    def describe(self) -> str:
        if self.kind == "ID":
            return f"identifier {self.text!r}"
        if self.kind in _KEYWORDS:
            return f"operator {self.text}"
        return f"{self.text!r}"


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    length = len(text)
    while pos < length:
        char = text[pos]
        if char.isspace():
            pos += 1
            continue
        if char in "()":
            tokens.append(_Token(char, char, pos))
            pos += 1
            continue
        match = _ID_RE.match(text, pos)
        if match is None:
            raise SPDXSyntaxError(f"unexpected character {char!r} at position {pos}")
        word = match.group(0)
        kind = word if word in _KEYWORDS else "ID"
        tokens.append(_Token(kind, word, pos))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0
        self._depth = 0

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _at_kind(self, kind: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == kind

    def parse(self) -> LicenseNode:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._or_expr()
        leftover = self._peek()
        if leftover is not None:
            raise SPDXSyntaxError(
                f"unexpected {leftover.describe()} at position {leftover.pos}"
            )
        return node

    def _or_expr(self) -> LicenseNode:
        operands = [self._and_expr()]
        while self._at_kind("OR"):
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrExpr(tuple(operands))

    def _and_expr(self) -> LicenseNode:
        operands = [self._with_expr()]
        while self._at_kind("AND"):
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else AndExpr(tuple(operands))

    def _with_expr(self) -> LicenseNode:
        token = self._peek()
        if token is None:
            raise SPDXSyntaxError("expression ends where a license was expected")
        if token.kind == "(":
            self._advance()
            self._depth += 1
            if self._depth > MAX_NESTING_DEPTH:
                raise SPDXSyntaxError(
                    f"parentheses nested deeper than {MAX_NESTING_DEPTH} levels"
                )
            node = self._or_expr()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise SPDXSyntaxError(
                    f"missing ')' to close '(' at position {token.pos}"
                )
            self._advance()
            self._depth -= 1
            return node
        if token.kind != "ID":
            raise SPDXSyntaxError(
                f"expected a license identifier, found {token.describe()} "
                f"at position {token.pos}"
            )
        self._advance()
        if self._at_kind("WITH"):
            self._advance()
            exception = self._peek()
            if exception is None or exception.kind != "ID":
                found = "end of expression" if exception is None else exception.describe()
                raise SPDXSyntaxError(f"expected an exception identifier after WITH, found {found}")
            self._advance()
            return WithException(token.text, exception.text)
        return LicenseId(token.text)


def parse_expression(text: str) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` for anything that is not a well-formed
    expression of the supported grammar.
    """

    if not isinstance(text, str):
        raise SPDXSyntaxError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm_key(term: str) -> str:
    """Case-insensitive, whitespace-normalised key for a license or ``X WITH Y``."""

    return " ".join(term.split()).upper()


def _norm_set(items: Iterable[str]) -> frozenset[str]:
    if isinstance(items, str):
        raise TypeError("policy list must be an iterable of ids, not a string")
    return frozenset(_norm_key(item) for item in items)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids.

    Entries may be plain ids (``"MIT"``) or whole ``"X WITH Y"`` terms. Matching
    ignores case and extra whitespace.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _norm_set(self.allowed))
        object.__setattr__(self, "denied", _norm_set(self.denied))
        object.__setattr__(self, "review", _norm_set(self.review))

    def classify(self, key: str) -> Verdict | None:
        """Verdict for a normalised key, or ``None`` when no list names it."""

        if key in self.denied:
            return Verdict.DENY
        if key in self.review:
            return Verdict.REVIEW
        if key in self.allowed:
            return Verdict.ALLOW
        return None


@dataclass(frozen=True)
class LeafDecision:
    """Decision for one license term (a bare id or ``X WITH Y``)."""

    term: str
    verdict: Verdict
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    verdict: Verdict
    leaves: tuple[LeafDecision, ...]


def _decide_leaf(node: LicenseNode, policy: LicensePolicy) -> LeafDecision:
    if isinstance(node, WithException):
        term = f"{node.license} WITH {node.exception}"
        whole = policy.classify(_norm_key(term))
        if whole is not None:
            return LeafDecision(term, whole, f"listed as a whole: {whole.value}")
        base = policy.classify(_norm_key(node.license))
        if base is None:
            return LeafDecision(term, Verdict.DENY, f"{node.license} is on no policy list")
        return LeafDecision(term, base, f"{node.license} alone: {base.value}")
    assert isinstance(node, LicenseId)
    verdict = policy.classify(_norm_key(node.id))
    if verdict is None:
        return LeafDecision(node.id, Verdict.DENY, "on no policy list")
    return LeafDecision(node.id, verdict, verdict.value)


def _evaluate(node: LicenseNode, policy: LicensePolicy, leaves: list[LeafDecision]) -> Verdict:
    if isinstance(node, (LicenseId, WithException)):
        leaf = _decide_leaf(node, policy)
        leaves.append(leaf)
        return leaf.verdict
    verdicts = [_evaluate(operand, policy, leaves) for operand in node.operands]
    if isinstance(node, OrExpr):
        return min(verdicts, key=lambda v: v.rank)
    return max(verdicts, key=lambda v: v.rank)


def evaluate_expression(expression: str | LicenseNode, policy: LicensePolicy) -> ExpressionDecision:
    """Parse (if needed) and judge one SPDX expression against ``policy``.

    Raises :class:`SPDXSyntaxError` if the text is malformed.
    """

    if isinstance(expression, str):
        node = parse_expression(expression)
        text = expression
    else:
        node = expression
        text = repr(expression)
    leaves: list[LeafDecision] = []
    verdict = _evaluate(node, policy, leaves)
    return ExpressionDecision(text, verdict, tuple(leaves))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: str | None
    verdict: Verdict
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""

        return all(d.verdict is Verdict.ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict is Verdict.DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict is Verdict.REVIEW)


def _decide_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(
            "<unnamed>", None, Verdict.DENY,
            (f"malformed component: expected a mapping, got {type(component).__name__}",),
        )
    name_value = component.get("name")
    name = str(name_value) if name_value not in (None, "") else "<unnamed>"
    license_value = component.get("license")
    if not isinstance(license_value, str) or not license_value.strip():
        return ComponentDecision(name, None, Verdict.DENY, ("missing license",))
    try:
        result = evaluate_expression(license_value, policy)
    except SPDXSyntaxError as exc:
        return ComponentDecision(
            name, license_value, Verdict.DENY, (f"malformed license expression: {exc}",)
        )
    reasons = tuple(f"{leaf.term}: {leaf.verdict.value} ({leaf.reason})" for leaf in result.leaves)
    return ComponentDecision(name, license_value, result.verdict, reasons)


def evaluate_inventory(components: Iterable[Mapping[str, Any]], policy: LicensePolicy) -> GateReport:
    """Judge every component; a bad component is denied without stopping the others.

    Each component is a mapping with ``name`` and ``license`` keys.
    """

    return GateReport(tuple(_decide_component(c, policy) for c in components))
