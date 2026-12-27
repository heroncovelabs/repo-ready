"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_spdx_expression` turns an SPDX license expression such as
  ``(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0`` into a
  tree, using a recursive-descent parser.  ``AND`` binds tighter than ``OR``,
  parentheses group, and ``WITH`` attaches an exception to a single license id.
  Malformed input, unknown operators or excessive nesting raise
  :class:`LicenseExpressionError` (fail-closed).

- :class:`LicensePolicy` holds three lists of SPDX ids: ``allowed``,
  ``denied`` and ``review`` (copyleft review).  Matching is case-insensitive.

- Each license leaf is decided on its own.  For ``ID WITH EXCEPTION`` the
  whole string is looked up first; only if no list names it does the license
  id alone decide.  A license named on several lists takes the most severe
  verdict (deny > review > allow).  A license on no list is denied.

- ``OR`` takes the best verdict of its operands and ``AND`` the worst.

- :func:`evaluate_inventory` decides every component of a dependency
  inventory.  A component with a missing or malformed license is denied with a
  reason, and the remaining components are still judged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "AndNode",
    "ComponentDecision",
    "InventoryReport",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "OrNode",
    "evaluate_expression",
    "evaluate_inventory",
    "evaluate_license_expression",
    "parse_spdx_expression",
]

#: Verdicts ordered from best to worst.
ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

#: Maximum parenthesis nesting accepted by the parser.
MAX_NESTING = 64

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.+:_-]*)|(.))")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or excessive nesting."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    @property
    def key(self) -> str:
        """Policy key: ``ID`` or ``ID WITH EXCEPTION``."""
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndNode:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class OrNode:
    left: "Node"
    right: "Node"


Node = Union[LicenseNode, AndNode, OrNode]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None or match.end() == pos:  # pragma: no cover - defensive
            raise LicenseExpressionError(f"unexpected character at position {pos}")
        lparen, rparen, word, other = match.groups()
        if lparen:
            tokens.append(("(", lparen))
        elif rparen:
            tokens.append((")", rparen))
        elif word:
            if word in _OPERATORS:
                tokens.append((word, word))
            else:
                tokens.append(("ID", word))
        else:
            raise LicenseExpressionError(f"unexpected character {other!r} at position {match.start(4)}")
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0
        self._depth = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._pos += 1
        return token

    def _describe(self, token: tuple[str, str]) -> str:
        kind, value = token
        if kind == "ID" and value.isalpha() and value.isupper():
            return f"unknown operator {value!r}"
        return f"unexpected {value!r}"

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            if token[0] == "ID" and token[1].isalpha() and token[1].isupper():
                raise LicenseExpressionError(f"unknown operator {token[1]!r}")
            raise LicenseExpressionError(f"{self._describe(token)}: expected AND, OR or end")
        return node

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() is not None and self._peek()[0] == "OR":
            self._next()
            node = OrNode(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_with()
        while self._peek() is not None and self._peek()[0] == "AND":
            self._next()
            node = AndNode(node, self._parse_with())
        return node

    def _parse_with(self) -> Node:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("expected license id or '(' at end of expression")
        kind, value = token
        if kind == "(":
            self._next()
            self._depth += 1
            if self._depth > MAX_NESTING:
                raise LicenseExpressionError(f"expression nested deeper than {MAX_NESTING}")
            inner = self._parse_or()
            closing = self._peek()
            if closing is None or closing[0] != ")":
                raise LicenseExpressionError("missing ')' to close '('")
            self._next()
            self._depth -= 1
            following = self._peek()
            if following is not None and following[0] == "WITH":
                raise LicenseExpressionError("WITH must follow a single license id, not '('")
            return inner
        if kind == "ID":
            self._next()
            following = self._peek()
            if following is not None and following[0] == "WITH":
                self._next()
                exc = self._peek()
                if exc is None or exc[0] != "ID":
                    raise LicenseExpressionError(
                        f"expected exception id after WITH, got {'end' if exc is None else repr(exc[1])}"
                    )
                self._next()
                return LicenseNode(value, exc[1])
            return LicenseNode(value)
        if kind == ")":
            raise LicenseExpressionError("unexpected ')' without matching '('")
        raise LicenseExpressionError(
            f"expected license id or '(', got {self._describe(token)}"
        )


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises :class:`LicenseExpressionError` if ``text`` is not a well-formed
    expression.  ``AND`` binds tighter than ``OR``; ``WITH`` binds to one id.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


def _normalize(entry: str) -> str:
    return " ".join(entry.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists of SPDX ids or ``ID WITH EXCEPTION`` keys.

    Entries are matched case-insensitively.  When one license is on several
    lists, deny wins over review, and review wins over allow.
    """

    allowed: Iterable[str] = ()
    denied: Iterable[str] = ()
    review: Iterable[str] = ()
    _allowed: frozenset = field(init=False, repr=False, compare=False)
    _denied: frozenset = field(init=False, repr=False, compare=False)
    _review: frozenset = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            normalized = frozenset(_normalize(entry) for entry in getattr(self, name))
            object.__setattr__(self, f"_{name}", normalized)
            object.__setattr__(self, name, tuple(sorted(normalized)))

    def verdict_for_key(self, key: str) -> str | None:
        """Return the verdict of the lists naming ``key``, or ``None`` if none does."""
        norm = _normalize(key)
        if norm in self._denied:
            return DENY
        if norm in self._review:
            return REVIEW
        if norm in self._allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class _Outcome:
    verdict: str
    reasons: tuple[str, ...]


def _decide_leaf(node: LicenseNode, policy: LicensePolicy) -> _Outcome:
    if node.exception is not None:
        whole = policy.verdict_for_key(node.key)
        if whole is not None:
            return _Outcome(whole, (f"{node.key}: {_verdict_word(whole)} by policy",))
    base = policy.verdict_for_key(node.license_id)
    if base is None:
        return _Outcome(DENY, (f"{node.license_id}: not on any policy list",))
    return _Outcome(base, (f"{node.license_id}: {_verdict_word(base)} by policy",))


def _verdict_word(verdict: str) -> str:
    return {ALLOW: "allowed", REVIEW: "flagged for copyleft review", DENY: "denied"}[verdict]


def _evaluate(node: Node, policy: LicensePolicy) -> _Outcome:
    if isinstance(node, LicenseNode):
        return _decide_leaf(node, policy)
    left = _evaluate(node.left, policy)
    right = _evaluate(node.right, policy)
    if isinstance(node, OrNode):
        # OR: the consumer may pick the best operand.
        if _RANK[left.verdict] == _RANK[right.verdict]:
            return _Outcome(left.verdict, left.reasons + right.reasons)
        return min((left, right), key=lambda o: _RANK[o.verdict])
    # AND: every operand applies, so the worst one decides.
    if _RANK[left.verdict] == _RANK[right.verdict]:
        return _Outcome(left.verdict, left.reasons + right.reasons)
    return max((left, right), key=lambda o: _RANK[o.verdict])


def evaluate_expression(node: Node, policy: LicensePolicy) -> str:
    """Return ``"allow"``, ``"review"`` or ``"deny"`` for a parsed expression."""
    return _evaluate(node, policy).verdict


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class InventoryReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only if every component is allowed (no denial and no review pending)."""
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def evaluate_license_expression(expression: object, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Parse and evaluate one expression; return ``(verdict, reasons)``.

    Raises :class:`LicenseExpressionError` for malformed expressions.
    """
    outcome = _evaluate(parse_spdx_expression(expression), policy)  # type: ignore[arg-type]
    return outcome.verdict, outcome.reasons


def _decide_component(item: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    name = str(item.get("name") or "")
    version_raw = item.get("version")
    version = None if version_raw is None else str(version_raw)
    license_raw = item.get("license")
    license_text = license_raw if isinstance(license_raw, str) else None

    def denied(reason: str) -> ComponentDecision:
        return ComponentDecision(name, version, license_text, DENY, (reason,))

    if license_raw is None or (isinstance(license_raw, str) and not license_raw.strip()):
        return denied("missing license")
    if not isinstance(license_raw, str):
        return denied(f"malformed license: expected a string, got {type(license_raw).__name__}")
    try:
        verdict, reasons = evaluate_license_expression(license_raw, policy)
    except LicenseExpressionError as exc:
        return denied(f"malformed license expression: {exc}")
    return ComponentDecision(name, version, license_raw, verdict, reasons)


def evaluate_inventory(components: Iterable[Mapping[str, object]], policy: LicensePolicy) -> InventoryReport:
    """Decide every component of a dependency inventory against ``policy``.

    Each component is a mapping with ``name``, optional ``version`` and
    ``license`` (an SPDX expression).  Components with missing or malformed
    licenses are denied; the others are still judged.
    """
    return InventoryReport(tuple(_decide_component(item, policy) for item in components))
