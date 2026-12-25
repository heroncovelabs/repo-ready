"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_spdx_expression` turns an SPDX license expression such as
``(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0`` into a
small AST using a recursive-descent parser.  Operator precedence follows SPDX:
``WITH`` binds to a single license id, ``AND`` binds tighter than ``OR`` and
parentheses group.  Malformed input, including unknown operators or stray
characters, raises :class:`LicenseExpressionError` (fail-closed).

:class:`LicensePolicy` holds three lists of license ids: ``allowed``,
``denied`` and ``review`` (copyleft review).  Each leaf license is decided on
its own:

- the denylist wins whenever a license is on several lists;
- a license on the review list needs review;
- a license on the allowlist is allowed;
- a license on no list is denied (fail-closed).

For ``X WITH Y`` the whole term ``"X WITH Y"`` is looked up first.  If no list
names the whole term, the base license ``X`` alone decides.  Expressions are
then combined: ``OR`` takes the best verdict of its operands and ``AND`` the
worst, where ``allow`` < ``review`` < ``deny``.  Identifiers match
case-insensitively.

:func:`evaluate_inventory` judges a list of component records (mappings with
``name``, ``version`` and ``license``).  A component with a missing or
malformed license is denied with a reason, and the remaining components are
still judged.  :class:`GateReport.passed` is true only when every component is
allowed; denied and review-needed components both make the gate fail.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseNode",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "parse_spdx_expression",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}

MAX_DEPTH = 64

_OPERATORS = {"AND", "OR", "WITH"}
_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:]*")


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or bad policy input."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally qualified by ``WITH <exception>``."""

    license_id: str
    exception: str | None = None

    def key(self) -> str:
        """Normalised lookup key, e.g. ``GPL-2.0-ONLY WITH CLASSPATH-EXCEPTION-2.0``."""
        if self.exception is None:
            return self.license_id.upper()
        return f"{self.license_id} WITH {self.exception}".upper()


@dataclass(frozen=True)
class AndNode:
    left: LicenseNode
    right: LicenseNode


@dataclass(frozen=True)
class OrNode:
    left: LicenseNode
    right: LicenseNode


LicenseNode = LicenseRef | AndNode | OrNode


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "LPAREN", "RPAREN"
    text: str
    pos: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(expression)
    while i < n:
        ch = expression[i]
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
        match = _IDENT_RE.match(expression, i)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {ch!r} at position {i} in {expression!r}"
            )
        word = match.group(0)
        upper = word.upper()
        if upper in _OPERATORS:
            tokens.append(_Token(upper, word, i))
        else:
            tokens.append(_Token("ID", word, i))
        i = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str, tokens: list[_Token]) -> None:
        self._expression = expression
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> LicenseNode:
        node = self._parse_or(0)
        if self._pos != len(self._tokens):
            tok = self._tokens[self._pos]
            raise LicenseExpressionError(
                f"unexpected token {tok.text!r} at position {tok.pos} in {self._expression!r}"
            )
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionError(
                f"unexpected end of expression {self._expression!r}"
            )
        self._pos += 1
        return tok

    def _parse_or(self, depth: int) -> LicenseNode:
        self._check_depth(depth)
        node = self._parse_and(depth)
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            node = OrNode(node, self._parse_and(depth))
        return node

    def _parse_and(self, depth: int) -> LicenseNode:
        self._check_depth(depth)
        node = self._parse_with(depth)
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            node = AndNode(node, self._parse_with(depth))
        return node

    def _parse_with(self, depth: int) -> LicenseNode:
        node = self._parse_primary(depth)
        tok = self._peek()
        if tok is not None and tok.kind == "WITH":
            self._advance()
            if not isinstance(node, LicenseRef) or node.exception is not None:
                raise LicenseExpressionError(
                    f"WITH must follow a single license id in {self._expression!r}"
                )
            exc = self._advance()
            if exc.kind != "ID":
                raise LicenseExpressionError(
                    f"expected exception id after WITH, got {exc.text!r} in {self._expression!r}"
                )
            return LicenseRef(node.license_id, exc.text)
        return node

    def _parse_primary(self, depth: int) -> LicenseNode:
        tok = self._advance()
        if tok.kind == "ID":
            return LicenseRef(tok.text)
        if tok.kind == "LPAREN":
            node = self._parse_or(depth + 1)
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise LicenseExpressionError(
                    f"missing ')' for '(' at position {tok.pos} in {self._expression!r}"
                )
            self._advance()
            return node
        raise LicenseExpressionError(
            f"expected license id or '(', got {tok.text!r} at position {tok.pos} "
            f"in {self._expression!r}"
        )

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise LicenseExpressionError(
                f"expression nesting exceeds {MAX_DEPTH} levels"
            )


def parse_spdx_expression(expression: object) -> LicenseNode:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for non-string or empty input,
    unbalanced parentheses, dangling or unknown operators, misplaced ``WITH``
    and stray characters.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    if not expression.strip():
        raise LicenseExpressionError("license expression is empty")
    return _Parser(expression, _tokenize(expression)).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _normalise_ids(values: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(values, str):
        raise LicenseExpressionError(f"{label} must be a collection of ids, not a string")
    out: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise LicenseExpressionError(f"{label} contains an invalid id: {value!r}")
        out.add(" ".join(value.split()).upper())
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists of license ids (case-insensitive).

    Entries may be simple ids (``MIT``) or whole ``WITH`` terms
    (``GPL-2.0-only WITH Classpath-exception-2.0``).
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise_ids(self.allowed, "allowed"))
        object.__setattr__(self, "denied", _normalise_ids(self.denied, "denied"))
        object.__setattr__(self, "review", _normalise_ids(self.review, "review"))

    def classify(self, key: str) -> tuple[str, str]:
        """Return ``(verdict, reason)`` for a single normalised lookup key.

        Unlisted keys are denied (fail-closed).
        """
        if key in self.denied:
            return DENY, f"{key} is on the denylist"
        if key in self.review:
            return REVIEW, f"{key} needs copyleft review"
        if key in self.allowed:
            return ALLOW, f"{key} is on the allowlist"
        return DENY, f"{key} is not on any policy list"

    def _listed(self, key: str) -> bool:
        return key in self.denied or key in self.review or key in self.allowed

    def decide_leaf(self, ref: LicenseRef) -> tuple[str, str]:
        """Decide one leaf: whole ``WITH`` term first, then the base license."""
        if ref.exception is not None:
            whole = ref.key()
            if self._listed(whole):
                return self.classify(whole)
        return self.classify(ref.license_id.upper())


def _evaluate_node(node: LicenseNode, policy: LicensePolicy, notes: list[str]) -> str:
    if isinstance(node, LicenseRef):
        verdict, reason = policy.decide_leaf(node)
        notes.append(f"{node.key()}: {verdict} ({reason})")
        return verdict
    left = _evaluate_node(node.left, policy, notes)
    right = _evaluate_node(node.right, policy, notes)
    if isinstance(node, OrNode):
        return min(left, right, key=_SEVERITY.__getitem__)
    return max(left, right, key=_SEVERITY.__getitem__)


def evaluate_expression(
    expression: str, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return ``(verdict, notes)`` for an SPDX expression.

    ``verdict`` is one of :data:`ALLOW`, :data:`REVIEW`, :data:`DENY`.
    ``notes`` lists the decision of every leaf license.  Malformed expressions
    raise :class:`LicenseExpressionError`.
    """
    node = parse_spdx_expression(expression)
    notes: list[str] = []
    verdict = _evaluate_node(node, policy, notes)
    return verdict, tuple(notes)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str | None
    verdict: str
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.verdict == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == DENY)

    @property
    def needs_review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.verdict == REVIEW)


def _decide_component(record: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(record, Mapping):
        return ComponentDecision(
            name="<invalid>",
            version="",
            license=None,
            verdict=DENY,
            reasons=(f"component is not a mapping: {type(record).__name__}",),
        )
    name = str(record.get("name") or "<unnamed>")
    version = str(record.get("version") or "")
    raw = record.get("license")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ComponentDecision(
            name, version, None, DENY, ("license is missing",)
        )
    try:
        verdict, notes = evaluate_expression(raw, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, str(raw), DENY, (f"malformed license: {exc}",)
        )
    return ComponentDecision(name, version, str(raw), verdict, notes)


def evaluate_inventory(
    components: Sequence[Mapping[str, object]] | Iterable[Mapping[str, object]],
    policy: LicensePolicy,
) -> GateReport:
    """Judge every component; malformed components are denied, not fatal."""
    if isinstance(components, Mapping) or isinstance(components, str):
        raise LicenseExpressionError("components must be a sequence of records")
    decisions = tuple(_decide_component(record, policy) for record in components)
    return GateReport(decisions)
