"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parse_expression` turns an SPDX license expression such as
``"(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"`` into a
small AST using a recursive-descent parser.  Grammar::

    expr    := and_expr ( OR and_expr )*
    and_expr:= with_expr ( AND with_expr )*
    with_expr := primary ( WITH id )?       # WITH only directly after a license id
    primary := id | '(' expr ')'

``AND`` binds tighter than ``OR``; parentheses group.  Malformed input and
unknown operators raise :class:`SPDXSyntaxError` (:class:`UnknownOperatorError`
for words in operator position).  Operators and identifiers are matched
case-insensitively.

Each license leaf is decided against an :class:`LicensePolicy` first:

- a leaf ``ID WITH EXC`` is looked up as a whole; if no list names the whole,
  the license ``ID`` alone decides;
- on several lists the denylist wins, then the copyleft review list, then the
  allowlist;
- a license on no list at all is denied.

Decisions combine as in SPDX: ``OR`` keeps the best of its parts, ``AND`` the
worst (``allow`` < ``review`` < ``deny``).

:func:`evaluate_inventory` judges every component of a dependency inventory
independently.  A component whose license is missing, non-text or malformed is
denied with a reason, and the remaining components are still judged.  The gate
passes only when every component is decided ``allow``.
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
    "SPDXSyntaxError",
    "UnknownOperatorError",
    "LicenseRef",
    "AndNode",
    "OrNode",
    "Node",
    "parse_expression",
    "LicensePolicy",
    "Verdict",
    "evaluate_expression",
    "ComponentDecision",
    "LicenseGateReport",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_LEVEL = {ALLOW: 0, REVIEW: 1, DENY: 2}


class SPDXSyntaxError(ValueError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


class UnknownOperatorError(SPDXSyntaxError):
    """Raised when a word appears where an operator is expected but is not one."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally qualified by ``WITH exception``."""

    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class AndNode:
    children: tuple[Node, ...]


@dataclass(frozen=True)
class OrNode:
    children: tuple[Node, ...]


Node = Union[LicenseRef, AndNode, OrNode]


# ---------------------------------------------------------------------------
# Tokenizer and parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9.\-+:_]+)|(.))")
_KEYWORDS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "LP", "RP", "ID", "AND", "OR", "WITH", "BAD"
    value: str


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None or m.end() == pos:  # pragma: no cover - regex always advances
            raise SPDXSyntaxError(f"cannot tokenize expression at offset {pos}")
        pos = m.end()
        lp, rp, word, bad = m.group(1), m.group(2), m.group(3), m.group(4)
        if lp:
            tokens.append(_Token("LP", lp))
        elif rp:
            tokens.append(_Token("RP", rp))
        elif word:
            upper = word.upper()
            if upper in _KEYWORDS:
                tokens.append(_Token(upper, word))
            else:
                tokens.append(_Token("ID", word))
        elif bad is not None:
            raise SPDXSyntaxError(f"invalid character {bad!r} in license expression")
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    # helpers -----------------------------------------------------------
    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _at(self, kind: str) -> bool:
        tok = self._peek()
        return tok is not None and tok.kind == kind

    # grammar -----------------------------------------------------------
    def parse(self) -> Node:
        if not self._tokens:
            raise SPDXSyntaxError("empty license expression")
        node = self._or()
        tok = self._peek()
        if tok is not None:
            if tok.kind == "RP":
                raise SPDXSyntaxError("unbalanced ')' in license expression")
            if tok.kind == "ID":
                raise UnknownOperatorError(
                    f"unknown operator {tok.value!r} in license expression"
                )
            raise SPDXSyntaxError(
                f"unexpected {tok.value!r} in license expression"
            )
        return node

    def _or(self) -> Node:
        children = [self._and()]
        while self._at("OR"):
            self._advance()
            children.append(self._and())
        return children[0] if len(children) == 1 else OrNode(tuple(children))

    def _and(self) -> Node:
        children = [self._with()]
        while self._at("AND"):
            self._advance()
            children.append(self._with())
        return children[0] if len(children) == 1 else AndNode(tuple(children))

    def _with(self) -> Node:
        if self._at("LP"):
            return self._primary()
        license_id = self._expect_id("license identifier")
        if self._at("WITH"):
            self._advance()
            exception = self._expect_id("exception identifier after WITH")
            return LicenseRef(license_id, exception)
        return LicenseRef(license_id)

    def _primary(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise SPDXSyntaxError("unexpected end of license expression")
        if tok.kind == "LP":
            self._advance()
            if self._at("RP"):
                raise SPDXSyntaxError("empty parentheses in license expression")
            node = self._or()
            if not self._at("RP"):
                raise SPDXSyntaxError("missing ')' in license expression")
            self._advance()
            return node
        if tok.kind == "ID":
            self._advance()
            return LicenseRef(tok.value)
        if tok.kind in _KEYWORDS:
            raise SPDXSyntaxError(f"operator {tok.value!r} is missing an operand")
        raise SPDXSyntaxError(f"unexpected {tok.value!r} in license expression")

    def _expect_id(self, what: str) -> str:
        tok = self._peek()
        if tok is None:
            raise SPDXSyntaxError(f"expected {what}, found end of expression")
        if tok.kind != "ID":
            raise SPDXSyntaxError(f"expected {what}, found {tok.value!r}")
        self._advance()
        return tok.value


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SPDXSyntaxError` (or :class:`UnknownOperatorError`) on any
    malformed input, including non-string input.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError("license expression must be a string")
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _norm(value: str) -> str:
    return " ".join(value.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allow, deny and copyleft-review lists of license ids (or ``ID WITH EXC``)."""

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", frozenset(_norm(x) for x in self.allow))
        object.__setattr__(self, "deny", frozenset(_norm(x) for x in self.deny))
        object.__setattr__(self, "review", frozenset(_norm(x) for x in self.review))

    def _classify_key(self, key: str) -> tuple[str, str] | None:
        """Return (decision, list name) for a key on some list, denylist first."""
        if key in self.deny:
            return DENY, "denylist"
        if key in self.review:
            return REVIEW, "copyleft review list"
        if key in self.allow:
            return ALLOW, "allowlist"
        return None

    def decide_leaf(self, leaf: LicenseRef) -> "Verdict":
        if leaf.exception is not None:
            whole = f"{leaf.license_id} WITH {leaf.exception}"
            found = self._classify_key(_norm(whole))
            if found is not None:
                decision, list_name = found
                return Verdict(
                    decision,
                    () if decision == ALLOW else (
                        f"{_norm(whole)} is on the {list_name}",
                    ),
                )
        found = self._classify_key(_norm(leaf.license_id))
        if found is None:
            return Verdict(DENY, (f"{leaf.license_id} is on no policy list",))
        decision, list_name = found
        return Verdict(
            decision,
            () if decision == ALLOW else (f"{leaf.license_id} is on the {list_name}",),
        )


@dataclass(frozen=True)
class Verdict:
    decision: str
    reasons: tuple[str, ...] = ()


def _evaluate_node(node: Node, policy: LicensePolicy) -> Verdict:
    if isinstance(node, LicenseRef):
        return policy.decide_leaf(node)
    if isinstance(node, OrNode):
        verdicts = [_evaluate_node(c, policy) for c in node.children]
        # OR keeps the best option; ties resolved by first child.
        return min(verdicts, key=lambda v: _LEVEL[v.decision])
    if isinstance(node, AndNode):
        verdicts = [_evaluate_node(c, policy) for c in node.children]
        worst = max(_LEVEL[v.decision] for v in verdicts)
        decision = next(d for d, lvl in _LEVEL.items() if lvl == worst)
        reasons: list[str] = []
        for v in verdicts:
            for r in v.reasons:
                if r not in reasons:
                    reasons.append(r)
        return Verdict(decision, tuple(reasons))
    raise SPDXSyntaxError(f"unknown expression node {type(node).__name__}")


def evaluate_expression(text: str, policy: LicensePolicy) -> Verdict:
    """Parse ``text`` and decide it against ``policy``.

    Raises :class:`SPDXSyntaxError` for malformed expressions.
    """
    return _evaluate_node(parse_expression(text), policy)


# ---------------------------------------------------------------------------
# Inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class LicenseGateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def _decide_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    if isinstance(component, Mapping):
        name = component.get("name")
        version = component.get("version")
        license_value = component.get("license")
    else:
        name = version = None
        license_value = None
    name_text = name if isinstance(name, str) and name else "<unnamed>"
    version_text = version if isinstance(version, str) else None

    def denied(reason: str) -> ComponentDecision:
        return ComponentDecision(name_text, version_text, license_value, DENY, (reason,))

    if not isinstance(component, Mapping):
        return denied("component record is not a mapping")
    if license_value is None or (isinstance(license_value, str) and not license_value.strip()):
        return denied("license is missing")
    if not isinstance(license_value, str):
        return denied("license is not a text expression")
    try:
        verdict = evaluate_expression(license_value, policy)
    except SPDXSyntaxError as exc:
        return denied(f"malformed license expression: {exc}")
    return ComponentDecision(
        name_text, version_text, license_value, verdict.decision, verdict.reasons
    )


def evaluate_inventory(
    components: Iterable[Any], policy: LicensePolicy
) -> LicenseGateReport:
    """Judge each component independently and report per-component decisions."""
    return LicenseGateReport(
        tuple(_decide_component(c, policy) for c in components)
    )
