"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) into a tree using a recursive-descent parser.
  Malformed expressions and unknown operators raise
  :class:`SPDXExpressionError` (fail-closed; the parser never guesses).
- :func:`evaluate_expression` decides an expression against a
  :class:`LicensePolicy`.  Each license term is decided first:

  * a term is looked up as a whole (``ID WITH EXCEPTION``) before its bare
    license id, so a policy may allow a specific exception even when the
    license itself is denied;
  * on several lists the denylist wins;
  * a license on no list is denied.

  ``OR`` takes the best decision of its operands and ``AND`` the worst.
- :func:`evaluate_inventory` judges every component of a dependency
  inventory.  A component with a missing or malformed license is denied with
  a reason while the other components are still judged.

Identifiers and list entries match case-insensitively.  The operators are
the uppercase SPDX keywords; any other bare word in operator position is an
unknown operator and raises.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SPDXExpressionError",
    "LicenseTerm",
    "AndNode",
    "OrNode",
    "Node",
    "TermDecision",
    "ExpressionDecision",
    "LicensePolicy",
    "ComponentDecision",
    "PolicyReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class SPDXExpressionError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


# --------------------------------------------------------------------------
# Syntax tree
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseTerm:
    """A simple expression: ``license_id`` with optional ``+`` and ``WITH``."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        if self.exception is not None:
            text += f" WITH {self.exception}"
        return text


@dataclass(frozen=True)
class AndNode:
    children: tuple["Node", ...]


@dataclass(frozen=True)
class OrNode:
    children: tuple["Node", ...]


Node = Union[LicenseTerm, AndNode, OrNode]


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<ident>[A-Za-z0-9][A-Za-z0-9.\-:]*\+?)
    """,
    re.VERBOSE,
)

_KEYWORDS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "lparen", "rparen", "ident", "AND", "OR", "WITH", "end"
    text: str
    pos: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(expression):
        match = _TOKEN_RE.match(expression, pos)
        if match is None:
            raise SPDXExpressionError(
                f"invalid character {expression[pos]!r} at position {pos}"
            )
        kind = match.lastgroup
        text = match.group()
        if kind != "ws":
            if kind == "ident" and text in _KEYWORDS:
                kind = text
            tokens.append(_Token(kind, text, pos))
        pos = match.end()
    tokens.append(_Token("end", "", len(expression)))
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens = _tokenize(expression)
        self._index = 0

    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _error(self, message: str, token: _Token) -> SPDXExpressionError:
        where = "end of expression" if token.kind == "end" else f"{token.text!r} at position {token.pos}"
        return SPDXExpressionError(f"{message} ({where})")

    def parse(self) -> Node:
        if self._peek().kind == "end":
            raise SPDXExpressionError("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token.kind == "end":
            return node
        if token.kind == "rparen":
            raise self._error("unbalanced ')'", token)
        if token.kind == "ident":
            raise self._error("unknown operator", token)
        raise self._error("unexpected token", token)

    # expr := and_expr ( OR and_expr )*
    def _parse_or(self) -> Node:
        children = [self._parse_and()]
        while self._peek().kind == "OR":
            self._advance()
            children.append(self._parse_and())
        return children[0] if len(children) == 1 else OrNode(tuple(children))

    # and_expr := with_expr ( AND with_expr )*
    def _parse_and(self) -> Node:
        children = [self._parse_with()]
        while self._peek().kind == "AND":
            self._advance()
            children.append(self._parse_with())
        return children[0] if len(children) == 1 else AndNode(tuple(children))

    # with_expr := atom ( WITH exception-id )?
    def _parse_with(self) -> Node:
        parenthesized = self._peek().kind == "lparen"
        atom = self._parse_atom()
        if self._peek().kind != "WITH":
            return atom
        if parenthesized or not isinstance(atom, LicenseTerm) or atom.exception is not None:
            raise self._error("WITH must follow a simple license id", self._peek())
        self._advance()
        token = self._peek()
        if token.kind != "ident" or token.text.endswith("+"):
            raise self._error("expected exception id after WITH", token)
        self._advance()
        return LicenseTerm(atom.license_id, atom.or_later, token.text)

    # atom := license-id ['+'] | '(' expr ')'
    def _parse_atom(self) -> Node:
        token = self._peek()
        if token.kind == "lparen":
            self._advance()
            node = self._parse_or()
            closing = self._peek()
            if closing.kind != "rparen":
                raise self._error("expected ')'", closing)
            self._advance()
            return node
        if token.kind == "ident":
            self._advance()
            or_later = token.text.endswith("+")
            license_id = token.text[:-1] if or_later else token.text
            if not license_id:
                raise self._error("missing license id", token)
            return LicenseTerm(license_id, or_later)
        if token.kind == "end":
            raise self._error("expected license id", token)
        raise self._error("unexpected token", token)


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises :class:`SPDXExpressionError` for empty, malformed or unknown-operator
    input.  Parentheses are required to be balanced.
    """
    if not isinstance(expression, str):
        raise SPDXExpressionError("license expression must be a string")
    return _Parser(expression).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------


def _norm(key: str) -> str:
    return " ".join(str(key).split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers.

    Entries may be whole expressions such as ``GPL-2.0-only WITH
    Classpath-exception-2.0``.  Matching is case-insensitive.
    """

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_norm(k) for k in self.allowed))
        object.__setattr__(self, "denied", frozenset(_norm(k) for k in self.denied))
        object.__setattr__(self, "review", frozenset(_norm(k) for k in self.review))

    def classify_key(self, key: str) -> str | None:
        """Decision for one listed key, or ``None`` if no list names it."""
        normalized = _norm(key)
        if normalized in self.denied:
            return DENY
        if normalized in self.review:
            return REVIEW
        if normalized in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class TermDecision:
    term: str
    decision: str
    matched: str | None
    reason: str


@dataclass(frozen=True)
class ExpressionDecision:
    expression: str
    decision: str
    terms: tuple[TermDecision, ...] = field(default_factory=tuple)


def _candidate_keys(term: LicenseTerm) -> list[str]:
    """Keys to look up for a term, most specific first."""
    head = term.license_id + ("+" if term.or_later else "")
    keys: list[str] = []
    if term.exception is not None:
        keys.append(f"{head} WITH {term.exception}")
        if term.or_later:
            keys.append(f"{term.license_id} WITH {term.exception}")
    keys.append(head)
    if term.or_later:
        keys.append(term.license_id)
    seen: set[str] = set()
    unique = []
    for key in keys:
        norm = _norm(key)
        if norm not in seen:
            seen.add(norm)
            unique.append(key)
    return unique


def _decide_term(term: LicenseTerm, policy: LicensePolicy) -> TermDecision:
    text = str(term)
    for key in _candidate_keys(term):
        decision = policy.classify_key(key)
        if decision is not None:
            return TermDecision(
                term=text,
                decision=decision,
                matched=_norm(key),
                reason=f"{text!r} is listed as {_LIST_NAME[decision]} ({_norm(key)!r})",
            )
    return TermDecision(
        term=text,
        decision=DENY,
        matched=None,
        reason=f"{text!r} is on no policy list",
    )


_LIST_NAME = {ALLOW: "allowed", REVIEW: "copyleft review", DENY: "denied"}


def _collect_terms(node: Node) -> list[LicenseTerm]:
    if isinstance(node, LicenseTerm):
        return [node]
    out: list[LicenseTerm] = []
    for child in node.children:
        out.extend(_collect_terms(child))
    return out


def _combine(node: Node, decisions: dict[int, TermDecision]) -> str:
    if isinstance(node, LicenseTerm):
        return decisions[id(node)].decision
    levels = [_combine(child, decisions) for child in node.children]
    if isinstance(node, OrNode):
        return min(levels, key=_RANK.__getitem__)
    return max(levels, key=_RANK.__getitem__)


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionDecision:
    """Decide an SPDX expression against ``policy``.

    Raises :class:`SPDXExpressionError` if the expression is malformed.
    """
    tree = parse_expression(expression)
    terms = _collect_terms(tree)
    by_id: dict[int, TermDecision] = {}
    ordered: list[TermDecision] = []
    for term in terms:
        decision = _decide_term(term, policy)
        by_id[id(term)] = decision
        ordered.append(decision)
    # Leaves are frozen dataclasses that may compare equal; keying by id()
    # keeps each occurrence separate.
    overall = _combine(tree, by_id)
    return ExpressionDecision(
        expression=expression,
        decision=overall,
        terms=tuple(ordered),
    )


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: str | None
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PolicyReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only if every component is allowed (review and deny fail)."""
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision == REVIEW)


def _judge_component(component: Mapping, policy: LicensePolicy) -> ComponentDecision:
    name = str(component.get("name") or "")
    version = component.get("version")
    version = None if version is None else str(version)
    license_value = component.get("license")

    if license_value is None or (isinstance(license_value, str) and not license_value.strip()):
        return ComponentDecision(
            name, version, None, DENY, ("missing license: denied",)
        )
    try:
        result = evaluate_expression(str(license_value), policy)
    except SPDXExpressionError as exc:
        return ComponentDecision(
            name, version, str(license_value), DENY,
            (f"malformed license {license_value!r}: {exc}; denied",),
        )
    reasons = tuple(f"{t.decision}: {t.reason}" for t in result.terms)
    return ComponentDecision(
        name, version, str(license_value), result.decision, reasons
    )


def evaluate_inventory(
    components: Iterable[Mapping], policy: LicensePolicy
) -> PolicyReport:
    """Judge every component (mappings with ``name``, ``version``, ``license``).

    Each component receives its own decision; a bad license on one component
    never stops the others from being judged.
    """
    return PolicyReport(
        tuple(_judge_component(component, policy) for component in components)
    )
