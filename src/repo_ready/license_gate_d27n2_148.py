"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := "(" expression ")" | license_id

``AND`` binds tighter than ``OR``; parentheses group.  ``WITH`` applies to a
single license id (not to a parenthesised group), as in SPDX.  Operators and
identifiers are case-insensitive.  Malformed input, including unknown
operators, raises :class:`LicenseExpressionError` (fail-closed).

Policy decisions are per license (or per ``license WITH exception``):

- a whole ``ID WITH EXCEPTION`` entry on a list is looked up first;
- otherwise the bare license id decides;
- the denylist wins over the review and allow lists;
- a license on no list is denied.

Decisions combine with SPDX semantics: ``OR`` takes the best of its parts
(allow > review > deny) and ``AND`` the worst.

Each component of an inventory is judged on its own.  A component whose
license is missing or malformed is denied with a reason, and the remaining
components are still judged.  The gate passes only when every component is
allowed; any denial fails it, and any review item leaves it at ``review``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseRef",
    "OrNode",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {DENY: 0, REVIEW: 1, ALLOW: 2}

_TOKEN_RE = re.compile(r"\s*(?:(?P<paren>[()])|(?P<word>[^\s()]+))")
_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")
_OPERATORS = {"AND", "OR", "WITH"}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators included."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license id, optionally qualified by ``WITH`` an exception."""

    license_id: str
    exception: str | None = None

    def whole(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class AndNode:
    children: tuple[object, ...]


@dataclass(frozen=True)
class OrNode:
    children: tuple[object, ...]


def _normalize(text: str) -> str:
    return " ".join(text.split()).upper()


def _tokenize(expression: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    stripped = expression.rstrip()
    while pos < len(stripped):
        match = _TOKEN_RE.match(stripped, pos)
        if match is None or match.end() == pos:
            raise LicenseExpressionError(
                f"unexpected character {stripped[pos]!r} at offset {pos}"
            )
        pos = match.end()
        if match.group("paren"):
            tokens.append(("paren", match.group("paren")))
            continue
        word = match.group("word")
        if word.upper() in _OPERATORS:
            tokens.append(("op", word.upper()))
        elif _IDENT_RE.fullmatch(word):
            tokens.append(("id", word))
        else:
            raise LicenseExpressionError(f"malformed license identifier {word!r}")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], source: str) -> None:
        self._tokens = tokens
        self._source = source
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression {self._source!r}")
        self._pos += 1
        return token

    def parse(self) -> object:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            raise LicenseExpressionError(
                f"unexpected {leftover[1]!r} in expression {self._source!r}"
            )
        return node

    def _expression(self) -> object:
        children = [self._and_expr()]
        while self._peek() == ("op", "OR"):
            self._advance()
            children.append(self._and_expr())
        return children[0] if len(children) == 1 else OrNode(tuple(children))

    def _and_expr(self) -> object:
        children = [self._with_expr()]
        while self._peek() == ("op", "AND"):
            self._advance()
            children.append(self._with_expr())
        return children[0] if len(children) == 1 else AndNode(tuple(children))

    def _with_expr(self) -> object:
        node = self._primary()
        if self._peek() == ("op", "WITH"):
            self._advance()
            if not isinstance(node, LicenseRef) or node.exception is not None:
                raise LicenseExpressionError(
                    f"WITH must follow a single license id in {self._source!r}"
                )
            kind, value = self._advance()
            if kind != "id":
                raise LicenseExpressionError(
                    f"WITH needs an exception id, got {value!r} in {self._source!r}"
                )
            node = LicenseRef(node.license_id, value)
        return node

    def _primary(self) -> object:
        kind, value = self._advance()
        if (kind, value) == ("paren", "("):
            node = self._expression()
            closing = self._peek()
            if closing != ("paren", ")"):
                raise LicenseExpressionError(f"unbalanced parentheses in {self._source!r}")
            self._advance()
            return node
        if kind == "id":
            return LicenseRef(value)
        raise LicenseExpressionError(f"unexpected {value!r} in expression {self._source!r}")


def parse_expression(expression: str) -> object:
    """Parse an SPDX license expression into a tree of nodes.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    tokens = _tokenize(expression)
    return _Parser(tokens, expression.strip()).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX ids or expressions.

    Entries are matched case-insensitively with whitespace collapsed.
    """

    allowed: frozenset[str]
    denied: frozenset[str]
    review: frozenset[str]

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", frozenset(_normalize(x) for x in allowed))
        object.__setattr__(self, "denied", frozenset(_normalize(x) for x in denied))
        object.__setattr__(self, "review", frozenset(_normalize(x) for x in review))

    def lookup(self, key: str) -> str | None:
        """Return the decision a list gives ``key``, or ``None`` if on no list."""
        key = _normalize(key)
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class Verdict:
    decision: str
    reasons: tuple[str, ...]


def _judge_ref(ref: LicenseRef, policy: LicensePolicy) -> Verdict:
    if ref.exception is not None:
        whole = ref.whole()
        decision = policy.lookup(whole)
        if decision is not None:
            return Verdict(decision, (f"{whole}: {decision} (listed as a whole)",))
    decision = policy.lookup(ref.license_id)
    if decision is None:
        return Verdict(DENY, (f"{ref.license_id}: not on any license list",))
    return Verdict(decision, (f"{ref.license_id}: {decision} (listed)",))


def _judge(node: object, policy: LicensePolicy) -> Verdict:
    if isinstance(node, LicenseRef):
        return _judge_ref(node, policy)
    verdicts = [_judge(child, policy) for child in node.children]  # type: ignore[attr-defined]
    reasons = tuple(reason for verdict in verdicts for reason in verdict.reasons)
    if isinstance(node, OrNode):
        decision = max((v.decision for v in verdicts), key=_RANK.__getitem__)
    else:
        decision = min((v.decision for v in verdicts), key=_RANK.__getitem__)
    return Verdict(decision, reasons)


def evaluate_expression(expression: str, policy: LicensePolicy) -> Verdict:
    """Parse and judge an SPDX expression against ``policy``.

    Raises :class:`LicenseExpressionError` if the expression is malformed.
    """
    return _judge(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: object
    decision: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class GateReport:
    status: str  # "pass", "review" or "fail"
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    @property
    def denied(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision == DENY)

    @property
    def review(self) -> tuple[ComponentDecision, ...]:
        return tuple(c for c in self.components if c.decision == REVIEW)


def evaluate_component(component: Mapping[str, object], policy: LicensePolicy) -> ComponentDecision:
    """Judge one inventory record; never raises for a bad license value."""
    name = str(component.get("name") or "<unnamed>")
    version = str(component.get("version") or "")
    license_value = component.get("license")
    if license_value is None or (isinstance(license_value, str) and not license_value.strip()):
        return ComponentDecision(name, version, license_value, DENY, ("license missing",))
    try:
        verdict = evaluate_expression(str(license_value), policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, license_value, DENY, (f"malformed license: {exc}",)
        )
    return ComponentDecision(name, version, license_value, verdict.decision, verdict.reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Judge every component and compute the overall gate status."""
    decisions = tuple(evaluate_component(c, policy) for c in components)
    if any(d.decision == DENY for d in decisions):
        status = "fail"
    elif any(d.decision == REVIEW for d in decisions):
        status = "review"
    else:
        status = "pass"
    return GateReport(status, decisions)
