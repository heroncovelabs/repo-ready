"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_spdx` turns an SPDX license expression
into a small AST with a recursive-descent parser (``OR`` binds loosest, then
``AND``, then ``WITH`` exceptions, parentheses group).  Any malformed
expression, empty string or unknown operator raises :class:`SpdxSyntaxError`.

:class:`LicensePolicy` holds three id lists: ``allowed``, ``denied`` and
``review`` (copyleft review).  Every single license is decided first:

- ``deny`` if it is on the denylist, or on no list at all (fail closed);
- ``review`` if it is on the review list;
- ``allow`` if it is on the allowlist.

When several lists name it the denylist wins, then review.  A ``X WITH Y``
term is looked up as a whole first, so a policy can allow
``GPL-2.0-only WITH Classpath-exception-2.0`` although it denies
``GPL-2.0-only``; if no list names the whole, the license alone decides.

The decisions of the operands are combined per SPDX semantics: ``OR`` takes
the best (least risky) of its parts and ``AND`` the worst, with
``allow < review < deny``.

:func:`evaluate_components` judges an inventory of ``{"name", "license"}``
records.  A component whose license is missing, empty, not a string or
malformed is denied with a reason; the other components are still judged.
Identifiers match case-insensitively.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<lparen>\()|(?P<rparen>\))|(?P<word>[A-Za-z0-9][A-Za-z0-9.\-+:]*))"
)
_OPERATORS = {"AND", "OR", "WITH"}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*\+?$")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


@dataclass(frozen=True)
class License:
    """A simple license id, optionally with an exception (``WITH``)."""

    license_id: str
    exception: str | None = None

    @property
    def key(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(f"unexpected character at offset {pos}: {text[pos:pos + 1]!r}")
        pos = match.end()
        if match.group("lparen"):
            tokens.append(("LPAREN", "("))
        elif match.group("rparen"):
            tokens.append(("RPAREN", ")"))
        else:
            word = match.group("word")
            upper = word.upper()
            if upper in _OPERATORS:
                tokens.append((upper, word))
            else:
                tokens.append(("ID", word))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], source: str) -> None:
        self._tokens = tokens
        self._pos = 0
        self._source = source

    def _peek(self) -> str | None:
        return self._tokens[self._pos][0] if self._pos < len(self._tokens) else None

    def _next(self) -> tuple[str, str]:
        if self._pos >= len(self._tokens):
            raise SpdxSyntaxError(f"unexpected end of expression: {self._source!r}")
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> Node:
        node = self._or_expr()
        if self._pos != len(self._tokens):
            raise SpdxSyntaxError(
                f"unexpected token {self._tokens[self._pos][1]!r} in {self._source!r}"
            )
        return node

    # expr := and_expr ( OR and_expr )*
    def _or_expr(self) -> Node:
        node = self._and_expr()
        while self._peek() == "OR":
            self._next()
            node = Or(node, self._and_expr())
        return node

    # and_expr := primary ( AND primary )*
    def _and_expr(self) -> Node:
        node = self._primary()
        while self._peek() == "AND":
            self._next()
            node = And(node, self._primary())
        return node

    # primary := '(' expr ')' | ID [ WITH ID ]
    def _primary(self) -> Node:
        kind, value = self._next()
        if kind == "LPAREN":
            node = self._or_expr()
            kind, value = self._next()
            if kind != "RPAREN":
                raise SpdxSyntaxError(f"expected ')' but found {value!r} in {self._source!r}")
            return node
        if kind != "ID":
            raise SpdxSyntaxError(f"expected a license id but found {value!r} in {self._source!r}")
        if not _ID_RE.match(value):
            raise SpdxSyntaxError(f"malformed license id {value!r}")
        exception = None
        if self._peek() == "WITH":
            self._next()
            ekind, evalue = self._next()
            if ekind != "ID" or not re.match(r"^[A-Za-z0-9][A-Za-z0-9.\-]*$", evalue):
                raise SpdxSyntaxError(
                    f"expected an exception id after WITH but found {evalue!r} in {self._source!r}"
                )
            exception = evalue
        return License(value, exception)


def parse_spdx(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for anything malformed, including an
    empty expression, unbalanced parentheses, a dangling operator or an
    unknown operator word.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"license expression must be a string, not {type(expression).__name__}")
    if not expression.strip():
        raise SpdxSyntaxError("empty license expression")
    tokens = _tokenize(expression)
    return _Parser(tokens, expression).parse()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids/keys."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", _normalise(self.allowed))
        object.__setattr__(self, "denied", _normalise(self.denied))
        object.__setattr__(self, "review", _normalise(self.review))

    def decide_key(self, key: str) -> str:
        """Decide one license id or ``ID WITH EXC`` key on its own."""
        normal = _normal_key(key)
        if normal in self.denied:
            return DENY
        if normal in self.review:
            return REVIEW
        if normal in self.allowed:
            return ALLOW
        return DENY  # on no list: fail closed

    def decide_license(self, lic: License) -> str:
        if lic.exception is not None:
            whole = _lookup_whole(self, lic.key)
            if whole is not None:
                return whole
        return self.decide_key(lic.license_id)

    def decide(self, expression: Union[str, Node]) -> str:
        """Return ``allow``, ``review`` or ``deny`` for an expression."""
        node = parse_spdx(expression) if isinstance(expression, str) else expression
        return self._decide_node(node)

    def _decide_node(self, node: Node) -> str:
        if isinstance(node, License):
            return self.decide_license(node)
        left = self._decide_node(node.left)
        right = self._decide_node(node.right)
        if isinstance(node, Or):
            return min(left, right, key=_RANK.__getitem__)
        return max(left, right, key=_RANK.__getitem__)


def _lookup_whole(policy: LicensePolicy, key: str) -> str | None:
    normal = _normal_key(key)
    if normal in policy.denied:
        return DENY
    if normal in policy.review:
        return REVIEW
    if normal in policy.allowed:
        return ALLOW
    return None


def _normal_key(key: str) -> str:
    return " ".join(key.split()).upper()


def _normalise(items: Iterable[str]) -> frozenset[str]:
    return frozenset(_normal_key(item) for item in items)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license: Any
    decision: str
    reason: str

    @property
    def denied(self) -> bool:
        return self.decision == DENY


@dataclass(frozen=True)
class PolicyReport:
    decisions: tuple[ComponentDecision, ...] = ()
    passed: bool = True
    totals: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "totals": dict(self.totals),
            "components": [
                {
                    "name": d.name,
                    "license": d.license,
                    "decision": d.decision,
                    "reason": d.reason,
                }
                for d in self.decisions
            ],
        }


def evaluate_component(policy: LicensePolicy, component: Mapping[str, Any]) -> ComponentDecision:
    """Judge one component record; never raises for bad license data."""
    name = str(component.get("name", "") or "<unnamed>")
    lic = component.get("license")
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(name, lic, DENY, "license missing")
    if not isinstance(lic, str):
        return ComponentDecision(name, lic, DENY, "license is not a string")
    try:
        node = parse_spdx(lic)
    except SpdxSyntaxError as exc:
        return ComponentDecision(name, lic, DENY, f"malformed license expression: {exc}")
    decision = policy.decide(node)
    reason = {
        ALLOW: "license expression allowed by policy",
        REVIEW: "license expression requires copyleft review",
        DENY: "license expression denied by policy",
    }[decision]
    return ComponentDecision(name, lic, decision, reason)


def evaluate_components(
    components: Iterable[Mapping[str, Any]],
    policy: LicensePolicy,
    *,
    review_fails: bool = False,
) -> PolicyReport:
    """Judge an inventory of component records against ``policy``.

    The gate passes when no component is denied.  With ``review_fails=True``
    components needing copyleft review also fail the gate.
    """
    decisions = tuple(evaluate_component(policy, c) for c in components)
    totals = {ALLOW: 0, REVIEW: 0, DENY: 0}
    for d in decisions:
        totals[d.decision] += 1
    blocked = totals[DENY] > 0 or (review_fails and totals[REVIEW] > 0)
    return PolicyReport(decisions=decisions, passed=not blocked, totals=totals)


__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "And",
    "ComponentDecision",
    "License",
    "LicensePolicy",
    "Or",
    "PolicyReport",
    "SpdxSyntaxError",
    "evaluate_component",
    "evaluate_components",
    "parse_spdx",
]
