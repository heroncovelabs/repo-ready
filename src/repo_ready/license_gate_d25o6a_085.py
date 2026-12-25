"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_spdx_expression` turns an SPDX license
expression into an AST with a recursive-descent parser supporting ``AND``,
``OR``, ``WITH`` exceptions and nested parentheses.  Malformed text raises
:class:`SpdxSyntaxError`; an operator that is not one of ``AND``/``OR``/``WITH``
raises :class:`SpdxUnknownOperatorError`.  Both derive from
:class:`SpdxExpressionError`.

:class:`LicensePolicy` holds three lists of license ids: ``allowed``,
``denied`` and ``review`` (copyleft review).  Every single license is decided
first:

- a license on the denylist, or on no list at all, is ``deny``;
- a license on the review list is ``review``;
- a license on the allowlist is ``allow``;
- when several lists name it, the denylist wins.

A ``WITH`` term is looked up as a whole first (for example
``GPL-2.0-only WITH Classpath-exception-2.0``); if no list names the whole,
the license alone decides.  Ids match case-insensitively.

Expressions are then combined with SPDX semantics: ``OR`` takes the best
decision of its operands (``allow`` < ``review`` < ``deny``) and ``AND`` the
worst.

:func:`evaluate_inventory` judges a component inventory.  Each component is a
mapping with ``name``, optional ``version`` and ``license``.  A missing,
empty, non-string or malformed license is denied with a reason, and the other
components are still judged.  The parser never leaks its exceptions out of the
inventory evaluation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "DECISIONS",
    "SpdxExpressionError",
    "SpdxSyntaxError",
    "SpdxUnknownOperatorError",
    "License",
    "And",
    "Or",
    "Node",
    "parse_spdx_expression",
    "LicensePolicy",
    "LeafResult",
    "evaluate_expression",
    "ComponentDecision",
    "InventoryReport",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"
DECISIONS = (ALLOW, REVIEW, DENY)
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


class SpdxExpressionError(ValueError):
    """Base class for every SPDX expression failure (fail-closed)."""


class SpdxSyntaxError(SpdxExpressionError):
    """The expression is malformed."""


class SpdxUnknownOperatorError(SpdxExpressionError):
    """The expression uses an operator other than AND, OR or WITH."""


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, optionally ``+`` (or later) and/or ``WITH`` an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    @property
    def text(self) -> str:
        """Canonical text of the license term, e.g. ``GPL-2.0+ WITH X``."""
        base = self.license_id + ("+" if self.or_later else "")
        if self.exception is None:
            return base
        return f"{base} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, And, Or]


# ---------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-]*\+?)
  | (?P<bad>.)
    """,
    re.VERBOSE,
)

_OPERATORS = {"AND", "OR", "WITH"}


@dataclass(frozen=True)
class _Token:
    kind: str  # "word", "lparen", "rparen", "end"
    value: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup
        value = match.group()
        if kind == "ws":
            continue
        if kind == "bad":
            raise SpdxSyntaxError(
                f"unexpected character {value!r} at position {match.start()}"
            )
        tokens.append(_Token(kind, value, match.start()))
    tokens.append(_Token("end", "", len(text)))
    return tokens


class _Parser:
    """Grammar (lowest precedence first)::

        expr      := and_expr ( OR and_expr )*
        and_expr  := with_expr ( AND with_expr )*
        with_expr := primary ( WITH exception_id )?
        primary   := license_id | '(' expr ')'
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._index = 0

    # token helpers -------------------------------------------------------
    def _peek(self) -> _Token:
        return self._tokens[self._index]

    def _advance(self) -> _Token:
        token = self._tokens[self._index]
        if token.kind != "end":
            self._index += 1
        return token

    def _is_keyword(self, token: _Token, keyword: str) -> bool:
        return token.kind == "word" and token.value.upper() == keyword

    def _describe(self, token: _Token) -> str:
        if token.kind == "end":
            return "end of expression"
        return f"{token.value!r} at position {token.pos}"

    # grammar -------------------------------------------------------------
    def parse(self) -> Node:
        if self._peek().kind == "end":
            raise SpdxSyntaxError("empty license expression")
        node = self._expr()
        token = self._peek()
        if token.kind != "end":
            if token.kind == "word" and token.value.upper() not in _OPERATORS:
                raise SpdxUnknownOperatorError(
                    f"unknown operator {token.value!r} at position {token.pos}"
                )
            raise SpdxSyntaxError(
                f"unexpected {self._describe(token)}; expected AND, OR or end"
            )
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while self._is_keyword(self._peek(), "OR"):
            self._advance()
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._with_expr()
        while self._is_keyword(self._peek(), "AND"):
            self._advance()
            node = And(node, self._with_expr())
        return node

    def _with_expr(self) -> Node:
        token = self._peek()
        if token.kind == "lparen":
            self._advance()
            inner = self._expr()
            closing = self._peek()
            if closing.kind != "rparen":
                raise SpdxSyntaxError(
                    f"expected ')' but found {self._describe(closing)}"
                )
            self._advance()
            if self._is_keyword(self._peek(), "WITH"):
                raise SpdxSyntaxError(
                    "WITH must follow a single license id, not a parenthesised group"
                )
            return inner

        if token.kind != "word":
            raise SpdxSyntaxError(
                f"expected a license id or '(' but found {self._describe(token)}"
            )
        if token.value.upper() in _OPERATORS:
            raise SpdxSyntaxError(
                f"expected a license id but found operator {token.value!r} "
                f"at position {token.pos}"
            )
        self._advance()
        license_id = token.value
        or_later = license_id.endswith("+")
        if or_later:
            license_id = license_id[:-1]
        if not license_id or license_id.endswith(("-", ".")):
            raise SpdxSyntaxError(f"malformed license id {token.value!r}")

        exception: str | None = None
        if self._is_keyword(self._peek(), "WITH"):
            self._advance()
            exc_token = self._peek()
            if exc_token.kind != "word" or exc_token.value.upper() in _OPERATORS:
                raise SpdxSyntaxError(
                    f"expected an exception id after WITH but found "
                    f"{self._describe(exc_token)}"
                )
            self._advance()
            if exc_token.value.endswith("+"):
                raise SpdxSyntaxError(
                    f"an exception id cannot carry '+': {exc_token.value!r}"
                )
            exception = exc_token.value
        return License(license_id, or_later, exception)


def parse_spdx_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for malformed input and
    :class:`SpdxUnknownOperatorError` for an unrecognised operator.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(
            f"license expression must be a string, not {type(text).__name__}"
        )
    return _Parser(text).parse()


# ---------------------------------------------------------------------------
# Policy and evaluation
# ---------------------------------------------------------------------------


def _normalise_ids(name: str, ids: Iterable[str] | None) -> frozenset[str]:
    if ids is None:
        return frozenset()
    if isinstance(ids, str):
        raise TypeError(f"policy {name} must be a collection of ids, not a string")
    result: set[str] = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"policy {name} contains an invalid license id: {item!r}")
        result.add(item.strip().upper())
    return frozenset(result)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license ids."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] | None = None,
        denied: Iterable[str] | None = None,
        review: Iterable[str] | None = None,
    ) -> None:
        object.__setattr__(self, "allowed", _normalise_ids("allowed", allowed))
        object.__setattr__(self, "denied", _normalise_ids("denied", denied))
        object.__setattr__(self, "review", _normalise_ids("review", review))

    def decide_name(self, name: str) -> tuple[str, str]:
        """Decide one id or whole term (already canonical text). Returns (decision, source)."""
        key = name.upper()
        if key in self.denied:
            return DENY, "denylist"
        if key in self.review:
            return REVIEW, "review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return DENY, "no policy list"


@dataclass(frozen=True)
class LeafResult:
    """Decision for one license term of an expression, with its reason."""

    term: str
    decision: str
    reason: str


def _evaluate_license(lic: License, policy: LicensePolicy) -> LeafResult:
    # The whole WITH term first: it can be allowed even if the bare license is denied.
    if lic.exception is not None:
        whole = lic.text.upper()
        if any(
            whole in names
            for names in (policy.denied, policy.review, policy.allowed)
        ):
            decision, source = policy.decide_name(lic.text)
            return LeafResult(lic.text, decision, f"'{lic.text}' is on the {source}")

    base = lic.license_id + ("+" if lic.or_later else "")
    decision, source = policy.decide_name(base)
    if source == "no policy list":
        reason = f"'{lic.text}' is on no policy list"
    else:
        reason = f"'{base}' is on the {source}"
    return LeafResult(lic.text, decision, reason)


def _evaluate_node(node: Node, policy: LicensePolicy, leaves: list[LeafResult]) -> str:
    if isinstance(node, License):
        leaf = _evaluate_license(node, policy)
        leaves.append(leaf)
        return leaf.decision
    left = _evaluate_node(node.left, policy, leaves)
    right = _evaluate_node(node.right, policy, leaves)
    if isinstance(node, Or):
        return min(left, right, key=_RANK.__getitem__)
    if isinstance(node, And):
        return max(left, right, key=_RANK.__getitem__)
    raise SpdxSyntaxError(f"unknown expression node {type(node).__name__}")


def evaluate_expression(
    expression: str | Node, policy: LicensePolicy
) -> tuple[str, tuple[LeafResult, ...]]:
    """Evaluate an expression against ``policy``.

    Returns the overall decision (``allow``, ``review`` or ``deny``) and the
    per-term results.  Raises :class:`SpdxExpressionError` if the text is
    malformed.
    """
    node = parse_spdx_expression(expression) if isinstance(expression, str) else expression
    leaves: list[LeafResult] = []
    decision = _evaluate_node(node, policy, leaves)
    return decision, tuple(leaves)


# ---------------------------------------------------------------------------
# Inventory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return self.decision == ALLOW


@dataclass(frozen=True)
class InventoryReport:
    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(component.passed for component in self.components)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(component for component in self.components if not component.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "components": [
                {
                    "name": c.name,
                    "version": c.version,
                    "license": c.license,
                    "decision": c.decision,
                    "reasons": list(c.reasons),
                }
                for c in self.components
            ],
        }


def _judge_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(
            name=str(component),
            version=None,
            license=None,
            decision=DENY,
            reasons=("component is not a mapping with name and license",),
        )
    name = component.get("name")
    name_text = name if isinstance(name, str) and name else "<unnamed>"
    version = component.get("version")
    version_text = version if isinstance(version, str) else None
    raw_license = component.get("license")

    def denied(reason: str) -> ComponentDecision:
        return ComponentDecision(name_text, version_text, raw_license, DENY, (reason,))

    if not isinstance(raw_license, str) or not raw_license.strip():
        return denied("license is missing or not a string")
    try:
        decision, leaves = evaluate_expression(raw_license.strip(), policy)
    except SpdxExpressionError as exc:
        return denied(f"malformed license expression {raw_license!r}: {exc}")
    reasons = tuple(f"{leaf.term}: {leaf.decision} ({leaf.reason})" for leaf in leaves)
    return ComponentDecision(name_text, version_text, raw_license, decision, reasons)


def evaluate_inventory(
    components: Sequence[Mapping[str, Any]], policy: LicensePolicy
) -> InventoryReport:
    """Judge every component of an inventory; a bad one never stops the others."""
    decisions = tuple(_judge_component(component, policy) for component in components)
    return InventoryReport(decisions)
