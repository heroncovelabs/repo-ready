"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) into a tree using a recursive-descent parser.
  Malformed text, unknown operators and dangling operators raise
  :class:`LicenseExpressionError` (fail-closed).
- :class:`LicensePolicy` holds three lists: ``allowed``, ``denied`` and
  ``review`` (copyleft review).  Identifiers match case-insensitively.
- :func:`evaluate_expression` decides one expression.  Every simple license
  term is decided first: ``deny`` if it is on the denylist or on no list at
  all, ``review`` if it is on the review list, ``allow`` if it is on the
  allowlist (the denylist wins when several lists match).  A ``X WITH Y``
  term is looked up as a whole first; if no list names the whole, the
  license ``X`` alone decides.  Then ``OR`` takes the best decision of its
  operands and ``AND`` the worst.
- :func:`evaluate_components` judges a component inventory.  A component
  whose license is missing or malformed is denied with a reason; the other
  components are still judged.  The gate passes only when every component is
  ``allow``.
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
    "LicenseExpressionError",
    "LicensePolicy",
    "Decision",
    "ComponentDecision",
    "GateReport",
    "License",
    "With",
    "And",
    "Or",
    "parse_expression",
    "evaluate_expression",
    "evaluate_components",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

# Severity: higher is more restrictive.  OR picks the lowest, AND the highest.
_SEVERITY = {ALLOW: 0, REVIEW: 1, DENY: 2}


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX license expressions (fail-closed)."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A simple license id, e.g. ``MIT`` or ``LicenseRef-internal``."""

    id: str


@dataclass(frozen=True)
class With:
    """A license with an exception, e.g. ``GPL-2.0-only WITH Classpath-exception-2.0``."""

    license: str
    exception: str


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"


Node = Union[License, With, And, Or]

# --------------------------------------------------------------------------
# Tokenizer and parser
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\s+|([()])|([A-Za-z0-9.+:_\-]+)|(.)", re.DOTALL)
_OPERATORS = frozenset({"AND", "OR", "WITH"})


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Return ``(kind, value)`` tokens; kind is ``(``, ``)``, ``ID`` or ``OP``."""
    tokens: list[tuple[str, str]] = []
    for match in _TOKEN_RE.finditer(text):
        paren, word, other = match.groups()
        if paren is not None:
            tokens.append((paren, paren))
        elif word is not None:
            if word.upper() in _OPERATORS:
                tokens.append(("OP", word.upper()))
            else:
                tokens.append(("ID", word))
        elif other is not None:
            raise LicenseExpressionError(
                f"unexpected character {other!r} in license expression {text!r}"
            )
    return tokens


class _Parser:
    """Recursive-descent parser.

    Grammar::

        expr    := and_expr ( "OR" and_expr )*
        and_expr:= primary ( "AND" primary )*
        primary := "(" expr ")" | ID [ "WITH" ID ]
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionError(
                f"unexpected end of license expression {self.text!r}"
            )
        self.pos += 1
        return tok

    def _describe(self, tok: tuple[str, str]) -> str:
        return f"{tok[1]!r}"

    def parse(self) -> Node:
        if not self.tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            raise LicenseExpressionError(
                f"unexpected token {self._describe(tok)} in license expression "
                f"{self.text!r} (expected AND, OR, WITH or ')')"
            )
        return node

    def _expr(self) -> Node:
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok == ("OP", "OR"):
            self.pos += 1
            node = Or(node, self._and_expr())
        return node

    def _and_expr(self) -> Node:
        node = self._primary()
        while (tok := self._peek()) is not None and tok == ("OP", "AND"):
            self.pos += 1
            node = And(node, self._primary())
        return node

    def _primary(self) -> Node:
        kind, value = self._next()
        if kind == "(":
            node = self._expr()
            tok = self._peek()
            if tok is None or tok[0] != ")":
                raise LicenseExpressionError(
                    f"unbalanced parenthesis in license expression {self.text!r}"
                )
            self.pos += 1
            return node
        if kind == "ID":
            tok = self._peek()
            if tok == ("OP", "WITH"):
                self.pos += 1
                exc_kind, exc_value = self._next()
                if exc_kind != "ID":
                    raise LicenseExpressionError(
                        f"expected exception id after WITH, got {exc_value!r} "
                        f"in license expression {self.text!r}"
                    )
                return With(value, exc_value)
            return License(value)
        if kind == ")":
            raise LicenseExpressionError(
                f"unexpected ')' in license expression {self.text!r}"
            )
        raise LicenseExpressionError(
            f"expected a license id, got {value!r} in license expression {self.text!r}"
        )


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`LicenseExpressionError` for any malformed input.
    """
    if not isinstance(text, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm_id(value: str) -> str:
    return value.strip().upper()


def _norm_entry(value: str) -> str:
    """Normalise a policy entry; ``X WITH Y`` becomes ``X WITH Y`` (upper case)."""
    parts = re.split(r"\s+WITH\s+", value.strip(), flags=re.IGNORECASE)
    return " WITH ".join(_norm_id(p) for p in parts)


@dataclass(frozen=True)
class LicensePolicy:
    """Three license lists; entries are SPDX ids or ``ID WITH EXCEPTION``."""

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            values = frozenset(_norm_entry(v) for v in getattr(self, name))
            object.__setattr__(self, name, values)

    def match(self, key: str) -> tuple[str, str] | None:
        """Return ``(decision, list_name)`` for *key*, or ``None`` if no list names it.

        When several lists name the key the denylist wins, then review, then allow.
        """
        if key in self.denied:
            return DENY, "denylist"
        if key in self.review:
            return REVIEW, "copyleft review list"
        if key in self.allowed:
            return ALLOW, "allowlist"
        return None


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    decision: str
    reason: str


def _leaf(node: License | With, policy: LicensePolicy) -> Decision:
    if isinstance(node, With):
        whole = f"{_norm_id(node.license)} WITH {_norm_id(node.exception)}"
        hit = policy.match(whole)
        if hit is not None:
            decision, list_name = hit
            return Decision(decision, f"{whole}: {decision} ({list_name} entry for the whole expression)")
        base = node.license
    else:
        base = node.id

    hit = policy.match(_norm_id(base))
    if hit is None:
        return Decision(DENY, f"{base}: not on any policy list (denied)")
    decision, list_name = hit
    return Decision(decision, f"{base}: {decision} ({list_name})")


def _evaluate_node(node: Node, policy: LicensePolicy) -> Decision:
    if isinstance(node, (License, With)):
        return _leaf(node, policy)
    left = _evaluate_node(node.left, policy)
    right = _evaluate_node(node.right, policy)
    if isinstance(node, Or):
        # OR: the consumer may pick the best option.
        return left if _SEVERITY[left.decision] <= _SEVERITY[right.decision] else right
    # AND: all parts apply, so the worst one decides.
    return left if _SEVERITY[left.decision] >= _SEVERITY[right.decision] else right


def evaluate_expression(expression: str, policy: LicensePolicy) -> Decision:
    """Decide one SPDX expression.  Raises :class:`LicenseExpressionError` if malformed."""
    return _evaluate_node(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def _judge_component(component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision("", "", "", DENY, "malformed component: not a mapping")
    name = component.get("name")
    name_text = name if isinstance(name, str) else ""
    version = component.get("version")
    version_text = version if isinstance(version, str) else ""
    license_value = component.get("license")

    def deny(license_text: str, reason: str) -> ComponentDecision:
        return ComponentDecision(name_text, version_text, license_text, DENY, reason)

    if license_value is None or (isinstance(license_value, str) and not license_value.strip()):
        return deny("", "missing license (denied)")
    if not isinstance(license_value, str):
        return deny(repr(license_value), "malformed license: not a string (denied)")
    text = license_value.strip()
    try:
        result = evaluate_expression(text, policy)
    except LicenseExpressionError as exc:
        return deny(text, f"malformed license (denied): {exc}")
    return ComponentDecision(name_text, version_text, text, result.decision, result.reason)


def evaluate_components(components: Iterable[object], policy: LicensePolicy) -> GateReport:
    """Judge every component; malformed entries are denied without stopping the others."""
    return GateReport(tuple(_judge_component(c, policy) for c in components))
