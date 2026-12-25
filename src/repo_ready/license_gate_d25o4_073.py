"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX license expression into a tree using a
  recursive-descent parser.  Precedence, from loosest to tightest: ``OR``,
  ``AND``, ``WITH`` (binds one license id to one exception id), then
  parentheses.  Any malformed text, empty text, or unknown operator raises
  :class:`SpdxSyntaxError`; the evaluator never guesses.
- :class:`LicensePolicy` holds an optional allowlist, a denylist and a set of
  copyleft licenses that need review.  Allowlist entries are full terms
  (``"MIT"`` or ``"GPL-2.0-only WITH Classpath-exception-2.0"``); denylist and
  copyleft entries match a license id, or a full term.
- :func:`gate_inventory` decides every component of an inventory, in input
  order, as :data:`ALLOW`, :data:`REVIEW` or :data:`DENY`.  A component whose
  record or expression is malformed is denied with a reason, not raised.
  :func:`gate_passes` is true only when every decision is :data:`ALLOW`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Union

__all__ = [
    "ALLOW",
    "AND",
    "DENY",
    "OR",
    "REVIEW",
    "WITH",
    "And",
    "ComponentDecision",
    "LicensePolicy",
    "Or",
    "SpdxSyntaxError",
    "Term",
    "gate_inventory",
    "gate_passes",
    "parse_expression",
    "satisfies",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

AND = "AND"
OR = "OR"
WITH = "WITH"

_LICENSE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-:]*\+?")
_EXCEPTION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")
_OPERATORS = (AND, OR, WITH)


class SpdxSyntaxError(ValueError):
    """Raised for empty, malformed or unknown-operator SPDX expressions."""


@dataclass(frozen=True)
class Term:
    """A license id, optionally qualified by ``WITH`` an exception id."""

    license_id: str
    exception: str | None = None

    @property
    def key(self) -> str:
        """The full term text, e.g. ``"GPL-2.0-only WITH Classpath-exception-2.0"``."""
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} {WITH} {self.exception}"


@dataclass(frozen=True)
class And:
    """Both operands must hold."""

    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Or:
    """At least one operand must hold."""

    left: "Node"
    right: "Node"


Node = Union[Term, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "(", ")", "ID" or an operator
    value: str
    position: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char in "()":
            tokens.append(_Token(char, char, index))
            index += 1
        else:
            end = index
            while end < len(text) and not text[end].isspace() and text[end] not in "()":
                end += 1
            word = text[index:end]
            if word in _OPERATORS:
                tokens.append(_Token(word, word, index))
            elif _LICENSE_ID.fullmatch(word):
                tokens.append(_Token("ID", word, index))
            else:
                raise SpdxSyntaxError(f"invalid token {word!r} at position {index}")
            index = end
    return tokens


class _Parser:
    def __init__(self, text: str, tokens: list[_Token]) -> None:
        self._text = text
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression, expected {expected}")
        self._pos += 1
        return token

    def _fail(self, token: _Token, expected: str) -> SpdxSyntaxError:
        if token.kind == "ID":
            return SpdxSyntaxError(
                f"unknown operator or unexpected identifier {token.value!r} at position "
                f"{token.position}, expected {expected}"
            )
        return SpdxSyntaxError(f"unexpected {token.value!r} at position {token.position}, expected {expected}")

    def parse(self) -> Node:
        node = self._parse_or()
        token = self._peek()
        if token is not None:
            raise self._fail(token, "end of expression")
        return node

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() is not None and self._peek().kind == OR:
            self._next(OR)
            node = Or(node, self._parse_and())
        return node

    def _parse_and(self) -> Node:
        node = self._parse_primary()
        while self._peek() is not None and self._peek().kind == AND:
            self._next(AND)
            node = And(node, self._parse_primary())
        return node

    def _parse_primary(self) -> Node:
        token = self._next("a license id or '('")
        if token.kind == "(":
            node = self._parse_or()
            close = self._next("')'")
            if close.kind != ")":
                raise self._fail(close, "')'")
            return node
        if token.kind != "ID":
            raise self._fail(token, "a license id or '('")
        exception = None
        if self._peek() is not None and self._peek().kind == WITH:
            self._next(WITH)
            exc_token = self._next("an exception id")
            if exc_token.kind != "ID" or not _EXCEPTION_ID.fullmatch(exc_token.value):
                raise self._fail(exc_token, "an exception id")
            exception = exc_token.value
        return Term(token.value, exception)


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into a :data:`Node` tree.

    Raises:
        TypeError: When ``text`` is not a string.
        SpdxSyntaxError: When the text is empty, malformed or uses an unknown operator.
    """
    if not isinstance(text, str):
        raise TypeError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression is empty")
    return _Parser(text, _tokenize(text)).parse()


def satisfies(node: Node, permits: Callable[[Term], bool]) -> bool:
    """Return whether ``node`` holds when each term holds exactly when ``permits`` says so."""
    if isinstance(node, Term):
        return bool(permits(node))
    if isinstance(node, And):
        return satisfies(node.left, permits) and satisfies(node.right, permits)
    if isinstance(node, Or):
        return satisfies(node.left, permits) or satisfies(node.right, permits)
    raise TypeError(f"unknown expression node {type(node).__name__}")


_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


def _entry_set(values: Iterable[str] | None, name: str) -> frozenset[str] | None:
    """Parse policy entries into canonical term keys; ``None`` stays ``None``."""
    if values is None:
        return None
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of strings")
    keys: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {value!r}")
        node = parse_expression(value)
        if not isinstance(node, Term):
            raise ValueError(f"{name} entry {value!r} must be a single license or 'license WITH exception'")
        keys.add(node.key)
    return frozenset(keys)


def _listed(term: Term, entries: frozenset[str]) -> bool:
    """A listed entry matches the exact term, or the bare license id of any exception."""
    return term.key in entries or term.license_id in entries


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review rules for license terms.

    - ``allowlist``: ``None`` allows every term that is not denied or copyleft;
      otherwise only the listed terms are allowed.
    - ``denylist``: terms that always deny.
    - ``copyleft``: terms that always need review.

    An entry is either a license id (matches that id with or without an
    exception) or a full ``"ID WITH exception"`` term (matches only that term).
    """

    allowlist: frozenset[str] | None = None
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        allowlist: Iterable[str] | None = None,
        denylist: Iterable[str] = (),
        copyleft: Iterable[str] = (),
    ) -> "LicensePolicy":
        """Validate raw policy lists and build a policy.

        Raises:
            TypeError: When a list is not an iterable of strings.
            ValueError: When an entry is blank or not a single license term.
        """
        return cls(
            allowlist=_entry_set(allowlist, "allowlist"),
            denylist=_entry_set(denylist, "denylist") or frozenset(),
            copyleft=_entry_set(copyleft, "copyleft") or frozenset(),
        )

    def classify(self, term: Term) -> str:
        """Return :data:`ALLOW`, :data:`REVIEW` or :data:`DENY` for one term."""
        if _listed(term, self.denylist):
            return DENY
        if _listed(term, self.copyleft):
            return REVIEW
        if self.allowlist is None or _listed(term, self.allowlist):
            return ALLOW
        return DENY


def _combine(node: Node, policy: LicensePolicy) -> str:
    """Evaluate a tree: AND takes the worst status, OR the best one."""
    if isinstance(node, Term):
        return policy.classify(node)
    left = _combine(node.left, policy)
    right = _combine(node.right, policy)
    if isinstance(node, And):
        return left if _RANK[left] >= _RANK[right] else right
    return left if _RANK[left] <= _RANK[right] else right


def _terms(node: Node) -> list[Term]:
    if isinstance(node, Term):
        return [node]
    return _terms(node.left) + _terms(node.right)


@dataclass(frozen=True)
class ComponentDecision:
    """The gate decision for one inventory component.

    ``reasons`` lists, in expression order and without repeats, why each
    non-allowed term needs attention.  It is empty when ``decision`` is allow.
    """

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


_REASON = {
    DENY: "{key} is denylisted or not on the allowlist",
    REVIEW: "{key} is copyleft and needs review",
}


def _decide_component(record: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(record, Mapping):
        return ComponentDecision("", "", DENY, ("component must be a mapping",))
    name = record.get("name")
    expression = record.get("license")
    if not isinstance(name, str) or not name.strip():
        return ComponentDecision("", "", DENY, ("name must be a non-empty string",))
    name = name.strip()
    if not isinstance(expression, str):
        return ComponentDecision(name, "", DENY, ("license must be an SPDX expression string",))
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(name, expression, DENY, (f"malformed expression: {error}",))
    decision = _combine(node, policy)
    if decision == ALLOW:
        return ComponentDecision(name, expression, ALLOW, ())
    reasons: list[str] = []
    for term in _terms(node):
        status = policy.classify(term)
        if status == ALLOW:
            continue
        reason = _REASON[status].format(key=term.key)
        if reason not in reasons:
            reasons.append(reason)
    return ComponentDecision(name, expression, decision, tuple(reasons))


def gate_inventory(components: object, policy: LicensePolicy) -> list[ComponentDecision]:
    """Decide every component of ``components`` in input order.

    Each component is a mapping with a non-empty string ``name`` and a string
    SPDX ``license`` expression.  A malformed component or expression is
    denied with a reason rather than raised.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or ``policy`` is not a LicensePolicy.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return [_decide_component(record, policy) for record in components]


def gate_passes(decisions: Iterable[ComponentDecision]) -> bool:
    """Return True when every decision is allow (an empty inventory passes)."""
    return all(decision.decision == ALLOW for decision in decisions)
