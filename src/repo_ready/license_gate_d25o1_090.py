"""Evaluate SPDX license expressions and gate dependency licenses on a policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` decides one
expression against a :class:`LicensePolicy` and :func:`evaluate_inventory`
gates a whole component inventory.

Grammar, from loosest to tightest binding::

    or-expression  = and-expression *("OR" and-expression)
    and-expression = primary *("AND" primary)
    primary        = "(" or-expression ")" | simple ["WITH" exception]
    simple         = license-id ["+"] | ["DocumentRef-" id ":"] "LicenseRef-" id
    exception      = exception-id | ["DocumentRef-" id ":"] "AdditionRef-" id

Operators are all upper case or all lower case.  Tokens are separated by ASCII
spaces, tabs, carriage returns or newlines.

Decisions are ``allow``, ``review`` or ``deny``.  A license takes the first of
denylist, copyleft-review list and allowlist that names it, and is denied when
none does.  ``AND`` takes the most restrictive operand, ``OR`` the least.
Identifiers match case-insensitively.  For the GNU licenses (GPL, LGPL, AGPL,
GFDL) the deprecated ``X`` and ``X+`` mean ``X-only`` and ``X-or-later``.  For
other licenses ``X+`` uses an ``X+`` entry, or else the ``X`` entry.

``L WITH E`` uses a policy entry for exactly that combination when there is
one.  Otherwise it takes the decision for ``L``, except that an unlisted custom
``AdditionRef-`` addition turns ``allow`` into ``review``.

Deliberate limits:

- identifiers are checked for syntax only, not against the SPDX license list;
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected;
- expressions are at most :data:`MAX_EXPRESSION_LENGTH` characters long, with
  parentheses nested at most :data:`MAX_NESTING_DEPTH` deep.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "ComponentDecision",
    "CompoundExpression",
    "ExpressionResult",
    "GateReport",
    "InventoryError",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "PolicyError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_TOKEN = re.compile(r"(?P<space>[ \t\r\n]+)|(?P<token>[()]|[A-Za-z0-9.+:\-]+)")
_IDSTRING = re.compile(r"[A-Za-z0-9.\-]*[A-Za-z0-9][A-Za-z0-9.\-]*")
_GNU = re.compile(r"(?:agpl|gpl|lgpl|gfdl)-[0-9]\.[0-9](?:-invariants|-no-invariants)?")
_PREFIXES = {
    prefix.lower(): prefix for prefix in ("LicenseRef-", "AdditionRef-", "DocumentRef-")
}
#: A reference prefix at the start of a lower-cased identifier or after ``:``.
_PREFIX = re.compile(r"(?<![^:])(?:licenseref|additionref|documentref)-")
_OPERATORS = {
    spelling: word for word in ("AND", "OR", "WITH") for spelling in (word, word.lower())
}


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


class PolicyError(ValueError):
    """A policy entry is not a single license."""


class InventoryError(ValueError):
    """A component inventory entry is malformed."""


@dataclass(frozen=True)
class License:
    """One license, optionally "or later" (``+``) and with an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None


@dataclass(frozen=True)
class CompoundExpression:
    """Two or more operands joined by ``operator`` (``"AND"`` or ``"OR"``)."""

    operator: str
    operands: tuple[License | CompoundExpression, ...]


def _reference(word: str, prefix: str) -> bool | None:
    """Check ``word`` as a ``[DocumentRef-x:]<prefix>y`` reference.

    Returns True for a valid reference, False when ``word`` is not meant as a
    reference and None when it is a malformed one.
    """
    lowered = word.lower()
    if ":" not in word and not lowered.startswith((prefix.lower(), "documentref-")):
        return False
    *document, local = word.split(":")
    parts = [(local, prefix)] + [(item, "DocumentRef-") for item in document]
    valid = len(document) <= 1 and all(
        part.startswith(head) and _IDSTRING.fullmatch(part[len(head) :]) for part, head in parts
    )
    return True if valid else None


def _is_identifier(word: str) -> bool:
    reserved = word.upper() in ("AND", "OR", "WITH", "NONE", "NOASSERTION")
    foreign = word.lower().startswith(("licenseref-", "additionref-", "documentref-"))
    return not reserved and not foreign and _IDSTRING.fullmatch(word) is not None


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, expected: str) -> str:
        token = self.peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression; expected {expected}")
        self.index += 1
        return token

    def chain(self, operator: str, depth: int) -> License | CompoundExpression:
        """Parse an ``OR`` chain or, one level tighter, an ``AND`` chain."""
        operands: list[License | CompoundExpression] = []
        while True:
            operand = self.chain("AND", depth) if operator == "OR" else self.primary(depth)
            operands.append(operand)
            if _OPERATORS.get(self.peek() or "") != operator:
                break
            self.index += 1
        return operands[0] if len(operands) == 1 else CompoundExpression(operator, tuple(operands))

    def primary(self, depth: int) -> License | CompoundExpression:
        word = self.take("a license or '('")
        if word == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise LicenseExpressionError(f"parentheses nested over {MAX_NESTING_DEPTH} deep")
            node = self.chain("OR", depth + 1)
            closing = self.take("')'")
            if closing != ")":
                raise LicenseExpressionError(f"unknown or misplaced operator {closing!r}")
            return node
        or_later = word.endswith("+")
        license_id = word[:-1] if or_later else word
        reference = _reference(license_id, "LicenseRef-")
        valid = _is_identifier(license_id) if reference is False else reference and not or_later
        if not valid:
            raise LicenseExpressionError(f"invalid license identifier {word!r}")
        exception = None
        if _OPERATORS.get(self.peek() or "") == "WITH":
            self.index += 1
            exception = self.take("an exception identifier")
            reference = _reference(exception, "AdditionRef-")
            if not (_is_identifier(exception) if reference is False else reference):
                raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
        return License(license_id, or_later, exception)


def parse_expression(expression: str) -> License | CompoundExpression:
    """Parse an SPDX license expression into its syntax tree.

    Raises:
        TypeError: ``expression`` is not a string.
        LicenseExpressionError: it is empty, too long, nested too deeply,
            malformed or uses an unknown operator.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(f"expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"invalid character {expression[position]!r} at position {position}"
            )
        if match["token"]:
            tokens.append(match["token"])
        position = match.end()
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    parser = _Parser(tokens)
    node = parser.chain("OR", 0)
    trailing = parser.peek()
    if trailing is not None:
        raise LicenseExpressionError(f"unknown or misplaced operator {trailing!r}")
    return node


def _fold(identifier: str) -> str:
    """Lower-case ``identifier``, keeping reference prefixes so it still parses."""
    return _PREFIX.sub(lambda match: _PREFIXES[match[0]], identifier.lower())


def _license_key(license_id: str, or_later: bool) -> str:
    key = _fold(license_id)
    if _GNU.fullmatch(key):
        return key + ("-or-later" if or_later else "-only")
    return key + ("+" if or_later else "")


def _entry_key(entry: License) -> str:
    key = _license_key(entry.license_id, entry.or_later)
    return key if entry.exception is None else f"{key} with {_fold(entry.exception)}"


def _policy_keys(name: str, entries: object) -> frozenset[str]:
    if isinstance(entries, (str, bytes, bytearray, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError(f"{name} must be a collection of license strings")
    keys: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings")
        try:
            node = parse_expression(entry)
        except LicenseExpressionError as error:
            raise PolicyError(f"{name} entry {entry!r}: {error}") from error
        if not isinstance(node, License):
            raise PolicyError(f"{name} entry {entry!r} must be a single license")
        key = _entry_key(node)
        # Expanding a deprecated GNU form lengthens it; the key must still parse.
        if len(key) > MAX_EXPRESSION_LENGTH:
            raise PolicyError(f"{name} entry exceeds the length limit once normalised")
        keys.add(key)
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list.

    Each is a collection of single licenses (``"MIT"``, ``"Apache-2.0+"``,
    ``"GPL-2.0-only WITH Classpath-exception-2.0"``), stored as a frozenset of
    normalised keys: lower case apart from the ``LicenseRef-``, ``AdditionRef-``
    and ``DocumentRef-`` prefixes, so stored keys are valid entries again.  A
    key must also fit :data:`MAX_EXPRESSION_LENGTH`.  Any list may be empty; a policy with three
    empty lists denies everything.  A license on several lists takes the most
    restrictive one.

    Raises:
        TypeError: a list is not a collection of strings.
        PolicyError: an entry is empty, malformed, a compound expression or too
            long once normalised.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "review"):
            object.__setattr__(self, name, _policy_keys(name, getattr(self, name)))


@dataclass(frozen=True)
class ExpressionResult:
    """The decision for an expression and the licenses that determined it."""

    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {"decision": self.decision, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one inventory component."""

    component: str
    expression: str
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "component": self.component,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Component decisions sorted by component name, then expression."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The most restrictive component decision (``allow`` when empty)."""
        return max((item.decision for item in self.components), key=_RANK.get, default="allow")

    @property
    def passed(self) -> bool:
        """True only when no component is denied or awaits review."""
        return self.decision == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision,
            "components": [item.to_dict() for item in self.components],
        }


def _lookup(key: str, policy: LicensePolicy) -> str | None:
    for decision, keys in (("deny", policy.deny), ("review", policy.review)):
        if key in keys:
            return decision
    return "allow" if key in policy.allow else None


def _decide_license(node: License, policy: LicensePolicy) -> ExpressionResult:
    text = node.license_id + ("+" if node.or_later else "")
    keys = [_license_key(node.license_id, node.or_later)]
    if node.or_later and not _GNU.fullmatch(node.license_id.lower()):
        keys.append(_fold(node.license_id))
    addition = False
    if node.exception is not None:
        text = f"{text} WITH {node.exception}"
        exception = _fold(node.exception)
        for key in keys:
            decision = _lookup(f"{key} with {exception}", policy)
            if decision is not None:
                return ExpressionResult(decision, (f"{text}: {decision}",))
        addition = exception.split(":")[-1].startswith("AdditionRef-")
    for key in keys:
        decision = _lookup(key, policy)
        if decision is not None:
            if addition and decision == "allow":
                return ExpressionResult("review", (f"{text}: review (unlisted custom addition)",))
            return ExpressionResult(decision, (f"{text}: {decision}",))
    return ExpressionResult("deny", (f"{text}: deny (not listed in policy)",))


def _decide(node: License | CompoundExpression, policy: LicensePolicy) -> ExpressionResult:
    if isinstance(node, License):
        return _decide_license(node, policy)
    results = [_decide(operand, policy) for operand in node.operands]
    pick = max if node.operator == "AND" else min
    decision = pick((result.decision for result in results), key=_RANK.__getitem__)
    chosen = [result for result in results if result.decision == decision]
    if node.operator == "OR" and decision != "deny":
        chosen = chosen[:1]
    reasons = dict.fromkeys(reason for result in chosen for reason in result.reasons)
    return ExpressionResult(decision, tuple(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionResult:
    """Decide one SPDX license expression against ``policy``.

    Raises:
        TypeError: an argument has the wrong type.
        LicenseExpressionError: ``expression`` is empty or malformed.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _decide(parse_expression(expression), policy)


def evaluate_inventory(inventory: object, policy: LicensePolicy) -> GateReport:
    """Decide every component of ``inventory`` against ``policy``.

    ``inventory`` maps component names to license expressions, or is an
    iterable of ``(name, expression)`` tuples or lists (a name may repeat, for
    instance once per version).  An empty inventory is accepted and passes,
    because a repository may have no dependencies.

    Raises:
        TypeError: an argument, entry, name or expression has the wrong type.
        InventoryError: an entry is not a pair, or a name is blank or holds
            non-printable characters.
        LicenseExpressionError: a component's expression is empty or
            malformed; the whole evaluation is rejected.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if isinstance(inventory, (str, bytes, bytearray)) or not isinstance(inventory, Iterable):
        raise TypeError("inventory must be a mapping or an iterable of pairs")
    entries = inventory.items() if isinstance(inventory, Mapping) else inventory
    decisions: list[ComponentDecision] = []
    for entry in entries:
        if not isinstance(entry, (tuple, list)):
            raise TypeError("each component must be a (name, expression) tuple or list")
        if len(entry) != 2:
            raise InventoryError("each component must be a (name, expression) pair")
        name, expression = entry
        if not isinstance(name, str):
            raise TypeError("component name must be a string")
        if not name.strip() or not name.isprintable():
            raise InventoryError(f"invalid component name {name!r}")
        if not isinstance(expression, str):
            raise TypeError(f"{name}: license expression must be a string")
        try:
            result = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{name}: {error}") from error
        decisions.append(ComponentDecision(name, expression, result.decision, result.reasons))
    decisions.sort(key=lambda item: (item.component, item.expression))
    return GateReport(tuple(decisions))
