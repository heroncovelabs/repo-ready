"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` decides one
expression against a :class:`LicensePolicy` and :func:`evaluate_inventory`
gates a whole component inventory.

Grammar, from loosest to tightest binding::

    or-expr   = and-expr *( "OR" and-expr )
    and-expr  = with-expr *( "AND" with-expr )
    with-expr = "(" or-expr ")" / license [ "WITH" exception ]
    license   = idstring ["+"] / [ "DocumentRef-" idstring ":" ] "LicenseRef-" idstring
    exception = idstring / [ "DocumentRef-" idstring ":" ] "AdditionRef-" idstring

``idstring`` is one or more ASCII letters, digits, ``-`` or ``.``.  Operators
are all upper case or all lower case; identifiers and reference prefixes match
case-insensitively.  Tokens are separated by spaces, tabs, CR or LF, which are
optional next to parentheses.

Policy decisions, per license term:

- a list entry is a single term: ``X``, ``X+`` or either one ``WITH E``;
- ``deny`` takes precedence over ``review``, which takes precedence over ``allow``;
- ``X+`` uses the entries for ``X+``, and failing that those for ``X``;
- ``X WITH E`` uses the entries for the whole combination.  Without one, the
  entries for the license alone apply, except that ``allow`` becomes ``review``;
- a term matching no entry is ``deny``.

``AND`` takes the most restrictive operand and ``OR`` the least restrictive.
The gate passes only when every component is ``allow``.

Deliberate limits:

- identifiers are not checked against the SPDX license or exception lists (an
  unlisted identifier is denied by the policy);
- ``-only`` and ``-or-later`` identifiers are not equated with ``X`` or ``X+``;
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected;
- expressions are limited to :data:`MAX_EXPRESSION_LENGTH` characters and
  :data:`MAX_NESTING_DEPTH` nested parentheses.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "REVIEW",
    "AndExpression",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "InventoryError",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "PolicyError",
    "SpdxExpressionError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_RANK: dict[str, int] = {ALLOW: 0, REVIEW: 1, DENY: 2}
_TOKEN = re.compile(r"[()]|[^ \t\r\n()]+")
_IDSTRING = r"[A-Za-z0-9.\-]+"
_PLAIN = re.compile(_IDSTRING)
_REF_FLAGS = re.IGNORECASE | re.ASCII  # ASCII: no Unicode case folding into A-Z
_LICENSE_REF = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?LicenseRef-{_IDSTRING}", _REF_FLAGS)
_ADDITION_REF = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?AdditionRef-{_IDSTRING}", _REF_FLAGS)
_REF_PREFIXES = ("documentref-", "licenseref-", "additionref-")
_OPERATORS = frozenset({"and", "or", "with"})
_RESERVED = _OPERATORS | {"none", "noassertion"}


class SpdxExpressionError(ValueError):
    """A license expression is empty, malformed or over a documented limit."""


class PolicyError(ValueError):
    """A license policy is empty or has a malformed entry."""


class InventoryError(ValueError):
    """A component inventory is empty or has a malformed component."""


def _is_license_ref(word: str) -> bool:
    return _LICENSE_REF.fullmatch(word) is not None


def _is_license_id(word: str) -> bool:
    if _is_license_ref(word):
        return True
    lowered = word.lower()
    return (
        _PLAIN.fullmatch(word) is not None
        and lowered not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


def _is_exception_id(word: str) -> bool:
    if _ADDITION_REF.fullmatch(word) is not None:
        return True
    return _is_license_id(word) and not _is_license_ref(word)


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" and optionally ``WITH`` an exception.

    Raises:
        TypeError: a field has the wrong type.
        SpdxExpressionError: an identifier is malformed, or ``or_later`` is
            set on a ``LicenseRef``.
    """

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.license_id, str):
            raise TypeError("license_id must be a string")
        if not isinstance(self.or_later, bool):
            raise TypeError("or_later must be a bool")
        if self.exception is not None and not isinstance(self.exception, str):
            raise TypeError("exception must be a string or None")
        if not _is_license_id(self.license_id):
            raise SpdxExpressionError(f"invalid license identifier: {self.license_id!r}")
        if self.or_later and _is_license_ref(self.license_id):
            raise SpdxExpressionError(f"'+' is not allowed on a LicenseRef: {self.license_id!r}")
        if self.exception is not None and not _is_exception_id(self.exception):
            raise SpdxExpressionError(f"invalid exception identifier: {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


def _check_operands(operands: object) -> None:
    if not isinstance(operands, tuple):
        raise TypeError("operands must be a tuple")
    if not all(isinstance(item, (LicenseTerm, AndExpression, OrExpression)) for item in operands):
        raise TypeError("each operand must be an expression node")
    if len(operands) < 2:
        raise SpdxExpressionError("a compound expression needs at least two operands")


@dataclass(frozen=True)
class AndExpression:
    """Operands that all apply.

    Raises ``TypeError`` for a non-tuple or a non-node operand and
    :class:`SpdxExpressionError` for fewer than two operands.
    """

    operands: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Operands of which the licensee chooses one.

    Raises ``TypeError`` for a non-tuple or a non-node operand and
    :class:`SpdxExpressionError` for fewer than two operands.
    """

    operands: tuple[Node, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)


Node = LicenseTerm | AndExpression | OrExpression


class _Parser:
    """Recursive-descent parser over the token list of one expression."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._position = 0
        self._depth = 0

    def parse(self) -> Node:
        node = self._or()
        token = self._peek()
        if token is not None:
            raise SpdxExpressionError(f"unexpected token or unknown operator: {token!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._position] if self._position < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxExpressionError("unexpected end of expression")
        self._position += 1
        return token

    def _accept(self, operator: str) -> bool:
        if self._peek() in (operator, operator.lower()):
            self._position += 1
            return True
        return False

    def _or(self) -> Node:
        operands = [self._and()]
        while self._accept("OR"):
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and(self) -> Node:
        operands = [self._with()]
        while self._accept("AND"):
            operands.append(self._with())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _with(self) -> Node:
        token = self._take()
        if token == "(":
            return self._group()
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        exception = self._take() if self._accept("WITH") else None
        return LicenseTerm(license_id, or_later, exception)

    def _group(self) -> Node:
        self._depth += 1
        if self._depth > MAX_NESTING_DEPTH:
            raise SpdxExpressionError(f"parentheses nested deeper than {MAX_NESTING_DEPTH}")
        node = self._or()
        if self._take() != ")":
            raise SpdxExpressionError("expected ')' or a known operator")
        self._depth -= 1
        return node


def parse_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a tree of expression nodes.

    Raises:
        TypeError: ``expression`` is not a string.
        SpdxExpressionError: it is empty, malformed, uses an unknown operator
            or exceeds a documented limit.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise SpdxExpressionError(f"expression longer than {MAX_EXPRESSION_LENGTH} characters")
    tokens = _TOKEN.findall(expression)
    if not tokens:
        raise SpdxExpressionError("expression is empty")
    return _Parser(tokens).parse()


def _key(license_id: str, or_later: bool, exception: str | None) -> str:
    text = license_id + ("+" if or_later else "")
    if exception is not None:
        text = f"{text} with {exception}"
    return text.lower()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each list is a list, tuple, set or frozenset of strings and is stored as a
    frozenset.  Any one list may be empty, but not all three.

    Raises:
        TypeError: a list or an entry has the wrong type.
        PolicyError: an entry is not a single valid license term, or all
            three lists are empty.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        keys: dict[str, frozenset[str]] = {}
        for decision, name in ((ALLOW, "allow"), (DENY, "deny"), (REVIEW, "review")):
            entries = getattr(self, name)
            if not isinstance(entries, (list, tuple, set, frozenset)):
                raise TypeError(f"{name} must be a list, tuple, set or frozenset")
            if not all(isinstance(entry, str) for entry in entries):
                raise TypeError(f"every {name} entry must be a string")
            object.__setattr__(self, name, frozenset(entries))
            keys[decision] = frozenset(_entry_key(name, entry) for entry in sorted(entries))
        if not any(keys.values()):
            raise PolicyError("policy has no entries")
        object.__setattr__(self, "_keys", keys)

    def _lookup(self, *candidates: str) -> str | None:
        """Return the decision for the first listed candidate, most severe list first."""
        keys: dict[str, frozenset[str]] = getattr(self, "_keys")
        for candidate in candidates:
            for decision in (DENY, REVIEW, ALLOW):
                if candidate in keys[decision]:
                    return decision
        return None


def _entry_key(list_name: str, entry: str) -> str:
    try:
        node = parse_expression(entry)
    except SpdxExpressionError as error:
        raise PolicyError(f"invalid {list_name} entry {entry!r}: {error}") from error
    if not isinstance(node, LicenseTerm):
        raise PolicyError(f"{list_name} entry {entry!r} must be a single license term")
    return _key(node.license_id, node.or_later, node.exception)


@dataclass(frozen=True)
class Evaluation:
    """Outcome of one expression: the decision and the terms that decided it."""

    decision: str
    reasons: tuple[str, ...]


def _decide_term(term: LicenseTerm, policy: LicensePolicy) -> Evaluation:
    versions = (True, False) if term.or_later else (False,)
    if term.exception is not None:
        combined = policy._lookup(*(_key(term.license_id, v, term.exception) for v in versions))
        if combined is not None:
            return Evaluation(combined, (f"{term}: {combined} (listed combination)",))
    decision = policy._lookup(*(_key(term.license_id, v, None) for v in versions))
    if decision is None:
        return Evaluation(DENY, (f"{term}: deny (not listed in the policy)",))
    if term.exception is not None and decision == ALLOW:
        return Evaluation(REVIEW, (f"{term}: review (exception not listed for allowed license)",))
    return Evaluation(decision, (f"{term}: {decision} (listed license)",))


def _decide(node: Node, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, LicenseTerm):
        return _decide_term(node, policy)
    results = [_decide(operand, policy) for operand in node.operands]
    choose = max if isinstance(node, AndExpression) else min
    decision = choose((result.decision for result in results), key=_RANK.__getitem__)
    deciding = [result for result in results if result.decision == decision]
    if isinstance(node, OrExpression) and decision != DENY:
        deciding = deciding[:1]
    reasons = dict.fromkeys(reason for result in deciding for reason in result.reasons)
    return Evaluation(decision, tuple(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> Evaluation:
    """Decide ``expression`` against ``policy``.

    Raises:
        TypeError: an argument has the wrong type.
        SpdxExpressionError: the expression is rejected by
            :func:`parse_expression`.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _decide(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one component."""

    name: str
    expression: str
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Component decisions sorted by name, then expression."""

    components: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when there are components and every one is allowed."""
        return bool(self.components) and all(c.decision == ALLOW for c in self.components)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "components": [component.to_dict() for component in self.components],
        }


def _pairs(components: object) -> list[tuple[str, str]]:
    if isinstance(components, Mapping):
        items: list[object] = list(components.items())
    elif isinstance(components, (list, tuple)):
        items = list(components)
    else:
        raise TypeError("components must be a mapping, list or tuple")
    if not items:
        raise InventoryError("component inventory is empty")
    pairs: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, (list, tuple)):
            raise TypeError("each component must be a (name, expression) pair")
        if len(item) != 2:
            raise InventoryError("each component must be a (name, expression) pair")
        name, expression = item
        if not isinstance(name, str):
            raise TypeError("component name must be a string")
        if not name.strip() or not name.isprintable():
            raise InventoryError(f"invalid component name: {name!r}")
        if not isinstance(expression, str):
            raise TypeError(f"{name}: license expression must be a string")
        pairs.append((name, expression))
    return sorted(pairs)


def evaluate_inventory(
    components: Mapping[str, str] | list[tuple[str, str]] | tuple[tuple[str, str], ...],
    policy: LicensePolicy,
) -> GateReport:
    """Gate every component of an inventory against ``policy``.

    ``components`` maps names to expressions, or is a list or tuple of
    ``(name, expression)`` pairs (repeated names are kept).  An empty
    inventory is rejected so that the gate cannot pass by checking nothing.

    Raises:
        TypeError: an argument, component, name or expression has the wrong type.
        InventoryError: the inventory is empty, a pair does not have two items
            or a name is blank or unprintable.
        SpdxExpressionError: any expression is rejected; no report is produced.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decisions: list[ComponentDecision] = []
    for name, expression in _pairs(components):
        try:
            result = evaluate_expression(expression, policy)
        except SpdxExpressionError as error:
            raise SpdxExpressionError(f"{name}: {error}") from error
        decisions.append(ComponentDecision(name, expression, result.decision, result.reasons))
    return GateReport(tuple(decisions))
