"""Evaluate SPDX license expressions and gate dependency inventories.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser,
:func:`evaluate_expression` judges one expression against a
:class:`LicensePolicy`, and :func:`evaluate_inventory` judges every component
of a dependency inventory.

Grammar, from the loosest binding to the tightest::

    expression = and-expr *("OR" and-expr)
    and-expr   = primary *("AND" primary)
    primary    = "(" expression ")" / license ["WITH" exception]
    license    = idstring ["+"] / ["DocumentRef-" idstring ":"] "LicenseRef-" idstring
    exception  = idstring / ["DocumentRef-" idstring ":"] "AdditionRef-" idstring
    idstring   = 1*(ASCII letter / digit / "-" / ".")

Operators are all upper case or all lower case.  The ``DocumentRef-``,
``LicenseRef-`` and ``AdditionRef-`` prefixes are case-sensitive.  Tokens are
separated by space, tab, CR or LF; parentheses need no separator.

Decisions are :data:`ALLOW`, :data:`REVIEW` or :data:`DENY`.  ``OR`` takes the
most favourable operand and ``AND`` the least favourable one.  A single license
is judged by the first rule that applies:

1. deny, if the license (with or without its exception) is on the denylist;
2. for ``WITH`` terms, the exact ``license WITH exception`` entry on the
   review list, then on the allowlist;
3. review, if the license is on the review list;
4. allow, if the license is on the allowlist (review for a ``WITH`` term, as
   its exception has not been approved);
5. deny, because unlisted licenses are never accepted.

Policy entries match case-insensitively.  A ``X+`` term also matches entries
for ``X``; an ``X+`` entry does not match a plain ``X`` term.

Deliberate limits:

- The official SPDX license and exception lists are not bundled, so any
  well-formed identifier parses; unlisted ones are denied by the policy.
- Deprecated identifiers are not aliased (``GPL-2.0`` is not ``GPL-2.0-only``)
  and license versions are not ordered.
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected.
- Expressions are at most :data:`MAX_EXPRESSION_LENGTH` characters with at most
  :data:`MAX_NESTING_DEPTH` nested parentheses.

:class:`LicenseTerm`, :class:`CompoundExpression`, :class:`ExpressionResult`,
:class:`ComponentDecision` and :class:`GateReport` are output records built by
this module; only :class:`LicensePolicy` is meant to be constructed by callers.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DENY",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "REVIEW",
    "ComponentDecision",
    "CompoundExpression",
    "ExpressionResult",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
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
_IDSTRING = re.compile(r"[A-Za-z0-9.-]+")
_OPERATORS = frozenset({"and", "or", "with"})
_RESERVED = frozenset({"none", "noassertion"})
_REF_PREFIXES = ("documentref-", "licenseref-", "additionref-")


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" and optionally with an exception."""

    license: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        text = self.license + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class CompoundExpression:
    """Two or more operands joined by ``AND`` or ``OR``."""

    operator: str
    operands: tuple[LicenseTerm | CompoundExpression, ...]


@dataclass(frozen=True)
class ExpressionResult:
    """The decision for one expression and the license rules that caused it."""

    decision: str
    reason: str


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one inventory component."""

    name: str
    license: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateReport:
    """Component decisions in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return all(item.decision == ALLOW for item in self.decisions)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict with ``passed``, ``counts`` and ``components``."""
        counts = {decision: 0 for decision in _RANK}
        for item in self.decisions:
            counts[item.decision] += 1
        return {
            "passed": self.passed,
            "counts": counts,
            "components": [item.to_dict() for item in self.decisions],
        }


def _reference(word: str, kind: str) -> bool:
    """Return True if ``word`` is a well-formed ``kind`` (e.g. LicenseRef) reference."""
    document, colon, local = word.rpartition(":")
    if colon:
        if not document.startswith("DocumentRef-"):
            return False
        suffix = document[len("DocumentRef-") :]
        if not _IDSTRING.fullmatch(suffix):
            return False
    prefix = f"{kind}-"
    return local.startswith(prefix) and bool(_IDSTRING.fullmatch(local[len(prefix) :]))


def _identifier(word: str) -> bool:
    """Return True if ``word`` is a plain license or exception identifier."""
    lowered = word.lower()
    return (
        bool(_IDSTRING.fullmatch(word))
        and lowered not in _OPERATORS | _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


class _Parser:
    """Recursive-descent parser over the token list of one expression."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _take(self, what: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {what}")
        self._index += 1
        return token

    def _accept(self, operator: str) -> bool:
        if self._peek() in (operator, operator.lower()):
            self._index += 1
            return True
        return False

    def parse(self) -> LicenseTerm | CompoundExpression:
        node = self._or(0)
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(f"unknown operator or unexpected token {token!r}")
        return node

    def _or(self, depth: int) -> LicenseTerm | CompoundExpression:
        operands = [self._and(depth)]
        while self._accept("OR"):
            operands.append(self._and(depth))
        return operands[0] if len(operands) == 1 else CompoundExpression("OR", tuple(operands))

    def _and(self, depth: int) -> LicenseTerm | CompoundExpression:
        operands = [self._primary(depth)]
        while self._accept("AND"):
            operands.append(self._primary(depth))
        return operands[0] if len(operands) == 1 else CompoundExpression("AND", tuple(operands))

    def _primary(self, depth: int) -> LicenseTerm | CompoundExpression:
        token = self._take("a license or '('")
        if token != "(":
            return self._term(token)
        if depth >= MAX_NESTING_DEPTH:
            raise LicenseExpressionError(f"more than {MAX_NESTING_DEPTH} nested parentheses")
        node = self._or(depth + 1)
        closing = self._take("')'")
        if closing != ")":
            raise LicenseExpressionError(f"expected ')' but found {closing!r}")
        return node

    def _term(self, token: str) -> LicenseTerm:
        or_later = token.endswith("+")
        base = token[:-1] if or_later else token
        if not (_identifier(base) or (not or_later and _reference(base, "LicenseRef"))):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        if not self._accept("WITH"):
            return LicenseTerm(base, or_later)
        exception = self._take("an exception identifier")
        if not (_identifier(exception) or _reference(exception, "AdditionRef")):
            raise LicenseExpressionError(f"invalid exception identifier {exception!r}")
        return LicenseTerm(base, or_later, exception)


def parse_expression(expression: str) -> LicenseTerm | CompoundExpression:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` if ``expression`` is not a string, and
    :class:`LicenseExpressionError` if it is empty, too long, nested too
    deeply, malformed or uses an unknown operator.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    tokens = _TOKEN.findall(expression)
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    return _Parser(tokens).parse()


def _key(license_id: str, exception: str | None) -> str:
    text = license_id if exception is None else f"{license_id} with {exception}"
    return text.lower()


def _entries(label: str, values: object) -> frozenset[str]:
    """Validate one policy list and return its lookup keys."""
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise TypeError(f"{label} must be a list, tuple or set of strings")
    if not all(isinstance(value, str) for value in values):
        raise TypeError(f"{label} entries must be strings")
    keys = set()
    # Sorted so that the first reported bad entry does not depend on set order.
    for value in sorted(values):
        term = parse_expression(value)
        if not isinstance(term, LicenseTerm):
            raise ValueError(f"{label} entry {value!r} must be a single license")
        keys.add(_key(term.license + ("+" if term.or_later else ""), term.exception))
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list.

    Each argument is a list, tuple or set of single licenses such as ``"MIT"``,
    ``"GPL-2.0+"`` or ``"GPL-2.0-only WITH Classpath-exception-2.0"``.  Any list
    may be empty, but not all three.  They are stored as lower-cased lookup
    keys.

    Raises ``TypeError`` for wrong types, :class:`LicenseExpressionError` for a
    malformed entry and ``ValueError`` for a compound entry or an empty policy.
    """

    allow: Collection[str] = ()
    deny: Collection[str] = ()
    review: Collection[str] = ()

    def __post_init__(self) -> None:
        for label in ("allow", "deny", "review"):
            object.__setattr__(self, label, _entries(label, getattr(self, label)))
        if not (self.allow or self.deny or self.review):
            raise ValueError("policy must list at least one license")


def _judge(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str]:
    """Return the decision and reason for a single license."""
    ids = [term.license + "+", term.license] if term.or_later else [term.license]
    bases = {_key(item, None) for item in ids}
    pairs = set() if term.exception is None else {_key(item, term.exception) for item in ids}
    if (bases | pairs) & set(policy.deny):
        return DENY, f"{term} is on the denylist"
    if pairs & set(policy.review):
        return REVIEW, f"{term} requires copyleft review"
    if pairs & set(policy.allow):
        return ALLOW, f"{term} is on the allowlist"
    if bases & set(policy.review):
        return REVIEW, f"{term} requires copyleft review"
    if bases & set(policy.allow):
        if term.exception is None:
            return ALLOW, f"{term} is on the allowlist"
        return REVIEW, f"{term} uses an exception that is not on the allowlist"
    return DENY, f"{term} is not listed by the policy"


def _assess(
    node: LicenseTerm | CompoundExpression, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return the decision for a tree and the reasons that determined it."""
    if isinstance(node, LicenseTerm):
        decision, reason = _judge(node, policy)
        return decision, (reason,)
    results = [_assess(operand, policy) for operand in node.operands]
    if node.operator == "OR":
        return min(results, key=lambda item: _RANK[item[0]])
    worst = max((item[0] for item in results), key=_RANK.__getitem__)
    reasons = [reason for decision, found in results if decision == worst for reason in found]
    return worst, tuple(dict.fromkeys(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionResult:
    """Evaluate one SPDX expression against ``policy``.

    Raises ``TypeError`` for wrong argument types and
    :class:`LicenseExpressionError` for an empty or malformed expression.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decision, reasons = _assess(parse_expression(expression), policy)
    return ExpressionResult(decision, "; ".join(reasons))


def evaluate_inventory(
    components: list[Mapping[str, object]] | tuple[Mapping[str, object], ...],
    policy: LicensePolicy,
) -> GateReport:
    """Evaluate every component of an inventory against ``policy``.

    ``components`` is a non-empty list or tuple of mappings, each with a
    ``name`` (printable, not blank) and a ``license`` expression; other keys
    are ignored and repeated names are judged separately.  An empty inventory
    is rejected so that a failed dependency scan cannot pass the gate.

    Raises ``TypeError`` for wrong types, ``ValueError`` for an empty
    inventory, missing key or bad name, and :class:`LicenseExpressionError`
    (naming the component) for a bad expression.  No partial report is
    returned.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of mappings")
    if not components:
        raise ValueError("components must not be empty")
    decisions = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise TypeError(f"component {index} must be a mapping")
        if "name" not in component or "license" not in component:
            raise ValueError(f"component {index} needs 'name' and 'license'")
        name, text = component["name"], component["license"]
        if not isinstance(name, str) or not isinstance(text, str):
            raise TypeError(f"component {index}: name and license must be strings")
        if not name.strip() or not name.isprintable():
            raise ValueError(f"component {index}: name must be printable and not blank")
        try:
            result = evaluate_expression(text, policy)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{name}: {error}") from error
        decisions.append(ComponentDecision(name, text, result.decision, result.reason))
    return GateReport(tuple(decisions))
