"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX license
expression into a syntax tree with a recursive-descent parser for this
grammar, from loosest to tightest binding::

    or-expression  = and-expression *( "OR" and-expression )
    and-expression = primary *( "AND" primary )
    primary        = "(" or-expression ")" / license [ "WITH" exception ]

Operators are written entirely in upper or entirely in lower case.  Anything
else (an unknown operator, a stray character, unbalanced parentheses, the
``NONE`` and ``NOASSERTION`` placeholders, ...) raises
:class:`LicenseExpressionError`; the parser never guesses.  Identifiers are
checked for syntax only: whether a license is acceptable is up to the policy.

:func:`evaluate_expression` decides an expression under a
:class:`LicensePolicy`.  ``OR`` lets the consumer pick the most favourable
operand and ``AND`` imposes the least favourable one, in the order ``allow``,
``review``, ``deny``.  A single license is decided as follows:

- the strictest list naming it wins: denylist, copyleft-review, allowlist;
- a license on no list is denied;
- a policy entry ``"X WITH Y"`` is more specific than ``"X"`` and wins for that
  exact combination.  Without one, an exception never makes a license more
  acceptable, and turns ``allow`` into ``review`` because its terms are unvetted;
- identifiers match case-insensitively, the GNU spellings ``GPL-2.0`` and
  ``GPL-2.0+`` equal ``GPL-2.0-only`` and ``GPL-2.0-or-later``, and any other
  ``X+`` also matches entries for ``X``.

:func:`evaluate_inventory` applies the policy to every component.  It fails
closed: a missing or malformed license denies the component, and only an
inventory whose components are all allowed passes the gate.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "DEFAULT_COPYLEFT_REVIEW",
    "MAX_NESTING_DEPTH",
    "AndExpression",
    "ComponentDecision",
    "Decision",
    "Evaluation",
    "Expression",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicensePolicyError",
    "LicenseTerm",
    "OrExpression",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Deepest accepted parenthesis nesting; keeps hostile input from exhausting the stack.
MAX_NESTING_DEPTH = 64

#: Copyleft licenses that need review unless a policy lists its own.
DEFAULT_COPYLEFT_REVIEW: tuple[str, ...] = (
    "AGPL-1.0-only",
    "AGPL-1.0-or-later",
    "AGPL-3.0-only",
    "AGPL-3.0-or-later",
    "CDDL-1.0",
    "CDDL-1.1",
    "EPL-1.0",
    "EPL-2.0",
    "EUPL-1.1",
    "EUPL-1.2",
    "GPL-1.0-only",
    "GPL-1.0-or-later",
    "GPL-2.0-only",
    "GPL-2.0-or-later",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "LGPL-2.0-only",
    "LGPL-2.0-or-later",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "MPL-1.1",
    "MPL-2.0",
    "OSL-3.0",
)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_PLACEHOLDERS = frozenset({"NONE", "NOASSERTION"})

_TOKEN_RE = re.compile(r"[()]|[^ \t\r\n()]+")
_ID = r"[A-Za-z0-9][A-Za-z0-9.\-]*"
_RESERVED_PREFIX = r"(?!(?:DocumentRef|LicenseRef|AdditionRef)-)"
_LICENSE_RE = re.compile(
    rf"{_RESERVED_PREFIX}(?P<id>{_ID})(?P<plus>\+?)|(?P<ref>(?:DocumentRef-{_ID}:)?LicenseRef-{_ID})"
)
_EXCEPTION_RE = re.compile(rf"{_RESERVED_PREFIX}{_ID}|(?:DocumentRef-{_ID}:)?AdditionRef-{_ID}")
_GNU_RE = re.compile(r"(?P<base>(?:agpl|gfdl|gpl|lgpl)-\d+\.\d+)(?P<suffix>-only|-or-later)?")


class LicenseExpressionError(ValueError):
    """A string is not a well-formed SPDX license expression.

    Attributes:
        expression: The rejected expression.
        position: Zero-based offset of the problem within ``expression``.
    """

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.expression = expression
        self.position = position


class LicensePolicyError(ValueError):
    """A license policy contains an entry that is not a single license."""


class Decision(StrEnum):
    """Outcome for a license, an expression or a component."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"


#: Decisions ranked from most to least favourable.
_RANK: dict[Decision, int] = {decision: rank for rank, decision in enumerate(Decision)}


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" (``+``) and with an exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        """Return the term in SPDX syntax."""
        suffix = f" WITH {self.exception}" if self.exception is not None else ""
        return f"{self.license_id}{'+' if self.or_later else ''}{suffix}"


@dataclass(frozen=True)
class AndExpression:
    """A conjunction: every operand applies."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        """Return the expression in SPDX syntax."""
        return " AND ".join(
            f"({operand})" if isinstance(operand, OrExpression) else str(operand)
            for operand in self.operands
        )


@dataclass(frozen=True)
class OrExpression:
    """A disjunction: the consumer picks one operand."""

    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        """Return the expression in SPDX syntax."""
        return " OR ".join(str(operand) for operand in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


def _operator(word: str) -> str | None:
    """Return the upper-case operator ``word`` spells, or None."""
    upper = word.upper()
    return upper if upper in _OPERATORS and word in (upper, upper.lower()) else None


class _Parser:
    """Recursive-descent parser with one method per grammar rule."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = [(match.group(), match.start()) for match in _TOKEN_RE.finditer(text)]
        self._index = 0
        self._depth = 0

    def parse(self) -> Expression:
        """Parse the whole input as one expression."""
        if not self._tokens:
            raise LicenseExpressionError("empty license expression", self._text, 0)
        expression = self._or_expression()
        if self._peek() == ")":
            raise self._error("unbalanced ')'")
        if self._peek():
            raise self._operator_error()
        return expression

    def _peek(self) -> str:
        """Return the current token, or ``""`` at the end of the input."""
        return self._tokens[self._index][0] if self._index < len(self._tokens) else ""

    def _error(self, message: str) -> LicenseExpressionError:
        """Build an error located at the current token."""
        at_end = self._index >= len(self._tokens)
        position = len(self._text) if at_end else self._tokens[self._index][1]
        return LicenseExpressionError(message, self._text, position)

    def _operator_error(self) -> LicenseExpressionError:
        """Build the error for a token found where an operator belongs."""
        token = self._peek()
        if _operator(token) == "WITH":
            return self._error("WITH must directly follow a single license identifier")
        return self._error(f"expected an operator (AND, OR, WITH) but found {token!r}")

    def _accept(self, operator: str) -> bool:
        """Consume the current token if it is ``operator``."""
        if _operator(self._peek()) != operator:
            return False
        self._index += 1
        return True

    def _or_expression(self) -> Expression:
        operands = [self._and_expression()]
        while self._accept("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and_expression(self) -> Expression:
        operands = [self._primary()]
        while self._accept("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self) -> Expression:
        return self._group() if self._peek() == "(" else self._license()

    def _group(self) -> Expression:
        if self._depth == MAX_NESTING_DEPTH:
            raise self._error(f"parentheses nested deeper than {MAX_NESTING_DEPTH} levels")
        self._depth += 1
        self._index += 1
        expression = self._or_expression()
        if not self._peek():
            raise self._error("missing ')'")
        if self._peek() != ")":
            raise self._operator_error()
        self._index += 1
        self._depth -= 1
        return expression

    def _license(self) -> LicenseTerm:
        match = self._identifier(_LICENSE_RE, "license")
        exception = None
        if self._accept("WITH"):
            exception = self._identifier(_EXCEPTION_RE, "exception").group()
        return LicenseTerm(match["ref"] or match["id"], bool(match["plus"]), exception)

    def _identifier(self, pattern: re.Pattern[str], kind: str) -> re.Match[str]:
        """Consume an identifier matching ``pattern``."""
        token = self._peek()
        if not token:
            raise self._error(f"expected {kind} identifier but the expression ended")
        if token in "()" or token.upper() in _OPERATORS:
            raise self._error(f"expected {kind} identifier but found {token!r}")
        if token.upper() in _PLACEHOLDERS:
            raise self._error(f"{token!r} does not name a license")
        match = pattern.fullmatch(token)
        if match is None:
            raise self._error(f"invalid {kind} identifier {token!r}")
        self._index += 1
        return match


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into its syntax tree.

    Raises:
        TypeError: ``expression`` is not a string.
        LicenseExpressionError: ``expression`` is empty or malformed, uses an
            unknown operator or nests deeper than :data:`MAX_NESTING_DEPTH`.
    """
    if not isinstance(expression, str):
        raise TypeError(f"expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def _license_key(term: LicenseTerm) -> str:
    """Return the comparison key of a term's license, ignoring its exception."""
    lowered = term.license_id.lower()
    gnu = _GNU_RE.fullmatch(lowered)
    if gnu is None:
        return f"{lowered}+" if term.or_later else lowered
    or_later = term.or_later or gnu["suffix"] == "-or-later"
    return f"{gnu['base']}{'-or-later' if or_later else '-only'}"


def _with_exception(license_key: str, exception: str | None) -> str:
    """Return the comparison key of a license combined with an exception."""
    return license_key if exception is None else f"{license_key} with {exception.lower()}"


def _policy_keys(name: str, entries: object) -> frozenset[str]:
    """Validate one policy list and return its comparison keys."""
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError(f"{name} must be a collection of license identifiers")
    keys: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings, got {type(entry).__name__}")
        try:
            term = parse_expression(entry)
        except LicenseExpressionError as error:
            raise LicensePolicyError(f"{name} entry {entry!r} is invalid: {error}") from error
        if not isinstance(term, LicenseTerm):
            raise LicensePolicyError(f"{name} entry {entry!r} must be a single license")
        keys.add(_with_exception(_license_key(term), term.exception))
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses to allow, to deny and to send to copyleft review.

    Every entry is one license such as ``"MIT"`` or
    ``"GPL-2.0-only WITH Classpath-exception-2.0"``.  The lists are stored as
    frozen sets of normalised comparison keys.

    Raises:
        TypeError: a list is not a collection of strings.
        LicensePolicyError: an entry is malformed or a compound expression.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = DEFAULT_COPYLEFT_REVIEW

    def __post_init__(self) -> None:
        """Validate and normalise the three lists."""
        for name in ("allowlist", "denylist", "copyleft_review"):
            object.__setattr__(self, name, _policy_keys(name, getattr(self, name)))

    def lookup(self, keys: Iterable[str]) -> Decision | None:
        """Return the strictest decision listed for any of ``keys``, if any."""
        wanted = frozenset(keys)
        for entries, decision in (
            (self.denylist, Decision.DENY),
            (self.copyleft_review, Decision.REVIEW),
            (self.allowlist, Decision.ALLOW),
        ):
            if not wanted.isdisjoint(entries):
                return decision
        return None


@dataclass(frozen=True)
class Evaluation:
    """Decision for an expression and the reasons that determined it."""

    decision: Decision
    reasons: tuple[str, ...]


_LISTED_REASON: dict[Decision, str] = {
    Decision.DENY: "is on the denylist",
    Decision.REVIEW: "requires copyleft review",
    Decision.ALLOW: "is on the allowlist",
}


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> Evaluation:
    """Decide a single license, with or without an exception."""
    key = _license_key(term)
    keys = (key, key.removesuffix("+"))
    exact = policy.lookup(_with_exception(item, term.exception) for item in keys)
    if exact is not None:
        return Evaluation(exact, (f"{term} {_LISTED_REASON[exact]}",))
    base = policy.lookup(keys)
    if base is None:
        return Evaluation(Decision.DENY, (f"{term} is not on any policy list",))
    if base is Decision.ALLOW:
        reason = f"{term} requires review: the exception is not on the allowlist"
        return Evaluation(Decision.REVIEW, (reason,))
    return Evaluation(base, (f"{term}: {term.license_id} {_LISTED_REASON[base]}",))


def _evaluate(expression: Expression, policy: LicensePolicy) -> Evaluation:
    """Decide a syntax tree bottom-up."""
    if isinstance(expression, LicenseTerm):
        return _evaluate_term(expression, policy)
    results = [_evaluate(operand, policy) for operand in expression.operands]
    pick = min if isinstance(expression, OrExpression) else max
    decision = pick((result.decision for result in results), key=_RANK.__getitem__)
    reasons = (
        reason for result in results if result.decision is decision for reason in result.reasons
    )
    return Evaluation(decision, tuple(dict.fromkeys(reasons)))


def evaluate_expression(expression: str, policy: LicensePolicy) -> Evaluation:
    """Parse ``expression`` and decide it under ``policy``.

    Raises:
        TypeError: an argument has the wrong type.
        LicenseExpressionError: ``expression`` is malformed.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError(f"policy must be a LicensePolicy, got {type(policy).__name__}")
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy decision for one component.

    Attributes:
        name: Component name, stripped of surrounding whitespace.
        version: Component version; ``""`` when missing.
        license: Declared license expression; ``""`` when missing.
        decision: Whether the component is allowed, needs review or is denied.
        reasons: Why, one entry per license that determined the decision.
    """

    name: str
    version: str
    license: str
    decision: Decision
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "decision": self.decision.value,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Component decisions sorted by name, version and license."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> Decision:
        """The least favourable component decision; ``allow`` without components."""
        decisions = (component.decision for component in self.components)
        return max(decisions, key=_RANK.__getitem__, default=Decision.ALLOW)

    @property
    def passed(self) -> bool:
        """True only when no component is denied or awaits review."""
        return self.decision is Decision.ALLOW

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict with the count of every decision."""
        counts = {decision.value: 0 for decision in Decision}
        for component in self.components:
            counts[component.decision.value] += 1
        return {
            "passed": self.passed,
            "decision": self.decision.value,
            "counts": counts,
            "components": [component.to_dict() for component in self.components],
        }


def _optional_text(record: Mapping[str, object], key: str, name: str) -> str:
    """Return an optional, stripped string field; ``""`` when missing."""
    value = record.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{name}: {key} must be a string or None")
    return value.strip()


def _decide_component(record: object, policy: LicensePolicy) -> ComponentDecision:
    """Validate one inventory record and decide it, failing closed."""
    if not isinstance(record, Mapping):
        raise TypeError(f"component must be a mapping, got {type(record).__name__}")
    name = record.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    name = name.strip()
    version = _optional_text(record, "version", name)
    license_text = _optional_text(record, "license", name)
    if not license_text:
        evaluation = Evaluation(Decision.DENY, ("no license declared",))
    else:
        try:
            evaluation = evaluate_expression(license_text, policy)
        except LicenseExpressionError as error:
            evaluation = Evaluation(Decision.DENY, (f"invalid license expression: {error}",))
    return ComponentDecision(name, version, license_text, evaluation.decision, evaluation.reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory under ``policy``.

    Each component is a mapping with a ``name`` and optional ``version`` and
    ``license`` strings; other keys are ignored.  A missing or malformed
    license denies that component without hiding the decisions for the others.

    Raises:
        TypeError: an argument, a component or a field has the wrong type.
        ValueError: a component has no name.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError(f"policy must be a LicensePolicy, got {type(policy).__name__}")
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise TypeError("components must be a collection of component mappings")
    decisions = [_decide_component(record, policy) for record in components]
    decisions.sort(key=lambda item: (item.name, item.version, item.license))
    return GateReport(tuple(decisions))
