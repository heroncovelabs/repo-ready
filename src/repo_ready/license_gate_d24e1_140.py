"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_license_expression` is a recursive-descent
parser for SPDX license expressions, and :func:`evaluate_inventory` judges a
component inventory against a :class:`LicensePolicy`.

Grammar, from the loosest to the tightest binding operator::

    or-expression  = and-expression *("OR" and-expression)
    and-expression = primary *("AND" primary)
    primary        = "(" or-expression ")" / term
    term           = simple ["WITH" exception]
    simple         = license-id ["+"] / license-ref

``license-ref`` is ``[DocumentRef-x:]LicenseRef-y`` and ``exception`` is an
exception id or ``[DocumentRef-x:]AdditionRef-y``.  Operators are written all
upper case or all lower case.  Tokens are separated by spaces, tabs, CR or LF;
parentheses need no surrounding whitespace.

Policy decisions for one term, first match wins:

1. ``deny``: a denylist entry names the license.  ``+`` is ignored, and an
   entry without an exception also covers every ``WITH`` form.
2. ``review``: the copyleft-review list holds exactly this term.
3. ``allow``: the allowlist holds exactly this term.
4. ``review``: the term has an exception and the copyleft-review list holds
   the same license (and ``+``) without one.
5. ``deny``: the term is on no list.

``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient.  License and exception ids match case-insensitively.

Deliberate limits:

- Ids are checked for syntax only, not against the SPDX license list; an
  unrecognised id is denied unless the policy lists it.
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected.
- Expressions longer than :data:`MAX_EXPRESSION_LENGTH` characters or nested
  deeper than :data:`MAX_NESTING_DEPTH` parentheses are rejected.
- ``+`` does not expand to later versions; ``X+`` must be listed as ``X+`` to
  be allowed or reviewed.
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
    "GateReport",
    "LicenseCompound",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_license_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_ID = r"[A-Za-z0-9.-]+"
_ID_RE = re.compile(_ID)
_LICENSE_REF_RE = re.compile(rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}")
_ADDITION_REF_RE = re.compile(rf"(?:DocumentRef-{_ID}:)?AdditionRef-{_ID}")
_TOKEN_RE = re.compile(r"[ \t\r\n]+|[()]|[A-Za-z0-9.:+-]+|.", re.DOTALL)
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})
_REF_PREFIXES = ("licenseref-", "documentref-", "additionref-")


class LicenseExpressionError(ValueError):
    """A license expression or identifier is empty, malformed or too large."""


def _is_plain_id(text: str) -> bool:
    lowered = text.lower()
    return (
        _ID_RE.fullmatch(text) is not None
        and lowered not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" and optionally with an exception.

    Raises ``TypeError`` for wrong field types and
    :class:`LicenseExpressionError` for malformed identifiers.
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
        is_ref = _LICENSE_REF_RE.fullmatch(self.license_id) is not None
        if not is_ref and not _is_plain_id(self.license_id):
            raise LicenseExpressionError(f"invalid license identifier: {self.license_id!r}")
        if is_ref and self.or_later:
            raise LicenseExpressionError(f"'+' cannot follow a LicenseRef: {self.license_id!r}")
        if self.exception is not None and not (
            _is_plain_id(self.exception) or _ADDITION_REF_RE.fullmatch(self.exception)
        ):
            raise LicenseExpressionError(f"invalid exception identifier: {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class LicenseCompound:
    """An ``AND`` or ``OR`` of two or more sub-expressions.

    Raises ``TypeError`` for wrong field types and ``ValueError`` for another
    operator or fewer than two operands.
    """

    operator: str
    operands: tuple[LicenseTerm | LicenseCompound, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")
        if not isinstance(self.operands, tuple) or not all(
            isinstance(item, (LicenseTerm, LicenseCompound)) for item in self.operands
        ):
            raise TypeError("operands must be a tuple of license expressions")
        if self.operator not in ("AND", "OR"):
            raise ValueError(f"operator must be 'AND' or 'OR': {self.operator!r}")
        if len(self.operands) < 2:
            raise ValueError("a compound expression needs at least two operands")


class _Parser:
    """Recursive-descent parser over a token list."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._index = 0
        self._depth = 0

    def parse(self) -> LicenseTerm | LicenseCompound:
        node = self._or()
        if self._peek() is not None:
            raise LicenseExpressionError(f"unknown operator or unexpected token: {self._peek()!r}")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self._index += 1
        return token

    def _accept(self, operator: str) -> bool:
        if self._peek() not in (operator, operator.lower()):
            return False
        self._index += 1
        return True

    def _or(self) -> LicenseTerm | LicenseCompound:
        operands = [self._and()]
        while self._accept("OR"):
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else LicenseCompound("OR", tuple(operands))

    def _and(self) -> LicenseTerm | LicenseCompound:
        operands = [self._primary()]
        while self._accept("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else LicenseCompound("AND", tuple(operands))

    def _primary(self) -> LicenseTerm | LicenseCompound:
        token = self._take()
        if token != "(":
            or_later = token.endswith("+")
            license_id = token[:-1] if or_later else token
            exception = self._take() if self._accept("WITH") else None
            return LicenseTerm(license_id, or_later, exception)
        self._depth += 1
        if self._depth > MAX_NESTING_DEPTH:
            raise LicenseExpressionError(f"parentheses nested deeper than {MAX_NESTING_DEPTH}")
        node = self._or()
        if self._take() != ")":
            raise LicenseExpressionError("expected ')'")
        self._depth -= 1
        return node


def parse_license_expression(expression: str) -> LicenseTerm | LicenseCompound:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` when ``expression`` is not a string and
    :class:`LicenseExpressionError` when it is empty, malformed, uses an
    unknown operator or exceeds a size limit.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    tokens = [token for token in _TOKEN_RE.findall(expression) if token.strip(" \t\r\n")]
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    return _Parser(tokens).parse()


def _policy_terms(name: str, entries: object) -> frozenset[LicenseTerm]:
    if isinstance(entries, (str, bytes, bytearray, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError(f"{name} must be a collection of license strings")
    terms = set()
    for entry in entries:
        if isinstance(entry, LicenseTerm):
            terms.add(entry)
            continue
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings")
        term = parse_license_expression(entry)
        if not isinstance(term, LicenseTerm):
            raise LicenseExpressionError(f"{name} entry must be a single term: {entry!r}")
        terms.add(term)
    return frozenset(terms)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each entry is a single term such as ``"MIT"`` or
    ``"GPL-2.0-only WITH Classpath-exception-2.0"``.  Any list may be empty,
    since unlisted licenses are denied.  Raises ``TypeError`` for wrong types
    and :class:`LicenseExpressionError` for empty, malformed or compound
    entries.
    """

    allow: frozenset[LicenseTerm] = frozenset()
    deny: frozenset[LicenseTerm] = frozenset()
    review: frozenset[LicenseTerm] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allow", "deny", "review"):
            object.__setattr__(self, name, _policy_terms(name, getattr(self, name)))


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component, or for a bare expression (``name=""``).

    ``reasons`` explains the terms that determined the decision.  Raises
    ``TypeError`` for wrong field types and ``ValueError`` for an unknown
    decision, an empty license or empty reasons.
    """

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (self.name, self.license, self.decision)):
            raise TypeError("name, license and decision must be strings")
        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) for reason in self.reasons
        ):
            raise TypeError("reasons must be a tuple of strings")
        if self.decision not in DECISIONS:
            raise ValueError(f"unknown decision: {self.decision!r}")
        if not self.license or not self.reasons:
            raise ValueError("license and reasons must not be empty")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "license": self.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions, sorted by name and then license.

    ``components`` may be empty (a project without dependencies), which
    passes.  Raises ``TypeError`` unless it is a tuple of decisions.
    """

    components: tuple[ComponentDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.components, tuple) or not all(
            isinstance(item, ComponentDecision) for item in self.components
        ):
            raise TypeError("components must be a tuple of ComponentDecision")

    @property
    def decision(self) -> str:
        """The strictest component decision; ``allow`` when there are none."""
        return max(
            (item.decision for item in self.components), key=DECISIONS.index, default="allow"
        )

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.decision == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision,
            "components": [item.to_dict() for item in self.components],
        }


def _key(term: LicenseTerm) -> tuple[str, bool, str | None]:
    exception = None if term.exception is None else term.exception.lower()
    return term.license_id.lower(), term.or_later, exception


def _judge_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str]:
    license_id, or_later, exception = key = _key(term)
    for denied_id, _, denied_exception in map(_key, policy.deny):
        if denied_id == license_id and denied_exception in (None, exception):
            return "deny", f"{term} is on the denylist"
    review = {_key(entry) for entry in policy.review}
    if key in review:
        return "review", f"{term} requires copyleft review"
    if key in {_key(entry) for entry in policy.allow}:
        return "allow", f"{term} is on the allowlist"
    if (license_id, or_later, None) in review:
        return "review", f"{term} requires copyleft review"
    return "deny", f"{term} is not on any policy list"


def _judge(
    node: LicenseTerm | LicenseCompound, policy: LicensePolicy
) -> tuple[str, list[str]]:
    if isinstance(node, LicenseTerm):
        decision, reason = _judge_term(node, policy)
        return decision, [reason]
    results = [_judge(operand, policy) for operand in node.operands]
    pick = max if node.operator == "AND" else min
    decision = pick((result[0] for result in results), key=DECISIONS.index)
    deciding = [reasons for verdict, reasons in results if verdict == decision]
    if node.operator == "OR" and decision != "deny":
        deciding = deciding[:1]  # the first of the best alternatives is the one chosen
    return decision, list(dict.fromkeys(reason for reasons in deciding for reason in reasons))


def _decide(name: str, expression: str, policy: LicensePolicy) -> ComponentDecision:
    decision, reasons = _judge(parse_license_expression(expression), policy)
    return ComponentDecision(name, expression, decision, tuple(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> ComponentDecision:
    """Evaluate one SPDX expression against ``policy``.

    The result has an empty ``name`` and keeps ``expression`` unchanged.
    Raises ``TypeError`` for wrong argument types and
    :class:`LicenseExpressionError` for an empty or malformed expression.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _decide("", expression, policy)


def evaluate_inventory(components: object, policy: LicensePolicy) -> GateReport:
    """Evaluate every component of an inventory against ``policy``.

    ``components`` maps names to license expressions, or is an iterable of
    ``(name, expression)`` pairs (names may repeat).  It may be empty, for a
    project without dependencies.  Names must be non-empty, printable and have
    no surrounding whitespace.

    Raises ``TypeError`` for wrong types, ``ValueError`` for a bad name and
    :class:`LicenseExpressionError`, naming the component, for an empty or
    malformed expression; no partial report is returned.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if isinstance(components, Mapping):
        components = components.items()
    elif isinstance(components, (str, bytes, bytearray)) or not isinstance(components, Iterable):
        raise TypeError("components must be a mapping or an iterable of pairs")
    decisions = []
    for item in components:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise TypeError("each component must be a (name, expression) pair")
        name, expression = item
        if not isinstance(name, str) or not isinstance(expression, str):
            raise TypeError("component name and expression must be strings")
        if not name or name != name.strip() or not name.isprintable():
            raise ValueError(f"invalid component name: {name!r}")
        try:
            decisions.append(_decide(name, expression, policy))
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{name}: {error}") from error
    decisions.sort(key=lambda item: (item.name, item.license))
    return GateReport(tuple(decisions))
