"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser,
:func:`evaluate_expression` judges one expression against a
:class:`LicensePolicy`, and :func:`evaluate_inventory` gates a whole component
inventory.

Grammar (``+`` binds tightest, then ``WITH``, ``AND`` and ``OR``)::

    or-expr  = and-expr *("OR" and-expr)
    and-expr = primary *("AND" primary)
    primary  = "(" or-expr ")" / license ["WITH" exception]
    license  = id ["+"] / ["DocumentRef-" id ":"] "LicenseRef-" id
    exception = id / ["DocumentRef-" id ":"] "AdditionRef-" id

Operators are all upper case or all lower case; mixed case is an error.
Tokens are separated by spaces, tabs, carriage returns, newlines or
parentheses.

Decisions are ``allow``, ``review`` or ``deny``.  ``AND`` takes the most
restrictive operand and ``OR`` the least restrictive one.  A license term is
judged as follows, matching identifiers case-insensitively:

1. If the exact term is listed, the strictest list naming it decides
   (denylist, then copyleft-review, then allowlist).
2. Otherwise, for a term with ``+`` or ``WITH``, the term without the ``+``
   and/or exception is looked up: denylisted gives ``deny``; review-listed or
   allowlisted gives ``review``, because the later versions or the exception
   have not been vetted.
3. Otherwise the term is unlisted and gives ``deny``.

Deliberate limits:

- No SPDX license list is bundled, so any well-formed identifier parses; the
  policy denies the ones it does not list.
- Deprecated and current identifiers are not aliased (``GPL-2.0+`` and
  ``GPL-2.0-or-later`` are different terms).
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected.
- Expressions are at most :data:`MAX_EXPRESSION_LENGTH` characters with at
  most :data:`MAX_NESTING_DEPTH` nested parentheses.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "AndExpression",
    "ComponentDecision",
    "GateReport",
    "LicensePolicy",
    "LicenseTerm",
    "OrExpression",
    "SPDXExpressionError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")
MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_ID = r"[A-Za-z0-9.-]+"
_PLAIN_ID = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_DOCUMENT = rf"(?:DocumentRef-{_ID}:)?"
_LICENSE_REF = re.compile(rf"{_DOCUMENT}LicenseRef-{_ID}")
_ADDITION_REF = re.compile(rf"{_DOCUMENT}AdditionRef-{_ID}")
_PLAIN = re.compile(_PLAIN_ID)
_TOKEN = re.compile(r"[ \t\r\n]+|[()]|[^ \t\r\n()]+")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})
_REF_PREFIXES = ("licenseref-", "documentref-", "additionref-")


class SPDXExpressionError(ValueError):
    """A malformed SPDX expression or an unknown operator."""


def _is_plain_id(text: str) -> bool:
    lowered = text.lower()
    return (
        _PLAIN.fullmatch(text) is not None
        and lowered not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


def _is_license_id(text: str) -> bool:
    return _is_plain_id(text) or _LICENSE_REF.fullmatch(text) is not None


def _is_exception_id(text: str) -> bool:
    return _is_plain_id(text) or _ADDITION_REF.fullmatch(text) is not None


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" and/or with an exception.

    Raises ``TypeError`` for wrong field types and
    :class:`SPDXExpressionError` for malformed identifiers, including ``+`` on
    a ``LicenseRef``.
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
            raise SPDXExpressionError(f"invalid license identifier {self.license_id!r}")
        if self.or_later and not _is_plain_id(self.license_id):
            raise SPDXExpressionError(f"'+' is not allowed on {self.license_id!r}")
        if self.exception is not None and not _is_exception_id(self.exception):
            raise SPDXExpressionError(f"invalid exception identifier {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


def _check_operands(operands: object) -> None:
    if not isinstance(operands, tuple):
        raise TypeError("operands must be a tuple")
    if not all(isinstance(item, (LicenseTerm, AndExpression, OrExpression)) for item in operands):
        raise TypeError("each operand must be a parsed expression")
    if len(operands) < 2:
        raise ValueError("at least two operands are required")


@dataclass(frozen=True)
class AndExpression:
    """All operands apply.

    Raises ``TypeError`` for wrong types and ``ValueError`` for fewer than two
    operands.
    """

    operands: tuple[Expression, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)

    def __str__(self) -> str:
        return " AND ".join(
            f"({item})" if isinstance(item, OrExpression) else str(item)
            for item in self.operands
        )


@dataclass(frozen=True)
class OrExpression:
    """Any one operand may be chosen.

    Raises ``TypeError`` for wrong types and ``ValueError`` for fewer than two
    operands.
    """

    operands: tuple[Expression, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)

    def __str__(self) -> str:
        return " OR ".join(str(item) for item in self.operands)


Expression = LicenseTerm | AndExpression | OrExpression


class _Parser:
    """Recursive-descent parser over ``(position, token)`` pairs."""

    def __init__(self, expression: str) -> None:
        self._tokens = [
            (match.start(), match.group())
            for match in _TOKEN.finditer(expression)
            if match.group()[0] not in " \t\r\n"
        ]
        self._index = 0
        self._end = len(expression)

    def parse(self) -> Expression:
        if not self._tokens:
            raise SPDXExpressionError("expression is empty")
        node = self._or(0)
        if self._index < len(self._tokens):
            raise self._error("expected AND, OR or end of expression")
        return node

    def _peek(self) -> str | None:
        return self._tokens[self._index][1] if self._index < len(self._tokens) else None

    def _error(self, message: str) -> SPDXExpressionError:
        if self._index < len(self._tokens):
            position, token = self._tokens[self._index]
            return SPDXExpressionError(f"{message} at position {position}, found {token!r}")
        return SPDXExpressionError(f"{message} at position {self._end}, found end of expression")

    def _accept(self, *words: str) -> bool:
        if self._peek() in words:
            self._index += 1
            return True
        return False

    def _or(self, depth: int) -> Expression:
        operands = [self._and(depth)]
        while self._accept("OR", "or"):
            operands.append(self._and(depth))
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def _and(self, depth: int) -> Expression:
        operands = [self._primary(depth)]
        while self._accept("AND", "and"):
            operands.append(self._primary(depth))
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def _primary(self, depth: int) -> Expression:
        if self._peek() == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise self._error(f"more than {MAX_NESTING_DEPTH} nested parentheses")
            self._index += 1
            node = self._or(depth + 1)
            if not self._accept(")"):
                raise self._error("expected ')'")
            return node
        word = self._peek() or ""
        or_later = word.endswith("+")
        license_id = word[:-1] if or_later else word
        valid = _is_plain_id(license_id) if or_later else _is_license_id(license_id)
        if not valid:
            raise self._error("expected a license identifier or '('")
        self._index += 1
        exception = None
        if self._accept("WITH", "with"):
            exception = self._peek()
            if exception is None or not _is_exception_id(exception):
                raise self._error("expected an exception identifier")
            self._index += 1
        return LicenseTerm(license_id, or_later, exception)


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` if ``expression`` is not a string and
    :class:`SPDXExpressionError` if it is empty, malformed, uses an unknown
    operator or exceeds the length or nesting limit.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise SPDXExpressionError(f"expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    return _Parser(expression).parse()


_Key = tuple[str, bool, "str | None"]


def _key(term: LicenseTerm) -> _Key:
    exception = None if term.exception is None else term.exception.lower()
    return term.license_id.lower(), term.or_later, exception


def _policy_keys(entries: object, label: str) -> frozenset[_Key]:
    if isinstance(entries, (str, bytes, bytearray, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError(f"{label} must be a collection of strings")
    items = list(entries)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"{label} entries must be strings")
    keys = set()
    for item in sorted(items):
        term = parse_expression(item)
        if not isinstance(term, LicenseTerm):
            raise ValueError(f"{label} entry {item!r} must be a single license, not AND/OR")
        keys.add(_key(term))
    return frozenset(keys)


@dataclass(frozen=True, init=False)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each entry is one license, optionally with ``+`` or ``WITH``.  Any list may
    be empty; an entirely empty policy denies everything.  Raises ``TypeError``
    for wrong types, :class:`SPDXExpressionError` for malformed or empty
    entries and ``ValueError`` for ``AND``/``OR`` entries.
    """

    allow: frozenset[_Key]
    deny: frozenset[_Key]
    review: frozenset[_Key]

    def __init__(
        self,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allow", _policy_keys(allow, "allow"))
        object.__setattr__(self, "deny", _policy_keys(deny, "deny"))
        object.__setattr__(self, "review", _policy_keys(review, "review"))


def _judge_term(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    exact = _key(term)
    for decision, keys, label in (
        ("deny", policy.deny, "denylist"),
        ("review", policy.review, "copyleft-review list"),
        ("allow", policy.allow, "allowlist"),
    ):
        if exact in keys:
            return decision, (f"{term}: listed in {label}",)
    license_id, or_later, exception = exact
    broader = {(license_id, False, exception), (license_id, or_later, None)}
    broader.add((license_id, False, None))
    broader.discard(exact)
    if broader & policy.deny:
        return "deny", (f"{term}: base license is in denylist",)
    if broader & (policy.review | policy.allow):
        return "review", (f"{term}: only the base license is listed",)
    return "deny", (f"{term}: not listed in policy",)


def _judge(node: Expression, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, LicenseTerm):
        return _judge_term(node, policy)
    results = [_judge(item, policy) for item in node.operands]
    if isinstance(node, OrExpression):
        return min(results, key=lambda result: DECISIONS.index(result[0]))
    worst = max((result[0] for result in results), key=DECISIONS.index)
    reasons = [reason for decision, found in results if decision == worst for reason in found]
    return worst, tuple(dict.fromkeys(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return the :data:`DECISIONS` entry for ``expression`` under ``policy``.

    Raises ``TypeError`` for wrong argument types and
    :class:`SPDXExpressionError` for an empty or malformed expression.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _judge(parse_expression(expression), policy)[0]


def _check_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError("component name must be a string")
    if not name or name != name.strip() or not name.isprintable():
        raise ValueError(
            f"component name {name!r} must be non-empty printable text "
            "without surrounding whitespace"
        )


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component and the reasons behind it.

    Raises ``TypeError`` for wrong types, ``ValueError`` for a bad name, an
    unknown decision or empty reasons, and :class:`SPDXExpressionError` for a
    malformed license.
    """

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_name(self.name)
        parse_expression(self.license)
        if not isinstance(self.decision, str):
            raise TypeError("decision must be a string")
        if self.decision not in DECISIONS:
            raise ValueError(f"unknown decision {self.decision!r}")
        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) for reason in self.reasons
        ):
            raise TypeError("reasons must be a tuple of strings")
        if not self.reasons or not all(self.reasons):
            raise ValueError("reasons must be non-empty")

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
    """Per-component decisions, sorted by name then license.

    ``components`` may be empty (a repository without dependencies).  Raises
    ``TypeError`` if it is not a tuple of :class:`ComponentDecision`.
    """

    components: tuple[ComponentDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.components, tuple) or not all(
            isinstance(item, ComponentDecision) for item in self.components
        ):
            raise TypeError("components must be a tuple of ComponentDecision")

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (``review`` fails)."""
        return all(item.decision == "allow" for item in self.components)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict with decision counts."""
        counts = {decision: 0 for decision in DECISIONS}
        for item in self.components:
            counts[item.decision] += 1
        return {
            "passed": self.passed,
            "counts": counts,
            "components": [item.to_dict() for item in self.components],
        }


def evaluate_inventory(
    components: Mapping[str, str] | Iterable[tuple[str, str]], policy: LicensePolicy
) -> GateReport:
    """Judge every component of an inventory against ``policy``.

    ``components`` maps names to license expressions, or is an iterable of
    ``(name, license)`` tuples or lists; names may repeat there (for example
    several versions).  An empty inventory is accepted and passes.

    Raises ``TypeError`` for wrong types, ``ValueError`` for a bad name or a
    pair of the wrong length, and :class:`SPDXExpressionError`, naming the
    component, for an empty or malformed license.  No partial report is
    returned.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if isinstance(components, Mapping):
        items: list[object] = list(components.items())
    elif isinstance(components, (str, bytes, bytearray)) or not isinstance(components, Iterable):
        raise TypeError("components must be a mapping or an iterable of pairs")
    else:
        items = list(components)

    results: list[ComponentDecision] = []
    for item in items:
        if not isinstance(item, (tuple, list)):
            raise TypeError("each component must be a (name, license) pair")
        if len(item) != 2:
            raise ValueError("each component must be a (name, license) pair")
        name, license_text = item
        _check_name(name)
        if not isinstance(license_text, str):
            raise TypeError(f"{name}: license must be a string")
        try:
            node = parse_expression(license_text)
        except SPDXExpressionError as error:
            raise SPDXExpressionError(f"{name}: {error}") from error
        decision, reasons = _judge(node, policy)
        results.append(ComponentDecision(name, license_text, decision, reasons))
    results.sort(key=lambda result: (result.name, result.license))
    return GateReport(tuple(results))
