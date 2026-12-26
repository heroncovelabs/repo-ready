"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` applies a
:class:`LicensePolicy` to one expression and :func:`evaluate_components`
applies it to a component inventory.

Grammar, from loosest to tightest binding::

    or-expr  = and-expr *( "OR" and-expr )
    and-expr = primary *( "AND" primary )
    primary  = "(" or-expr ")" / license [ "WITH" exception ]
    license  = idstring [ "+" ] / [ "DocumentRef-" idstring ":" ] "LicenseRef-" idstring
    exception = idstring / [ "DocumentRef-" idstring ":" ] "AdditionRef-" idstring
    idstring = 1*( ASCII letter / digit / "-" / "." )

Operators are written all upper case or all lower case and need whitespace
(space, tab, CR or LF) on both sides.

Policy decisions for one license, first match wins:

1. ``deny``: the denylist names the license (with or without an exception) or
   the exact license/exception combination;
2. ``review``: the copyleft-review list names the exact combination;
3. ``allow``: the allowlist names the exact combination;
4. ``review``: the copyleft-review list names the license without exception;
5. ``deny``: anything else (fail closed).

``AND`` takes the most restrictive operand and ``OR`` the least restrictive.
Identifiers match case-insensitively.  Deny and review entries match a license
with or without ``+``.  An allow entry ``X+`` allows ``X`` and ``X+``; an allow
entry ``X`` does not allow ``X+``.

Deliberate limits:

- Identifiers are checked for syntax only, not against the SPDX license list.
  An unlisted identifier is therefore denied by the policy.
- ``+`` is not treated as an alias of an ``-or-later`` identifier.
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected.
- Expressions hold at most :data:`MAX_EXPRESSION_LENGTH` characters and nest
  parentheses at most :data:`MAX_NESTING_DEPTH` levels deep.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "AndExpression",
    "Component",
    "ComponentDecision",
    "ExpressionResult",
    "GateReport",
    "LicenseExpressionError",
    "LicenseId",
    "LicensePolicy",
    "OrExpression",
    "PolicyError",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_TOKEN = re.compile(r"[()]|[^() \t\r\n]+")
_SPACE = " \t\r\n"
_IDSTRING = r"[A-Za-z0-9.\-]+"
_PLAIN_LICENSE = re.compile(rf"{_IDSTRING}\+?")
_PLAIN_EXCEPTION = re.compile(_IDSTRING)
_LICENSE_REF = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?LicenseRef-{_IDSTRING}")
_ADDITION_REF = re.compile(rf"(?:DocumentRef-{_IDSTRING}:)?AdditionRef-{_IDSTRING}")
_REF_PREFIXES = ("licenseref-", "documentref-", "additionref-")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


class PolicyError(ValueError):
    """A license policy is empty where it must not be or has a bad entry."""


def _is_plain(word: str, pattern: re.Pattern[str]) -> bool:
    lowered = word.lower()
    return (
        pattern.fullmatch(word) is not None
        and lowered.rstrip("+") not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


def _is_license(word: str) -> bool:
    return _LICENSE_REF.fullmatch(word) is not None or _is_plain(word, _PLAIN_LICENSE)


def _is_exception(word: str) -> bool:
    return _ADDITION_REF.fullmatch(word) is not None or _is_plain(word, _PLAIN_EXCEPTION)


@dataclass(frozen=True)
class LicenseId:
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
        if self.license_id.endswith("+") or not _is_license(self.license_id):
            raise LicenseExpressionError(f"invalid license identifier: {self.license_id!r}")
        if self.or_later and _LICENSE_REF.fullmatch(self.license_id):
            raise LicenseExpressionError("'+' cannot follow a LicenseRef")
        if self.exception is not None and not _is_exception(self.exception):
            raise LicenseExpressionError(f"invalid exception identifier: {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


def _check_operands(operands: object) -> None:
    if not isinstance(operands, tuple) or not all(
        isinstance(item, (LicenseId, AndExpression, OrExpression)) for item in operands
    ):
        raise TypeError("operands must be a tuple of expression nodes")
    if len(operands) < 2:
        raise LicenseExpressionError("a compound expression needs at least two operands")


@dataclass(frozen=True)
class AndExpression:
    """All ``operands`` apply.  Needs a tuple of at least two nodes."""

    operands: tuple[LicenseId | AndExpression | OrExpression, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)


@dataclass(frozen=True)
class OrExpression:
    """Any one of ``operands`` applies.  Needs a tuple of at least two nodes."""

    operands: tuple[LicenseId | AndExpression | OrExpression, ...]

    def __post_init__(self) -> None:
        _check_operands(self.operands)


Expression = LicenseId | AndExpression | OrExpression


class _Parser:
    """Recursive-descent parser over the tokens of one expression."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = list(_TOKEN.finditer(text))
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index].group() if self.index < len(self.tokens) else None

    def take(self) -> str:
        word = self.peek()
        if word is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.index += 1
        return word

    def operator(self, name: str) -> bool:
        """Consume the operator ``name`` if it is next."""
        if self.peek() not in (name, name.lower()):
            return False
        start, end = self.tokens[self.index].span()
        spaced = (
            start > 0
            and self.text[start - 1] in _SPACE
            and end < len(self.text)
            and self.text[end] in _SPACE
        )
        if not spaced:
            raise LicenseExpressionError(f"operator {name} needs whitespace on both sides")
        self.index += 1
        return True

    def parse_or(self, depth: int) -> Expression:
        operands = [self.parse_and(depth)]
        while self.operator("OR"):
            operands.append(self.parse_and(depth))
        return operands[0] if len(operands) == 1 else OrExpression(tuple(operands))

    def parse_and(self, depth: int) -> Expression:
        operands = [self.parse_primary(depth)]
        while self.operator("AND"):
            operands.append(self.parse_primary(depth))
        return operands[0] if len(operands) == 1 else AndExpression(tuple(operands))

    def parse_primary(self, depth: int) -> Expression:
        word = self.take()
        if word == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise LicenseExpressionError(f"parentheses nest deeper than {MAX_NESTING_DEPTH}")
            node = self.parse_or(depth + 1)
            if self.peek() != ")":
                raise LicenseExpressionError(self.unexpected("expected ')'"))
            self.index += 1
            return node
        if not _is_license(word):
            raise LicenseExpressionError(f"expected a license, found {word!r}")
        or_later = word.endswith("+")
        license_id = word[:-1] if or_later else word
        exception = None
        if self.operator("WITH"):
            exception = self.take()
            if not _is_exception(exception):
                raise LicenseExpressionError(f"expected an exception, found {exception!r}")
        return LicenseId(license_id, or_later, exception)

    def unexpected(self, context: str) -> str:
        word = self.peek()
        if word is None:
            return f"{context}, found end of expression"
        if word in ("(", ")"):
            return f"{context}, found {word!r}"
        return f"{context}, found unknown or misplaced operator {word!r}"


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into a tree of nodes.

    Raises ``TypeError`` when ``expression`` is not a string and
    :class:`LicenseExpressionError` when it is empty, too long, too deeply
    nested or malformed.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    parser = _Parser(expression)
    if not parser.tokens:
        raise LicenseExpressionError("expression is empty")
    node = parser.parse_or(0)
    if parser.peek() is not None:
        raise LicenseExpressionError(parser.unexpected("expected AND, OR or end"))
    return node


def _entries(values: object, field: str) -> tuple[str, ...]:
    """Validate one policy list and return its sorted, unique entries."""
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise TypeError(f"{field} must be a list, tuple or set of strings")
    if not all(isinstance(value, str) for value in values):
        raise TypeError(f"{field} entries must be strings")
    result: set[str] = set()
    for value in values:
        try:
            node = parse_expression(value)
        except LicenseExpressionError as error:
            raise PolicyError(f"{field}: invalid entry {value!r}: {error}") from error
        if not isinstance(node, LicenseId):
            raise PolicyError(f"{field}: entry {value!r} must be a single license")
        result.add(str(node))
    return tuple(sorted(result))


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list.

    Each entry is one license, optionally with ``+`` or ``WITH`` exception.
    ``allow`` must not be empty; ``deny`` and ``copyleft_review`` may be.
    Entries are stored sorted and unique.  Raises ``TypeError`` for wrong
    types and :class:`PolicyError` for an empty allowlist or a bad entry.
    """

    allow: tuple[str, ...]
    deny: tuple[str, ...] = ()
    copyleft_review: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, field, _entries(getattr(self, field), field))
        if not self.allow:
            raise PolicyError("allow must not be empty")


def _check_outcome(decision: object, reasons: object) -> None:
    if not isinstance(decision, str):
        raise TypeError("decision must be a string")
    if decision not in DECISIONS:
        raise ValueError(f"unknown decision: {decision!r}")
    if not isinstance(reasons, tuple) or not all(isinstance(item, str) for item in reasons):
        raise TypeError("reasons must be a tuple of strings")
    if not reasons or not all(item.strip() for item in reasons):
        raise ValueError("reasons must be non-empty strings")


@dataclass(frozen=True)
class ExpressionResult:
    """A decision from :data:`DECISIONS` and the reasons that determined it."""

    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_outcome(self.decision, self.reasons)


def _key(node: LicenseId) -> tuple[str, bool, str | None]:
    exception = None if node.exception is None else node.exception.lower()
    return node.license_id.lower(), node.or_later, exception


def _decide(node: LicenseId, policy: LicensePolicy) -> ExpressionResult:
    name, or_later, exception = _key(node)

    def keys(entries: tuple[str, ...]) -> set[tuple[str, bool, str | None]]:
        return {_key(parse_expression(entry)) for entry in entries}  # type: ignore[arg-type]

    # Deny and review ignore "+"; allow "X+" also covers "X".
    denied = {(item[0], item[2]) for item in keys(policy.deny)}
    review = {(item[0], item[2]) for item in keys(policy.copyleft_review)}
    allowed = keys(policy.allow)

    if (name, None) in denied or (name, exception) in denied:
        return ExpressionResult("deny", (f"{node}: on the denylist",))
    if (name, exception) not in review:
        if (name, or_later, exception) in allowed or (name, True, exception) in allowed:
            return ExpressionResult("allow", (f"{node}: on the allowlist",))
        if (name, None) not in review:
            return ExpressionResult("deny", (f"{node}: not on the allowlist",))
    return ExpressionResult("review", (f"{node}: requires copyleft review",))


def _combine(node: Expression, policy: LicensePolicy) -> ExpressionResult:
    if isinstance(node, LicenseId):
        return _decide(node, policy)
    results = [_combine(operand, policy) for operand in node.operands]
    pick = max if isinstance(node, AndExpression) else min
    decision = pick((result.decision for result in results), key=DECISIONS.index)
    reasons = dict.fromkeys(
        reason for result in results if result.decision == decision for reason in result.reasons
    )
    return ExpressionResult(decision, tuple(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionResult:
    """Evaluate one SPDX expression against ``policy``.

    Raises ``TypeError`` for wrong argument types and
    :class:`LicenseExpressionError` for an empty or malformed expression.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _combine(parse_expression(expression), policy)


def _check_text(value: object, field: str, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value and allow_empty:
        return
    if not value or value != value.strip() or not value.isprintable():
        raise ValueError(
            f"{field} must be printable text without surrounding whitespace: {value!r}"
        )


@dataclass(frozen=True)
class Component:
    """One inventory component.

    ``version`` may be empty when it is unknown.  Raises ``TypeError`` for
    wrong types, ``ValueError`` for a malformed name or version and
    :class:`LicenseExpressionError` for a missing or malformed license.
    """

    name: str
    license: str
    version: str = ""

    def __post_init__(self) -> None:
        _check_text(self.name, "name")
        _check_text(self.version, "version", allow_empty=True)
        if not isinstance(self.license, str):
            raise TypeError(f"{self.name}: license must be a string")
        try:
            parse_expression(self.license)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{self.name}: {error}") from error


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component, with its reasons."""

    component: Component
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.component, Component):
            raise TypeError("component must be a Component")
        _check_outcome(self.decision, self.reasons)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.component.name,
            "version": self.component.version,
            "license": self.component.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions in inventory order.

    ``decisions`` must be a non-empty tuple of :class:`ComponentDecision`.
    """

    decisions: tuple[ComponentDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.decisions, tuple) or not all(
            isinstance(item, ComponentDecision) for item in self.decisions
        ):
            raise TypeError("decisions must be a tuple of ComponentDecision")
        if not self.decisions:
            raise ValueError("decisions must not be empty")

    @property
    def decision(self) -> str:
        """The most restrictive component decision."""
        return max((item.decision for item in self.decisions), key=DECISIONS.index)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed; review does not pass."""
        return self.decision == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision,
            "components": [item.to_dict() for item in self.decisions],
        }


def evaluate_components(components: Iterable[Component], policy: LicensePolicy) -> GateReport:
    """Evaluate a list or tuple of components against ``policy``.

    An empty inventory is rejected so that the gate cannot pass without
    checking anything.  Raises ``TypeError`` for wrong types and ``ValueError``
    for an empty inventory or a repeated ``(name, version)`` pair.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of Component")
    if not all(isinstance(item, Component) for item in components):
        raise TypeError("every component must be a Component")
    if not components:
        raise ValueError("components must not be empty")
    seen: set[tuple[str, str]] = set()
    decisions: list[ComponentDecision] = []
    for component in components:
        identity = (component.name, component.version)
        if identity in seen:
            raise ValueError(f"duplicate component: {component.name!r} {component.version!r}")
        seen.add(identity)
        result = evaluate_expression(component.license, policy)
        decisions.append(ComponentDecision(component, result.decision, result.reasons))
    return GateReport(tuple(decisions))
