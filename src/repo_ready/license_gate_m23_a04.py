"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` decides one
expression against a :class:`Policy` and :func:`evaluate_inventory` decides
every :class:`Component` of an inventory.

Grammar, from the loosest to the tightest binding::

    or     = and *("OR" and)
    and    = with *("AND" with)
    with   = "(" or ")" / simple ["WITH" exception]
    simple = license-id ["+"] / ["DocumentRef-" id ":"] "LicenseRef-" id
    exception = exception-id / ["DocumentRef-" id ":"] "AdditionRef-" id

Operators are all upper case or all lower case and need white space (space,
tab, CR or LF) on both sides.

Decisions are ``allow``, ``review`` and ``deny``.  ``AND`` takes the strictest
operand and ``OR`` the most lenient one.  For one license the policy entry that
spells it exactly (including ``+`` and ``WITH``) wins, with ``deny`` over
``review`` over ``allow`` if several lists hold it.  Without an exact entry, a
broader ``deny`` or ``review`` entry (without the ``+`` and/or the exception)
still applies, but a broader ``allow`` entry never does.  A license that no
entry covers is denied.

Deliberate limits:

- identifiers are checked for syntax only, not against the SPDX license list;
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected;
- ``+`` is not expanded to later versions, and ``GPL-2.0+`` and
  ``GPL-2.0-or-later`` are different identifiers;
- license and exception identifiers match case-insensitively, user-defined
  references (``LicenseRef-``, ``AdditionRef-``) match case-sensitively;
- expressions are at most :data:`MAX_EXPRESSION_LENGTH` characters long with at
  most :data:`MAX_NESTING_DEPTH` nested parentheses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NESTING_DEPTH",
    "Component",
    "ComponentDecision",
    "Compound",
    "Evaluation",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "Policy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_TOKEN = re.compile(r"(?P<space>[ \t\r\n]+)|(?P<token>[()]|[A-Za-z0-9.:+-]+)")
_ID = re.compile(r"[A-Za-z0-9.-]+")
_REFERENCE = re.compile(
    r"(?:DocumentRef-[A-Za-z0-9.-]+:)?(?P<kind>LicenseRef|AdditionRef)-[A-Za-z0-9.-]+"
)
_KEYWORDS = frozenset({"AND", "OR", "WITH"})
_NOT_LICENSES = frozenset({"NONE", "NOASSERTION"})
_REFERENCE_PREFIXES = ("documentref-", "licenseref-", "additionref-")


class LicenseExpressionError(ValueError):
    """A malformed license expression or an unknown operator.

    Attributes:
        position: Zero-based character offset of the problem, or None.
    """

    def __init__(self, message: str, position: int | None = None) -> None:
        if not isinstance(message, str):
            raise TypeError("message must be a string")
        if not message.strip():
            raise ValueError("message must not be blank")
        if position is not None and (isinstance(position, bool) or not isinstance(position, int)):
            raise TypeError("position must be an int or None")
        if position is not None and position < 0:
            raise ValueError("position must not be negative")
        super().__init__(message if position is None else f"{message} (at position {position})")
        self.position = position


def _is_identifier(text: str, reference_kind: str) -> bool:
    """Tell whether ``text`` is a plain identifier or a ``reference_kind`` reference."""
    if text.upper() in _KEYWORDS | _NOT_LICENSES:
        return False
    reference = _REFERENCE.fullmatch(text)
    if reference is not None:
        return reference["kind"] == reference_kind
    return _ID.fullmatch(text) is not None and not text.lower().startswith(_REFERENCE_PREFIXES)


@dataclass(frozen=True)
class License:
    """One license, optionally "or later" and optionally with an exception.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for invalid identifiers or ``or_later`` on a license reference.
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
        if not _is_identifier(self.license_id, "LicenseRef"):
            raise LicenseExpressionError(f"invalid license identifier {self.license_id!r}")
        if self.or_later and _REFERENCE.fullmatch(self.license_id):
            raise LicenseExpressionError("'+' is not allowed on a license reference")
        if self.exception is not None and not _is_identifier(self.exception, "AdditionRef"):
            raise LicenseExpressionError(f"invalid exception identifier {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """Two or more expressions joined by ``AND`` or ``OR``.

    Raises ``TypeError`` for wrong types and ``ValueError`` for another
    operator or fewer than two operands.
    """

    operator: str
    operands: tuple[License | Compound, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")
        if not isinstance(self.operands, tuple) or not all(
            isinstance(operand, (License, Compound)) for operand in self.operands
        ):
            raise TypeError("operands must be a tuple of License or Compound")
        if self.operator not in ("AND", "OR"):
            raise ValueError(f"operator must be 'AND' or 'OR', not {self.operator!r}")
        if len(self.operands) < 2:
            raise ValueError("a compound expression needs at least two operands")

    def __str__(self) -> str:
        parts = []
        for operand in self.operands:
            wrap = self.operator == "AND" and isinstance(operand, Compound)
            parts.append(f"({operand})" if wrap else str(operand))
        return f" {self.operator} ".join(parts)


@dataclass(frozen=True)
class _Token:
    text: str
    position: int
    spaced: bool  # no other token touches it


def _tokenize(expression: str) -> list[_Token]:
    matches: list[re.Match[str]] = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"unexpected character {expression[position]!r}", position
            )
        matches.append(match)
        position = match.end()
    tokens = []
    for index, match in enumerate(matches):
        if match["token"] is None:
            continue
        # The ends of the text count as space, so that a trailing operator is
        # reported as a missing operand rather than as missing white space.
        neighbours = matches[max(index - 1, 0) : index] + matches[index + 1 : index + 2]
        spaced = all(neighbour["space"] is not None for neighbour in neighbours)
        tokens.append(_Token(match["token"], match.start(), spaced))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token], end: int) -> None:
        self._tokens = tokens
        self._end = end
        self._index = 0
        self._depth = 0

    def parse(self) -> License | Compound:
        node = self._or()
        token = self._peek()
        if token is not None:
            raise LicenseExpressionError(
                f"unknown operator or unexpected token {token.text!r}", token.position
            )
        return node

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}", self._end)
        self._index += 1
        return token

    def _accept(self, operator: str) -> bool:
        token = self._peek()
        if token is None or token.text not in (operator, operator.lower()):
            return False
        if not token.spaced:
            raise LicenseExpressionError(
                f"operator {token.text!r} needs white space on both sides", token.position
            )
        self._index += 1
        return True

    def _or(self) -> License | Compound:
        operands = [self._and()]
        while self._accept("OR"):
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else Compound("OR", tuple(operands))

    def _and(self) -> License | Compound:
        operands = [self._with()]
        while self._accept("AND"):
            operands.append(self._with())
        return operands[0] if len(operands) == 1 else Compound("AND", tuple(operands))

    def _with(self) -> License | Compound:
        token = self._next("a license or '('")
        if token.text == "(":
            self._depth += 1
            if self._depth > MAX_NESTING_DEPTH:
                raise LicenseExpressionError("parentheses nested too deeply", token.position)
            node = self._or()
            closing = self._next("')'")
            if closing.text != ")":
                raise LicenseExpressionError(f"expected ')', got {closing.text!r}", closing.position)
            self._depth -= 1
            return node
        or_later = token.text.endswith("+")
        license_id = token.text[:-1] if or_later else token.text
        exception = None
        exception_position = token.position
        if self._accept("WITH"):
            exception_token = self._next("an exception identifier")
            exception = exception_token.text
            exception_position = exception_token.position
        try:
            return License(license_id, or_later, exception)
        except LicenseExpressionError as error:
            bad_license = not _is_identifier(license_id, "LicenseRef")
            position = token.position if bad_license else exception_position
            raise LicenseExpressionError(str(error), position) from None


def parse_expression(expression: str) -> License | Compound:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` if ``expression`` is not a string and
    :class:`LicenseExpressionError` if it is empty, too long, nested too
    deeply or malformed.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    tokens = _tokenize(expression)
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    return _Parser(tokens, len(expression)).parse()


def _key(identifier: str) -> str:
    return identifier if _REFERENCE.fullmatch(identifier) else identifier.lower()


def _license_key(node: License) -> tuple[str, bool, str | None]:
    exception = None if node.exception is None else _key(node.exception)
    return _key(node.license_id), node.or_later, exception


@dataclass(frozen=True)
class Policy:
    """Allowlist, denylist and copyleft-review list.

    Each list is a list, tuple, set or frozenset of single licenses such as
    ``"MIT"``, ``"GPL-2.0+"`` or ``"GPL-2.0-only WITH Classpath-exception-2.0"``
    and is stored as a frozenset.  Any one or two lists may be empty, but not
    all three.  Raises ``TypeError`` for wrong types,
    :class:`LicenseExpressionError` for malformed entries and ``ValueError``
    for compound entries or a wholly empty policy.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        keys = {}
        for name in ("allow", "deny", "copyleft_review"):
            entries = getattr(self, name)
            if not isinstance(entries, (list, tuple, set, frozenset)):
                raise TypeError(f"{name} must be a list, tuple or set of strings")
            if not all(isinstance(entry, str) for entry in entries):
                raise TypeError(f"{name} entries must be strings")
            parsed = set()
            for entry in sorted(entries):
                node = parse_expression(entry)
                if not isinstance(node, License):
                    raise ValueError(f"{name} entry {entry!r} must be a single license")
                parsed.add(_license_key(node))
            object.__setattr__(self, name, frozenset(entries))
            keys[name] = frozenset(parsed)
        if not any(keys.values()):
            raise ValueError("policy must list at least one license")
        object.__setattr__(self, "_keys", keys)

    def _decide(self, node: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license."""
        keys: dict[str, frozenset[tuple[str, bool, str | None]]] = getattr(self, "_keys")
        lists = (
            ("deny", "deny", "denylist"),
            ("review", "copyleft_review", "copyleft-review list"),
            ("allow", "allow", "allowlist"),
        )
        license_id, or_later, exception = exact = _license_key(node)
        for decision, name, label in lists:
            if exact in keys[name]:
                return decision, f"{node}: on the {label}"
        broader = {
            (license_id, or_later, None),
            (license_id, False, exception),
            (license_id, False, None),
        }
        for decision, name, label in lists[:2]:
            if broader & keys[name]:
                return decision, f"{node}: covered by a broader entry on the {label}"
        return "deny", f"{node}: not covered by the policy"


@dataclass(frozen=True)
class Evaluation:
    """The decision on an expression and the licenses that determined it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate(node: License | Compound, policy: Policy) -> Evaluation:
    if isinstance(node, License):
        decision, reason = policy._decide(node)
        return Evaluation(decision, (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    pick = max if node.operator == "AND" else min
    decision = pick((result.decision for result in results), key=_RANK.__getitem__)
    deciding = [result for result in results if result.decision == decision]
    # One lenient OR branch is enough; a denied OR needs every branch explained.
    if node.operator == "OR" and decision != "deny":
        deciding = deciding[:1]
    reasons = dict.fromkeys(reason for result in deciding for reason in result.reasons)
    return Evaluation(decision, tuple(reasons))


def evaluate_expression(expression: str, policy: Policy) -> Evaluation:
    """Decide one SPDX expression against ``policy``.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for an empty or malformed expression.
    """
    if not isinstance(policy, Policy):
        raise TypeError("policy must be a Policy")
    return _evaluate(parse_expression(expression), policy)


def _check_text(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip() or not value.isprintable():
        raise ValueError(f"{field} must be non-blank printable text")


@dataclass(frozen=True)
class Component:
    """A dependency with its SPDX license expression and optional version.

    Raises ``TypeError`` for wrong types, ``ValueError`` for a blank or
    unprintable name or version and :class:`LicenseExpressionError` for an
    empty or malformed license.
    """

    name: str
    license: str
    version: str | None = None

    def __post_init__(self) -> None:
        _check_text(self.name, "name")
        if self.version is not None:
            _check_text(self.version, "version")
        if not isinstance(self.license, str):
            raise TypeError(f"component {self.name!r}: license must be a string")
        try:
            parse_expression(self.license)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(
                f"component {self.name!r}: {error}", error.position
            ) from None


@dataclass(frozen=True)
class ComponentDecision:
    """The decision on one component."""

    name: str
    version: str | None
    license: str
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions in inventory order."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The strictest component decision."""
        return max((item.decision for item in self.components), key=_RANK.__getitem__)

    @property
    def passed(self) -> bool:
        """True only if every component is allowed; ``review`` does not pass."""
        return self.decision == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision,
            "components": [item.to_dict() for item in self.components],
        }


def evaluate_inventory(
    components: list[Component] | tuple[Component, ...], policy: Policy
) -> GateReport:
    """Decide every component of a non-empty inventory against ``policy``.

    An empty inventory is rejected so that a failed collection step cannot pass
    the gate.  Raises ``TypeError`` for wrong types and ``ValueError`` for an
    empty inventory.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of Component")
    if not all(isinstance(component, Component) for component in components):
        raise TypeError("every component must be a Component")
    if not isinstance(policy, Policy):
        raise TypeError("policy must be a Policy")
    if not components:
        raise ValueError("components must not be empty")
    decisions = []
    for component in components:
        result = evaluate_expression(component.license, policy)
        decisions.append(
            ComponentDecision(
                component.name,
                component.version,
                component.license,
                result.decision,
                result.reasons,
            )
        )
    return GateReport(tuple(decisions))
