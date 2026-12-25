"""Evaluate SPDX license expressions and gate dependency licenses by policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar (``AND`` binds tighter than ``OR``)::

    expression := and-expr ("OR" and-expr)*
    and-expr   := primary ("AND" primary)*
    primary    := "(" expression ")" | license ["WITH" addition]
    license    := idstring ["+"] | ["DocumentRef-" idstring ":"] "LicenseRef-" idstring
    addition   := idstring | ["DocumentRef-" idstring ":"] "AdditionRef-" idstring

where ``idstring`` is one or more of ``A-Z a-z 0-9 . -``.  Operators are all
upper case or all lower case, and need whitespace on both sides.  Anything else
raises :class:`LicenseExpressionError`.

Policy decisions are ``allow``, ``review`` or ``deny``.  ``AND`` takes the most
restrictive operand and ``OR`` the least restrictive one.  For one license term,
the first matching rule wins:

1. the term, or a generalisation of it, is denylisted: ``deny``;
2. the exact term is in the copyleft-review list: ``review``;
3. the exact term is allowlisted: ``allow``;
4. a generalisation of the term is in the copyleft-review list: ``review``;
5. otherwise: ``deny``.

A generalisation drops the ``+``, the ``WITH`` addition, or both.  Restrictions
are therefore broad and permissions exact: allowing ``MIT`` allows neither
``MIT+`` nor ``MIT WITH X``.  Identifiers match case-insensitively, except that
allowlisting a ``LicenseRef-``/``AdditionRef-`` name is case-sensitive.

Deliberate limits:

- identifiers are not checked against the SPDX license or exception lists, and
  deprecated aliases (``GPL-2.0+`` and ``GPL-2.0-or-later``) are not unified;
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected;
- sizes are bounded by :data:`MAX_EXPRESSION_LENGTH`, :data:`MAX_DEPTH`,
  :data:`MAX_NAME_LENGTH`, :data:`MAX_COMPONENTS` and
  :data:`MAX_POLICY_ENTRIES`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "MAX_COMPONENTS",
    "MAX_DEPTH",
    "MAX_EXPRESSION_LENGTH",
    "MAX_NAME_LENGTH",
    "MAX_POLICY_ENTRIES",
    "Component",
    "ComponentDecision",
    "CompoundExpression",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "format_expression",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

MAX_EXPRESSION_LENGTH = 4096
MAX_DEPTH = 64  # nested parentheses
MAX_NAME_LENGTH = 256  # component names and versions
MAX_COMPONENTS = 10_000
MAX_POLICY_ENTRIES = 1000  # per policy list

# Tallest tree the parser can build: two levels per parenthesis level plus the leaf.
_MAX_HEIGHT = 2 * (MAX_DEPTH + 1) + 1

_ID = r"[A-Za-z0-9.\-]+"
_PLAIN_ID = re.compile(_ID)
_LICENSE_REF = re.compile(rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}")
_ADDITION_REF = re.compile(rf"(?:DocumentRef-{_ID}:)?AdditionRef-{_ID}")
_TOKEN = re.compile(r"(?P<space>[ \t\r\n]+)|[()]|[^ \t\r\n()]+")
_REF_PREFIXES = ("licenseref-", "additionref-", "documentref-")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


def _check_identifier(identifier: str, ref_pattern: re.Pattern[str]) -> None:
    """Accept a plain idstring or a reference matching ``ref_pattern``."""
    if ref_pattern.fullmatch(identifier):
        return
    lowered = identifier.lower()
    if (
        not _PLAIN_ID.fullmatch(identifier)
        or lowered in _RESERVED
        or lowered.startswith(_REF_PREFIXES)
    ):
        raise LicenseExpressionError(f"invalid identifier: {identifier!r}")


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" and with an exception/addition.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for invalid identifiers, ``+`` on a reference or an over-long term.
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
        if len(str(self)) > MAX_EXPRESSION_LENGTH:
            raise LicenseExpressionError("license term is too long")
        _check_identifier(self.license_id, _LICENSE_REF)
        if self.or_later and _LICENSE_REF.fullmatch(self.license_id):
            raise LicenseExpressionError(f"'+' is not allowed on {self.license_id!r}")
        if self.exception is not None:
            _check_identifier(self.exception, _ADDITION_REF)

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class CompoundExpression:
    """``AND`` or ``OR`` over two or more operands.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for another operator, fewer than two operands or a tree that is too deep.
    """

    operator: str
    operands: tuple[LicenseTerm | CompoundExpression, ...]
    height: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")
        if self.operator not in ("AND", "OR"):
            raise LicenseExpressionError(f"unknown operator: {self.operator!r}")
        if not isinstance(self.operands, tuple) or not all(
            isinstance(node, (LicenseTerm, CompoundExpression)) for node in self.operands
        ):
            raise TypeError("operands must be a tuple of expression nodes")
        if len(self.operands) < 2:
            raise LicenseExpressionError("a compound expression needs two or more operands")
        height = 1 + max(
            node.height if isinstance(node, CompoundExpression) else 1 for node in self.operands
        )
        if height > _MAX_HEIGHT:
            raise LicenseExpressionError("expression is nested too deeply")
        object.__setattr__(self, "height", height)


class _Parser:
    """Recursive-descent parser over ``(text, preceded by whitespace)`` tokens."""

    def __init__(self, expression: str) -> None:
        self.tokens: list[tuple[str, bool]] = []
        spaced = False
        for match in _TOKEN.finditer(expression):
            if match.group("space") is not None:
                spaced = True
            else:
                self.tokens.append((match.group(), spaced))
                spaced = False
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index][0] if self.index < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.index += 1
        return token

    def operator(self, name: str) -> bool:
        """Consume operator ``name`` if it is next."""
        token = self.peek()
        if token not in (name, name.lower()):
            return False
        following = self.tokens[self.index + 1 : self.index + 2]
        if not self.tokens[self.index][1] or (following and not following[0][1]):
            raise LicenseExpressionError(f"operator {token!r} needs surrounding whitespace")
        self.index += 1
        return True

    def expression(self, depth: int) -> LicenseTerm | CompoundExpression:
        operands = [self.conjunction(depth)]
        while self.operator("OR"):
            operands.append(self.conjunction(depth))
        return operands[0] if len(operands) == 1 else CompoundExpression("OR", tuple(operands))

    def conjunction(self, depth: int) -> LicenseTerm | CompoundExpression:
        operands = [self.primary(depth)]
        while self.operator("AND"):
            operands.append(self.primary(depth))
        return operands[0] if len(operands) == 1 else CompoundExpression("AND", tuple(operands))

    def primary(self, depth: int) -> LicenseTerm | CompoundExpression:
        token = self.take()
        if token == "(":
            if depth >= MAX_DEPTH:
                raise LicenseExpressionError("parentheses are nested too deeply")
            node = self.expression(depth + 1)
            if self.take() != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        exception = self.take() if self.operator("WITH") else None
        return LicenseTerm(license_id, or_later, exception)


def parse_expression(expression: str) -> LicenseTerm | CompoundExpression:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` when ``expression`` is not a string and
    :class:`LicenseExpressionError` when it is empty, longer than
    :data:`MAX_EXPRESSION_LENGTH` or malformed.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError("expression is too long")
    parser = _Parser(expression)
    if not parser.tokens:
        raise LicenseExpressionError("expression is empty")
    node = parser.expression(0)
    if parser.peek() is not None:
        raise LicenseExpressionError(f"unknown operator or unexpected token: {parser.peek()!r}")
    return node


def format_expression(node: LicenseTerm | CompoundExpression) -> str:
    """Return ``node`` as text, parenthesising ``OR`` inside ``AND``.

    Raises ``TypeError`` when ``node`` is not an expression node.
    """
    if isinstance(node, LicenseTerm):
        return str(node)
    if not isinstance(node, CompoundExpression):
        raise TypeError("node must be a LicenseTerm or CompoundExpression")
    parts = []
    for child in node.operands:
        text = format_expression(child)
        if node.operator == "AND" and isinstance(child, CompoundExpression) and child.operator == "OR":
            text = f"({text})"
        parts.append(text)
    return f" {node.operator} ".join(parts)


def _folded(term: LicenseTerm) -> tuple[str, bool, str | None]:
    """Case-insensitive key, used by the restrictive lists."""
    exception = None if term.exception is None else term.exception.lower()
    return term.license_id.lower(), term.or_later, exception


def _strict(term: LicenseTerm) -> tuple[str, bool, str | None]:
    """Allowlist key: reference names keep their case."""

    def key(identifier: str) -> str:
        return identifier if "Ref-" in identifier else identifier.lower()

    exception = None if term.exception is None else key(term.exception)
    return key(term.license_id), term.or_later, exception


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of single license terms.

    Each list is a list, tuple, set or frozenset of strings such as ``"MIT"``
    or ``"GPL-2.0-only WITH Classpath-exception-2.0"``.  Empty lists are
    accepted so that a policy can use only some of them; unlisted licenses are
    denied, so an empty policy denies everything.  Lists may overlap; the
    module rules decide.  They are stored as sorted tuples.

    Raises ``TypeError`` for wrong types, :class:`LicenseExpressionError` for a
    malformed entry and ``ValueError`` for a compound entry or too many entries.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    copyleft_review: tuple[str, ...] = ()
    _allow: frozenset = field(init=False, repr=False, compare=False)
    _deny: frozenset = field(init=False, repr=False, compare=False)
    _review: frozenset = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name, target, key in (
            ("allow", "_allow", _strict),
            ("deny", "_deny", _folded),
            ("copyleft_review", "_review", _folded),
        ):
            entries = getattr(self, name)
            if not isinstance(entries, (list, tuple, set, frozenset)):
                raise TypeError(f"{name} must be a list, tuple or set of strings")
            if len(entries) > MAX_POLICY_ENTRIES:
                raise ValueError(f"{name} has more than {MAX_POLICY_ENTRIES} entries")
            if not all(isinstance(entry, str) for entry in entries):
                raise TypeError(f"{name} entries must be strings")
            ordered = tuple(sorted(entries))
            terms = [parse_expression(entry) for entry in ordered]
            if not all(isinstance(term, LicenseTerm) for term in terms):
                raise ValueError(f"{name} entries must be single license terms")
            object.__setattr__(self, name, ordered)
            object.__setattr__(self, target, frozenset(key(term) for term in terms))


def _judge(term: LicenseTerm, policy: LicensePolicy) -> tuple[str, str]:
    """Return ``(decision, reason)`` for one term."""
    exact = _folded(term)
    license_id, or_later, exception = exact
    general = {
        (license_id, later, addition)
        for later in (or_later, False)
        for addition in (exception, None)
    }
    if general & policy._deny:
        return "deny", f"{term}: denylisted"
    if exact in policy._review:
        return "review", f"{term}: requires copyleft review"
    if _strict(term) in policy._allow:
        return "allow", f"{term}: allowlisted"
    if general & policy._review:
        return "review", f"{term}: requires copyleft review"
    return "deny", f"{term}: not in any policy list"


def _combine(
    node: LicenseTerm | CompoundExpression, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``node`` and the reasons that determine it."""
    if isinstance(node, LicenseTerm):
        decision, reason = _judge(node, policy)
        return decision, (reason,)
    results = [_combine(child, policy) for child in node.operands]
    pick = max if node.operator == "AND" else min
    decision = pick((result[0] for result in results), key=DECISIONS.index)
    deciding = [reasons for outcome, reasons in results if outcome == decision]
    if node.operator == "OR" and decision != "deny":
        deciding = deciding[:1]  # the first best alternative is the one chosen
    return decision, tuple(dict.fromkeys(reason for group in deciding for reason in group))


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for ``expression`` under ``policy``.

    Raises ``TypeError`` for wrong types and :class:`LicenseExpressionError`
    for an empty or malformed expression.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _combine(parse_expression(expression), policy)


def _check_text(label: str, value: object, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value and allow_empty:
        return
    if not value or len(value) > MAX_NAME_LENGTH or value != value.strip() or not value.isprintable():
        raise ValueError(
            f"{label} must be 1-{MAX_NAME_LENGTH} printable characters "
            "without surrounding whitespace"
        )


@dataclass(frozen=True)
class Component:
    """An inventory entry.  ``version`` may be ``""`` when it is not known.

    Raises ``TypeError`` for wrong types, ``ValueError`` for a bad name or
    version and :class:`LicenseExpressionError` for a missing or malformed
    license.
    """

    name: str
    license: str
    version: str = ""

    def __post_init__(self) -> None:
        _check_text("name", self.name)
        _check_text("version", self.version, allow_empty=True)
        try:
            parse_expression(self.license)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{self.name}: {error}") from error


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component.

    Raises ``TypeError`` for wrong types and ``ValueError`` for an unknown
    decision or empty reasons; component fields are checked as in
    :class:`Component`.
    """

    name: str
    version: str
    license: str
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        Component(self.name, self.license, self.version)
        if not isinstance(self.decision, str):
            raise TypeError("decision must be a string")
        if self.decision not in DECISIONS:
            raise ValueError(f"unknown decision: {self.decision!r}")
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
            "version": self.version,
            "license": self.license,
            "decision": self.decision,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions in inventory order.

    ``status`` is ``"fail"`` if anything is denied, else ``"review"`` if
    anything needs review, else ``"pass"``.  Raises ``TypeError`` for wrong
    types and ``ValueError`` for an empty tuple.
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
    def status(self) -> str:
        worst = max((item.decision for item in self.decisions), key=DECISIONS.index)
        return {"allow": "pass", "review": "review", "deny": "fail"}[worst]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.status == "pass"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "status": self.status,
            "passed": self.passed,
            "components": [item.to_dict() for item in self.decisions],
        }


def evaluate_inventory(
    components: list[Component] | tuple[Component, ...], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component against ``policy``.

    An empty inventory is rejected so that a failed collection cannot pass the
    gate.  Raises ``TypeError`` for wrong types and ``ValueError`` for an empty
    inventory or more than :data:`MAX_COMPONENTS` components.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of Component")
    if not components or len(components) > MAX_COMPONENTS:
        raise ValueError(f"components must hold 1-{MAX_COMPONENTS} entries")
    if not all(isinstance(component, Component) for component in components):
        raise TypeError("each component must be a Component")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    decisions = []
    for component in components:
        decision, reasons = evaluate_expression(component.license, policy)
        decisions.append(
            ComponentDecision(
                component.name, component.version, component.license, decision, reasons
            )
        )
    return GateReport(tuple(decisions))
