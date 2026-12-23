"""Evaluate SPDX license expressions against a dependency license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` decides one
expression against a :class:`LicensePolicy` and :func:`evaluate_components`
gates a whole component inventory.

Grammar, from loosest to tightest binding::

    or-expr   = and-expr *("OR" and-expr)
    and-expr  = with-expr *("AND" with-expr)
    with-expr = "(" or-expr ")" / license ["WITH" exception]
    license   = idstring ["+"] / ["DocumentRef-" idstring ":"] "LicenseRef-" idstring
    exception = idstring / ["DocumentRef-" idstring ":"] "AdditionRef-" idstring

``idstring`` is one or more ASCII letters, digits, ``.`` or ``-``.  Operators
are all upper case or all lower case, and need whitespace (space, tab, CR or
LF) on both sides.  Identifiers match case-insensitively.

Decisions are ``allow``, ``review`` or ``deny``.  ``AND`` takes the strictest
operand and ``OR`` the most lenient one.  A single license term is decided as
follows:

- Within one step, the denylist beats the review list, which beats the
  allowlist.
- ``L WITH E`` first looks for a policy entry naming exception ``E``.  Failing
  that, a deny or review entry for plain ``L`` applies, but an allow entry for
  plain ``L`` does **not**: the combination has to be allowed explicitly.
- ``L+`` matches entries for both ``L+`` and ``L``.  ``L`` does not match an
  entry for ``L+``.
- A term on no list is denied.

Deliberate limits:

- Identifiers are checked for syntax only, not against the SPDX license and
  exception lists.  Deprecated or ``-only`` / ``-or-later`` ids are not
  translated into one another or into ``+``.
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected.
- Expressions are limited to :data:`MAX_EXPRESSION_LENGTH` characters and
  :data:`MAX_NESTING_DEPTH` levels of parentheses.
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
    "GateReport",
    "LicenseExpressionError",
    "LicenseLeaf",
    "LicensePolicy",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

_ID = r"[A-Za-z0-9.\-]+"
_DOCUMENT = rf"(?:DocumentRef-{_ID}:)?"
_LICENSE_ID = re.compile(_ID)
# re.ASCII stops IGNORECASE from matching U+212A, U+017F, U+0130 and U+0131.
_LICENSE_REF = re.compile(rf"{_DOCUMENT}LicenseRef-{_ID}", re.IGNORECASE | re.ASCII)
_ADDITION_REF = re.compile(rf"{_DOCUMENT}AdditionRef-{_ID}", re.IGNORECASE | re.ASCII)
_REF_PREFIXES = ("licenseref-", "documentref-", "additionref-")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})
_TOKEN = re.compile(r"[()]|[^ \t\r\n()]+")
_OPERATORS = frozenset({"AND", "and", "OR", "or", "WITH", "with"})

_Key = tuple[str, bool, "str | None"]


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or beyond the size limits."""


def _is_plain_id(text: str) -> bool:
    lowered = text.lower()
    return (
        _LICENSE_ID.fullmatch(text) is not None
        and lowered not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


def _is_exception(text: str) -> bool:
    return _is_plain_id(text) or _ADDITION_REF.fullmatch(text) is not None


@dataclass(frozen=True)
class LicenseLeaf:
    """One license term, optionally "or later" and optionally ``WITH`` an exception.

    Raises ``TypeError`` for wrong field types and
    :class:`LicenseExpressionError` for invalid identifiers.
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
        is_ref = _LICENSE_REF.fullmatch(self.license_id) is not None
        if not (is_ref or _is_plain_id(self.license_id)):
            raise LicenseExpressionError(f"invalid license identifier: {self.license_id!r}")
        if is_ref and self.or_later:
            raise LicenseExpressionError(f"'+' cannot follow a LicenseRef: {self.license_id!r}")
        if self.exception is not None and not _is_exception(self.exception):
            raise LicenseExpressionError(f"invalid exception identifier: {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """Two or more operands joined by ``AND`` or ``OR``.

    Raises ``TypeError`` for wrong field or operand types and ``ValueError``
    for another operator or fewer than two operands.
    """

    operator: str
    operands: tuple[LicenseLeaf | Compound, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")
        if not isinstance(self.operands, tuple) or not all(
            isinstance(operand, (LicenseLeaf, Compound)) for operand in self.operands
        ):
            raise TypeError("operands must be a tuple of LicenseLeaf or Compound")
        if self.operator not in ("AND", "OR"):
            raise ValueError(f"operator must be 'AND' or 'OR': {self.operator!r}")
        if len(self.operands) < 2:
            raise ValueError("a compound needs at least two operands")

    def __str__(self) -> str:
        parts = []
        for operand in self.operands:
            grouped = (
                self.operator == "AND"
                and isinstance(operand, Compound)
                and operand.operator == "OR"
            )
            parts.append(f"({operand})" if grouped else str(operand))
        return f" {self.operator} ".join(parts)


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(expression):
        token = match.group()
        if token in _OPERATORS:
            start, end = match.span()
            before = expression[start - 1] if start else " "
            after = expression[end] if end < len(expression) else " "
            if before in "()" or after in "()":
                raise LicenseExpressionError(f"operator {token!r} needs whitespace around it")
        tokens.append(token)
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, expected: str) -> str:
        token = self.peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self.position += 1
        return token

    def accept(self, operator: str) -> bool:
        if self.peek() in (operator, operator.lower()):
            self.position += 1
            return True
        return False

    def parse_or(self, depth: int) -> LicenseLeaf | Compound:
        operands = [self.parse_and(depth)]
        while self.accept("OR"):
            operands.append(self.parse_and(depth))
        return operands[0] if len(operands) == 1 else Compound("OR", tuple(operands))

    def parse_and(self, depth: int) -> LicenseLeaf | Compound:
        operands = [self.parse_with(depth)]
        while self.accept("AND"):
            operands.append(self.parse_with(depth))
        return operands[0] if len(operands) == 1 else Compound("AND", tuple(operands))

    def parse_with(self, depth: int) -> LicenseLeaf | Compound:
        token = self.take("a license")
        if token == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise LicenseExpressionError(
                    f"parentheses nested deeper than {MAX_NESTING_DEPTH} levels"
                )
            node = self.parse_or(depth + 1)
            closing = self.take("')'")
            if closing != ")":
                raise LicenseExpressionError(f"expected ')', found {closing!r}")
            return node
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        exception = self.take("an exception") if self.accept("WITH") else None
        return LicenseLeaf(license_id, or_later, exception)


def parse_expression(expression: str) -> LicenseLeaf | Compound:
    """Parse an SPDX license expression into its syntax tree.

    Raises ``TypeError`` if ``expression`` is not a string and
    :class:`LicenseExpressionError` if it is empty, malformed, uses an unknown
    operator or exceeds the size limits.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    parser = _Parser(_tokenize(expression))
    node = parser.parse_or(0)
    trailing = parser.peek()
    if trailing is not None:
        raise LicenseExpressionError(f"unknown operator or unexpected token: {trailing!r}")
    return node


def _key(leaf: LicenseLeaf) -> _Key:
    exception = None if leaf.exception is None else leaf.exception.lower()
    return leaf.license_id.lower(), leaf.or_later, exception


def _policy_entries(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"{field} must be a list, tuple or set of strings")
    if not all(isinstance(entry, str) for entry in value):
        raise TypeError(f"{field} entries must be strings")
    entries = sorted(value) if isinstance(value, (set, frozenset)) else value
    for entry in entries:
        if not isinstance(parse_expression(entry), LicenseLeaf):
            raise ValueError(f"{field} entry must be a single license term: {entry!r}")
    return tuple(entries)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each entry is one term such as ``MIT``, ``GPL-2.0+`` or
    ``GPL-2.0-only WITH Classpath-exception-2.0``.  Any list may be empty,
    since a policy need not use all three; unlisted licenses are denied.  An
    entry may appear in several lists, and the strictest one wins.

    Raises ``TypeError`` for a wrong container or entry type,
    :class:`LicenseExpressionError` for a malformed entry and ``ValueError``
    for a compound entry.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    review: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "review"):
            object.__setattr__(self, field, _policy_entries(getattr(self, field), field))


@dataclass(frozen=True)
class Component:
    """An inventory item: a component name and its SPDX license expression.

    Raises ``TypeError`` for non-string fields, ``ValueError`` for a blank or
    unprintable name and :class:`LicenseExpressionError` for a blank license.
    The license syntax is checked when the component is evaluated.
    """

    name: str
    license: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not isinstance(self.license, str):
            raise TypeError("component name and license must be strings")
        if not self.name.strip() or not self.name.isprintable():
            raise ValueError(f"component name must be non-blank and printable: {self.name!r}")
        if not self.license.strip():
            raise LicenseExpressionError(f"{self.name}: license expression is empty")


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component, with one reason per license term."""

    name: str
    license: str
    decision: str
    reasons: tuple[str, ...]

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
    """Per-component decisions in inventory order and the overall outcome.

    ``decision`` is the strictest component decision (``allow`` for an empty
    inventory) and ``passed`` is True only when it is ``allow``.
    """

    components: tuple[ComponentDecision, ...]
    decision: str
    passed: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "components": [component.to_dict() for component in self.components],
            "decision": self.decision,
            "passed": self.passed,
        }


def _strictest(decisions: list[str]) -> str:
    return max(decisions, key=DECISIONS.index, default="allow")


def _decide_leaf(leaf: LicenseLeaf, tables: dict[str, frozenset[_Key]]) -> tuple[str, str]:
    license_id, or_later, exception = _key(leaf)
    versions = (True, False) if or_later else (False,)
    steps: list[tuple[str | None, tuple[str, ...]]] = [(exception, ("deny", "review", "allow"))]
    if exception is not None:
        steps.append((None, ("deny", "review")))
    for step_exception, lists in steps:
        keys = {(license_id, version, step_exception) for version in versions}
        for decision in lists:
            if keys & tables[decision]:
                return decision, f"{leaf}: {decision} (on {decision} list)"
    return "deny", f"{leaf}: deny (not allowed by any list)"


def _decide(
    node: LicenseLeaf | Compound, tables: dict[str, frozenset[_Key]], reasons: list[str]
) -> str:
    if isinstance(node, LicenseLeaf):
        decision, reason = _decide_leaf(node, tables)
        reasons.append(reason)
        return decision
    results = [_decide(operand, tables, reasons) for operand in node.operands]
    if node.operator == "AND":
        return _strictest(results)
    return min(results, key=DECISIONS.index)


def _tables(policy: LicensePolicy) -> dict[str, frozenset[_Key]]:
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    tables: dict[str, frozenset[_Key]] = {}
    for decision in DECISIONS:
        leaves = (parse_expression(entry) for entry in getattr(policy, decision))
        tables[decision] = frozenset(_key(leaf) for leaf in leaves if isinstance(leaf, LicenseLeaf))
    return tables


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return the :data:`DECISIONS` entry for ``expression`` under ``policy``.

    Raises ``TypeError`` for wrong argument types and
    :class:`LicenseExpressionError` for an empty or malformed expression.
    """
    tables = _tables(policy)
    return _decide(parse_expression(expression), tables, [])


def evaluate_components(
    components: list[Component] | tuple[Component, ...], policy: LicensePolicy
) -> GateReport:
    """Gate every component of an inventory against ``policy``.

    ``components`` may be empty, because a repository may have no dependencies;
    the gate then passes.  Raises ``TypeError`` for wrong argument or item
    types and :class:`LicenseExpressionError`, naming the component, for any
    malformed license, in which case no report is produced.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of Component")
    if not all(isinstance(component, Component) for component in components):
        raise TypeError("each item of components must be a Component")
    tables = _tables(policy)
    results: list[ComponentDecision] = []
    for component in components:
        try:
            node = parse_expression(component.license)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{component.name}: {error}") from error
        reasons: list[str] = []
        decision = _decide(node, tables, reasons)
        results.append(
            ComponentDecision(component.name, component.license, decision, tuple(reasons))
        )
    overall = _strictest([result.decision for result in results])
    return GateReport(tuple(results), overall, overall == "allow")
