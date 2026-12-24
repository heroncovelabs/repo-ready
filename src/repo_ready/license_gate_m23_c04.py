"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` applies a
:class:`Policy` to one expression and :func:`evaluate_inventory` applies it to
a component inventory.

Grammar, from the loosest to the tightest binding operator::

    or-expr   = and-expr *("OR" and-expr)
    and-expr  = primary *("AND" primary)
    primary   = "(" or-expr ")" / license ["WITH" exception]
    license   = idstring ["+"] / ["DocumentRef-" idstring ":"] "LicenseRef-" idstring
    exception = idstring / ["DocumentRef-" idstring ":"] "AdditionRef-" idstring
    idstring  = 1*(ASCII letter / digit / "-" / ".")

Operators are written all upper case or all lower case; any other spelling is
an unknown operator.  Identifiers and the ``...Ref-`` prefixes are matched
case-insensitively.  Space, tab, CR and LF separate tokens.

A policy decides each license term as ``allow``, ``review`` or ``deny``.
``AND`` takes the strictest decision of its operands and ``OR`` the most
lenient.  Policy entries are looked up from the most to the least specific
form of a term (``X+ WITH E``, ``X WITH E``, ``X+``, ``X``); the first form
found on any list decides, with denylist before copyleft-review before
allowlist.  A term found on no list is denied.

Deliberate limits:

- Identifiers are checked for syntax only, not against the SPDX license list;
  unlisted ones are denied by the policy.
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected.
- Expressions are limited to :data:`MAX_LENGTH` characters and
  :data:`MAX_DEPTH` levels of parentheses.
- ``+`` does not order versions: ``X+`` matches entries for ``X+`` or ``X``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NamedTuple

__all__ = [
    "DECISIONS",
    "MAX_DEPTH",
    "MAX_LENGTH",
    "Component",
    "ComponentDecision",
    "GateReport",
    "LicenseExpressionError",
    "Policy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most lenient to strictest.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")
MAX_LENGTH = 4096
MAX_DEPTH = 64

_TOKEN = re.compile(r"[()]|[^() \t\r\n]+")
_ID = r"[A-Za-z0-9.\-]+"
_DOCUMENT = rf"(?:DocumentRef-{_ID}:)?"
# re.ASCII stops IGNORECASE matching non-ASCII letters such as the Kelvin sign.
_LICENSE_REF = re.compile(rf"{_DOCUMENT}LicenseRef-{_ID}", re.IGNORECASE | re.ASCII)
_ADDITION_REF = re.compile(rf"{_DOCUMENT}AdditionRef-{_ID}", re.IGNORECASE | re.ASCII)
_PLAIN_ID = re.compile(_ID)
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})
_REF_PREFIXES = ("licenseref-", "additionref-", "documentref-")
_LIST_REASONS = (
    ("deny", "on denylist"),
    ("review", "on copyleft-review list"),
    ("allow", "on allowlist"),
)


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


def parse_expression(expression: str) -> tuple:
    """Parse an SPDX license expression into a tree of tuples.

    A license term is ``("LICENSE", license_id, or_later, exception)``, where
    ``exception`` is ``None`` without ``WITH`` and identifiers keep their
    spelling.  A compound is ``("AND", node, node, ...)`` or
    ``("OR", node, node, ...)``.

    Raises :class:`TypeError` if ``expression`` is not a string and
    :class:`LicenseExpressionError` if it is empty, malformed or over a limit.
    """
    if not isinstance(expression, str):
        raise TypeError(f"expression must be a str, not {type(expression).__name__}")
    if len(expression) > MAX_LENGTH:
        raise LicenseExpressionError(f"expression is longer than {MAX_LENGTH} characters")
    tokens = _TOKEN.findall(expression)
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    node, position = _parse_or(tokens, 0, 0)
    if position < len(tokens):
        token = tokens[position]
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        raise LicenseExpressionError(f"unknown or misplaced operator {token!r}")
    return node


def _is_operator(tokens: list[str], position: int, operator: str) -> bool:
    return position < len(tokens) and tokens[position] in (operator, operator.lower())


def _parse_or(tokens: list[str], position: int, depth: int) -> tuple[tuple, int]:
    node, position = _parse_and(tokens, position, depth)
    nodes = [node]
    while _is_operator(tokens, position, "OR"):
        node, position = _parse_and(tokens, position + 1, depth)
        nodes.append(node)
    return (nodes[0] if len(nodes) == 1 else ("OR", *nodes)), position


def _parse_and(tokens: list[str], position: int, depth: int) -> tuple[tuple, int]:
    node, position = _parse_primary(tokens, position, depth)
    nodes = [node]
    while _is_operator(tokens, position, "AND"):
        node, position = _parse_primary(tokens, position + 1, depth)
        nodes.append(node)
    return (nodes[0] if len(nodes) == 1 else ("AND", *nodes)), position


def _parse_primary(tokens: list[str], position: int, depth: int) -> tuple[tuple, int]:
    if position >= len(tokens):
        raise LicenseExpressionError("expression ends where a license is expected")
    token = tokens[position]
    if token == "(":
        if depth >= MAX_DEPTH:
            raise LicenseExpressionError(f"parentheses nest deeper than {MAX_DEPTH}")
        node, position = _parse_or(tokens, position + 1, depth + 1)
        if position >= len(tokens) or tokens[position] != ")":
            found = repr(tokens[position]) if position < len(tokens) else "end of expression"
            raise LicenseExpressionError(f"expected ')' but found {found}")
        return node, position + 1
    or_later = token.endswith("+")
    name = token[:-1] if or_later else token
    if _LICENSE_REF.fullmatch(name):
        if or_later:
            raise LicenseExpressionError(f"'+' is not allowed on a LicenseRef: {token!r}")
    elif not _is_plain_id(name):
        raise LicenseExpressionError(f"invalid license identifier {token!r}")
    position += 1
    exception = None
    if _is_operator(tokens, position, "WITH"):
        if position + 1 >= len(tokens):
            raise LicenseExpressionError("WITH is missing its exception")
        exception = tokens[position + 1]
        if not (_ADDITION_REF.fullmatch(exception) or _is_plain_id(exception)):
            raise LicenseExpressionError(f"invalid license exception {exception!r}")
        position += 2
    return ("LICENSE", name, or_later, exception), position


def _is_plain_id(name: str) -> bool:
    lowered = name.lower()
    return (
        _PLAIN_ID.fullmatch(name) is not None
        and lowered not in _RESERVED
        and not lowered.startswith(_REF_PREFIXES)
    )


@dataclass(frozen=True)
class Policy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each list is a list, tuple, set or frozenset of single license terms such
    as ``"MIT"``, ``"GPL-2.0+"`` or ``"GPL-2.0-only WITH Classpath-exception-2.0"``.
    Any one list may be empty, but not all three.

    Raises :class:`TypeError` for a wrong container or entry type,
    :class:`LicenseExpressionError` for a malformed entry and
    :class:`ValueError` for a compound entry or a policy with no entries.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            entries = getattr(self, field)
            if not isinstance(entries, (list, tuple, set, frozenset)):
                raise TypeError(f"{field} must be a list, tuple or set of str")
            if not all(isinstance(entry, str) for entry in entries):
                raise TypeError(f"every {field} entry must be a str")
            for entry in sorted(entries):
                if parse_expression(entry)[0] != "LICENSE":
                    raise ValueError(f"{field} entry must be a single license: {entry!r}")
            object.__setattr__(self, field, frozenset(entries))
        if not (self.allow or self.deny or self.copyleft_review):
            raise ValueError("policy has no entries")


@dataclass(frozen=True)
class Component:
    """One dependency: its name, license expression and optional version.

    ``name`` must be non-empty, printable and without surrounding whitespace.
    ``version`` follows the same rule but may be empty (unversioned).

    Raises :class:`TypeError` for a non-string field, :class:`ValueError` for a
    bad name or version and :class:`LicenseExpressionError` for a bad license.
    """

    name: str
    license: str
    version: str = ""

    def __post_init__(self) -> None:
        for field in ("name", "license", "version"):
            if not isinstance(getattr(self, field), str):
                raise TypeError(f"component {field} must be a str")
        if not self.name:
            raise ValueError("component name is empty")
        for field in ("name", "version"):
            value = getattr(self, field)
            if value != value.strip() or not value.isprintable():
                raise ValueError(f"invalid component {field}: {value!r}")
        try:
            parse_expression(self.license)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"component {self.name!r}: {error}") from error


class ComponentDecision(NamedTuple):
    """Output record: the decision for one component.

    ``reasons`` explains every distinct license term, in order of appearance.
    """

    name: str
    version: str
    license: str
    decision: str
    reasons: tuple[str, ...]


class GateReport(NamedTuple):
    """Output record: decisions in inventory order and the overall result."""

    components: tuple[ComponentDecision, ...]
    status: str  # "pass", "review" or "fail"

    @property
    def passed(self) -> bool:
        """True only if every component is allowed."""
        return self.status == "pass"


def evaluate_expression(expression: str, policy: Policy) -> str:
    """Return ``"allow"``, ``"review"`` or ``"deny"`` for an expression.

    Raises :class:`TypeError` for a wrong argument type and
    :class:`LicenseExpressionError` for an empty or malformed expression.
    """
    if not isinstance(policy, Policy):
        raise TypeError("policy must be a Policy")
    node = parse_expression(expression)
    return _evaluate(node, _index(policy), {})


def evaluate_inventory(
    components: list[Component] | tuple[Component, ...], policy: Policy
) -> GateReport:
    """Gate a non-empty list or tuple of components against a policy.

    The status is ``"fail"`` if any component is denied, otherwise
    ``"review"`` if any needs review, otherwise ``"pass"``.

    Raises :class:`TypeError` for a wrong argument or item type and
    :class:`ValueError` for an empty inventory, which would pass unchecked.
    """
    if not isinstance(policy, Policy):
        raise TypeError("policy must be a Policy")
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple")
    if not all(isinstance(component, Component) for component in components):
        raise TypeError("every component must be a Component")
    if not components:
        raise ValueError("component inventory is empty")
    index = _index(policy)
    results = []
    for component in components:
        reasons: dict[str, None] = {}
        decision = _evaluate(parse_expression(component.license), index, reasons)
        results.append(
            ComponentDecision(
                component.name, component.version, component.license, decision, tuple(reasons)
            )
        )
    worst = max((result.decision for result in results), key=DECISIONS.index)
    status = {"allow": "pass", "review": "review", "deny": "fail"}[worst]
    return GateReport(tuple(results), status)


def _key(name: str, or_later: bool, exception: str | None) -> tuple[str, bool, str]:
    return name.lower(), or_later, (exception or "").lower()


def _index(policy: Policy) -> dict[tuple[str, bool, str], tuple[str, str]]:
    index: dict[tuple[str, bool, str], tuple[str, str]] = {}
    lists = (policy.deny, policy.copyleft_review, policy.allow)
    for entries, verdict in zip(lists, _LIST_REASONS):
        for entry in entries:
            index.setdefault(_key(*parse_expression(entry)[1:]), verdict)
    return index


def _evaluate(
    node: tuple,
    index: dict[tuple[str, bool, str], tuple[str, str]],
    reasons: dict[str, None],
) -> str:
    """Decide ``node``, recording one reason per term in ``reasons``."""
    if node[0] != "LICENSE":
        # A list, not a generator, so that every term gets a reason.
        decisions = [_evaluate(child, index, reasons) for child in node[1:]]
        choose = max if node[0] == "AND" else min
        return choose(decisions, key=DECISIONS.index)
    _, name, or_later, exception = node
    forms = (
        _key(name, or_later, exception),
        _key(name, False, exception),
        _key(name, or_later, None),
        _key(name, False, None),
    )
    decision, why = next(
        (index[form] for form in forms if form in index), ("deny", "not on any policy list")
    )
    term = name + ("+" if or_later else "") + (f" WITH {exception}" if exception else "")
    reasons[f"{term}: {decision} ({why})"] = None
    return decision
