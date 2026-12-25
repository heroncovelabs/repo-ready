"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, where ``WITH`` binds tightest and ``AND`` binds tighter than
``OR``::

    or-expression  = and-expression *( "OR" and-expression )
    and-expression = primary *( "AND" primary )
    primary        = "(" or-expression ")" / license-id [ "WITH" exception-id ]

Operators are written all upper-case or all lower-case.  Anything else raises
:class:`LicenseExpressionError`; malformed input is never guessed at.

A :class:`LicensePolicy` gives each license one of the :data:`DECISIONS`.
``OR`` takes the best decision of its operands, because the consumer may choose,
and ``AND`` the worst, because every operand applies.  For a single license:

- an entry naming the license together with its exception beats an entry naming
  only the license;
- otherwise the denylist beats the copyleft-review list, which beats the
  allowlist;
- a license on no list is denied;
- an allowlisted license with an exception that no entry names needs review.

Identifiers match case-insensitively.  The deprecated GNU forms ``GPL-2.0`` and
``GPL-2.0+`` equal ``GPL-2.0-only`` and ``GPL-2.0-or-later``; any other ``X+``
falls back to the entry for ``X``.

:func:`evaluate_inventory` decides every component of an inventory.  A component
with a missing or malformed license is denied, and the error is its reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALLOW",
    "DECISIONS",
    "DEFAULT_COPYLEFT_REVIEW",
    "DENY",
    "REVIEW",
    "And",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Or",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

#: Copyleft licenses that need review unless a policy overrides the list.
DEFAULT_COPYLEFT_REVIEW: tuple[str, ...] = (
    "AGPL-1.0-only",
    "AGPL-1.0-or-later",
    "AGPL-3.0-only",
    "AGPL-3.0-or-later",
    "CC-BY-SA-4.0",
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
    "SSPL-1.0",
)

#: Deepest accepted parenthesis nesting; keeps the parser off the stack limit.
_MAX_DEPTH = 100

_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_LICENSE_RE = re.compile(
    r"(?:DocumentRef-[a-z0-9.-]+:)?LicenseRef-[a-z0-9.-]+"
    r"|(?!LicenseRef-|DocumentRef-)[a-z0-9][a-z0-9.-]*\+?",
    re.IGNORECASE | re.ASCII,
)
_EXCEPTION_RE = re.compile(r"[a-z0-9][a-z0-9.-]*", re.IGNORECASE | re.ASCII)
_GNU_RE = re.compile(r"((?:agpl|gfdl|gpl|lgpl)-[0-9]+\.[0-9]+)(\+?)")
_OPERATORS = ("AND", "OR", "WITH")


class LicenseExpressionError(ValueError):
    """A license expression is missing, malformed or uses an unknown operator."""


@dataclass(frozen=True)
class License:
    """A license identifier with an optional ``WITH`` exception."""

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """Every operand applies."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " AND ".join(
            f"({operand})" if isinstance(operand, Or) else str(operand)
            for operand in self.operands
        )


@dataclass(frozen=True)
class Or:
    """The consumer chooses one operand."""

    operands: tuple[Node, ...]

    def __str__(self) -> str:
        return " OR ".join(str(operand) for operand in self.operands)


Node = License | And | Or


class _Parser:
    """Recursive-descent parser with one method per grammar rule."""

    def __init__(self, text: str) -> None:
        self._tokens = [(match.group(), match.start()) for match in _TOKEN_RE.finditer(text)]
        self._index = 0
        self._depth = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expression()
        token = self._peek()
        if token is None:
            return node
        if token == ")":
            raise self._error("unbalanced ')'")
        if token == "(":
            raise self._error("missing operator before '('")
        if self._operator() == "WITH":
            raise self._error(f"{token!r} must directly follow a license identifier")
        raise self._error(f"unknown operator {token!r}, expected AND, OR or WITH")

    def _or_expression(self) -> Node:
        operands = [self._and_expression()]
        while self._operator() == "OR":
            self._index += 1
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expression(self) -> Node:
        operands = [self._primary()]
        while self._operator() == "AND":
            self._index += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _primary(self) -> Node:
        if self._peek() != "(":
            return self._license()
        if self._depth == _MAX_DEPTH:
            raise self._error(f"parentheses nested deeper than {_MAX_DEPTH}")
        self._index += 1
        self._depth += 1
        node = self._or_expression()
        token = self._peek()
        if token is None:
            raise LicenseExpressionError("missing ')' at end of expression")
        if token != ")":
            raise self._error(f"expected an operator or ')', found {token!r}")
        self._index += 1
        self._depth -= 1
        return node

    def _license(self) -> License:
        identifier = self._identifier("license identifier", _LICENSE_RE)
        if self._operator() != "WITH":
            return License(identifier)
        self._index += 1
        return License(identifier, self._identifier("exception identifier", _EXCEPTION_RE))

    def _identifier(self, what: str, pattern: re.Pattern[str]) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {what} at end of expression")
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise self._error(f"expected {what}, found {token!r}")
        if not pattern.fullmatch(token):
            raise self._error(f"invalid {what} {token!r}")
        self._index += 1
        return token

    def _peek(self) -> str | None:
        return self._tokens[self._index][0] if self._index < len(self._tokens) else None

    def _operator(self) -> str | None:
        """Return the upper-cased operator at the cursor, if there is one."""
        token = self._peek()
        if token is None or token not in (token.upper(), token.lower()):
            return None
        return token.upper() if token.upper() in _OPERATORS else None

    def _error(self, message: str) -> LicenseExpressionError:
        return LicenseExpressionError(f"{message} at position {self._tokens[self._index][1]}")


def parse_expression(expression: str) -> Node:
    """Parse an SPDX ``expression`` or raise :class:`LicenseExpressionError`."""
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


def _identifier_key(identifier: str) -> str:
    """Return the matching key of an identifier, modernising GNU short forms."""
    key = identifier.lower()
    match = _GNU_RE.fullmatch(key)
    if match is None:
        return key
    return match.group(1) + ("-or-later" if match.group(2) else "-only")


def _license_key(identifier_key: str, exception: str | None) -> str:
    return identifier_key if exception is None else f"{identifier_key} with {exception.lower()}"


def _policy_keys(field: str, entries: Iterable[str]) -> frozenset[str]:
    if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Iterable):
        raise TypeError(f"policy {field} must be a collection of license identifiers")
    keys = set()
    for entry in entries:
        node = parse_expression(entry)
        if not isinstance(node, License):
            raise LicenseExpressionError(f"policy {field} entry {entry!r} must be a single license")
        keys.add(_license_key(_identifier_key(node.identifier), node.exception))
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """License lists; each entry is ``ID`` or ``ID WITH EXCEPTION``.

    Entries are stored as normalised matching keys.  An entry that is not a
    single license raises :class:`LicenseExpressionError`.

    Attributes:
        allow: Licenses that pass the gate.
        deny: Licenses that fail the gate.
        copyleft_review: Licenses that a person has to review.
    """

    allow: Iterable[str] = ()
    deny: Iterable[str] = ()
    copyleft_review: Iterable[str] = DEFAULT_COPYLEFT_REVIEW

    def __post_init__(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            object.__setattr__(self, field, _policy_keys(field, getattr(self, field)))

    def _lookup(self, key: str) -> tuple[str, str] | None:
        if key in self.deny:
            return DENY, "is denylisted"
        if key in self.copyleft_review:
            return REVIEW, "requires copyleft review"
        if key in self.allow:
            return ALLOW, "is allowlisted"
        return None

    def decide(self, license: License) -> tuple[str, str]:
        """Return the decision for a single license and the reason for it."""
        keys = [_identifier_key(license.identifier)]
        if keys[0].endswith("+"):
            keys.append(_identifier_key(keys[0][:-1]))
        if license.exception is not None:
            for key in keys:
                found = self._lookup(_license_key(key, license.exception))
                if found is not None:
                    return found[0], f"{license} {found[1]}"
        for key in keys:
            found = self._lookup(key)
            if found is None:
                continue
            if found[0] == ALLOW and license.exception is not None:
                return REVIEW, f"{license} uses an exception the policy does not list"
            return found[0], f"{license} {found[1]}"
        return DENY, f"{license} is not in the policy"


def _evaluate(node: Node, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    """Return the decision for ``node`` and the reasons that led to it."""
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return decision, (reason,)
    results = [_evaluate(operand, policy) for operand in node.operands]
    if isinstance(node, Or):
        best = min(results, key=lambda result: DECISIONS.index(result[0]))
        if best[0] != DENY:
            return best
        # No choice is acceptable, so every operand's reasons matter, as for AND.
    worst = max((decision for decision, _ in results), key=DECISIONS.index)
    reasons = (reason for decision, items in results if decision == worst for reason in items)
    return worst, tuple(dict.fromkeys(reasons))


def evaluate_expression(expression: str, allowed: Iterable[str]) -> bool:
    """Return whether the ``allowed`` licenses alone satisfy ``expression``.

    A license with an exception is satisfied only by an entry that names both.
    Malformed input raises :class:`LicenseExpressionError`.
    """
    policy = LicensePolicy(allow=allowed, copyleft_review=())
    return _evaluate(parse_expression(expression), policy)[0] == ALLOW


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component.

    Attributes:
        name: Component name, stripped of surrounding whitespace.
        version: Declared version, or ``""`` when missing.
        license: Declared license text; ``""`` when missing or not a string.
        decision: One of :data:`DECISIONS`.
        reasons: Why the decision was made, never empty.
    """

    name: str
    version: str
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
    """Component decisions sorted by name, version and license."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The worst component decision; ``allow`` for an empty inventory."""
        return max(
            (component.decision for component in self.components),
            key=DECISIONS.index,
            default=ALLOW,
        )

    @property
    def passed(self) -> bool:
        """True only when every component is allowed; pending review fails."""
        return self.decision == ALLOW

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        counts = {decision: 0 for decision in DECISIONS}
        for component in self.components:
            counts[component.decision] += 1
        return {
            "passed": self.passed,
            "decision": self.decision,
            "counts": counts,
            "components": [component.to_dict() for component in self.components],
        }


def evaluate_component(
    component: Mapping[str, object], policy: LicensePolicy
) -> ComponentDecision:
    """Decide one component with a ``name``, ``license`` and optional ``version``.

    A missing or malformed license is denied.  A component that is not a mapping
    or has a non-string version raises ``TypeError``; a missing or empty name
    raises ``ValueError``.
    """
    if not isinstance(component, Mapping):
        raise TypeError(f"component must be a mapping, got {type(component).__name__}")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component 'name' must be a non-empty string")
    name = name.strip()
    version = component.get("version")
    if version is None:
        version = ""
    if not isinstance(version, str):
        raise TypeError(f"{name}: 'version' must be a string")
    raw = component.get("license")
    text = raw.strip() if isinstance(raw, str) else ""
    if raw is None or (isinstance(raw, str) and not text):
        return ComponentDecision(name, version.strip(), "", DENY, ("no license declared",))
    try:
        node = parse_expression(raw)
    except LicenseExpressionError as error:
        decision, reasons = DENY, (f"invalid license expression: {error}",)
    else:
        decision, reasons = _evaluate(node, policy)
    return ComponentDecision(name, version.strip(), text, decision, reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Decide every component of an inventory; see :func:`evaluate_component`."""
    if isinstance(components, (str, bytes, bytearray, Mapping)) or not isinstance(
        components, Iterable
    ):
        raise TypeError("components must be a sequence of component mappings")
    decisions = [evaluate_component(component, policy) for component in components]
    decisions.sort(key=lambda item: (item.name.lower(), item.name, item.version, item.license))
    return GateReport(tuple(decisions))
