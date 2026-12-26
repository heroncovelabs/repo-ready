"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, where ``WITH`` binds tightest and ``AND`` binds tighter than
``OR``::

    or-expression  = and-expression *("OR" and-expression)
    and-expression = primary *("AND" primary)
    primary        = "(" or-expression ")" / license-id ["WITH" exception-id]

Operators are written all upper case or all lower case.  Anything else is
rejected with :class:`LicenseExpressionError`, including the ``NONE`` and
``NOASSERTION`` markers, which grant no license.

A :class:`LicensePolicy` gives every license one of the :data:`DECISIONS`:

- ``deny``: on the denylist, or on no list at all;
- ``review``: on the copyleft-review list;
- ``allow``: on the allowlist.

A license on several lists takes the strictest decision.  ``OR`` picks the
least strict operand and ``AND`` the strictest one.  A policy entry may name
an exception (``GPL-2.0-only WITH Classpath-exception-2.0``) and then takes
precedence over the entry for the bare license.  Without such an entry the
bare license's ``deny`` or ``review`` still applies, but its ``allow`` does
not: the exception must be allowlisted explicitly.

Identifiers match case-insensitively.  The deprecated GNU forms ``GPL-2.0``
and ``GPL-2.0+`` equal ``GPL-2.0-only`` and ``GPL-2.0-or-later``; any other
``X+`` falls back to the entry for ``X``.

:func:`evaluate_inventory` applies a policy to an inventory.  A component with
a missing or malformed license is denied, never skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "MAX_NESTING",
    "CompoundExpression",
    "ComponentDecision",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from least to most strict.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

#: Deepest accepted parenthesis nesting.
MAX_NESTING = 100

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}

_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_ID = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_REF = r"[A-Za-z0-9.-]+"
_LICENSE_RE = re.compile(
    rf"(?:DocumentRef-{_REF}:)?LicenseRef-{_REF}|(?!LicenseRef-|DocumentRef-){_ID}\+?"
)
_EXCEPTION_RE = re.compile(
    rf"(?:DocumentRef-{_REF}:)?AdditionRef-{_REF}|(?!AdditionRef-|DocumentRef-){_ID}"
)
_GNU_RE = re.compile(r"((?:a|l)?gpl|gfdl)-\d+(?:\.\d+)*(\+?)")
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_NO_LICENSE = frozenset({"NONE", "NOASSERTION"})


class LicenseExpressionError(ValueError):
    """An SPDX license expression is malformed or uses an unknown operator."""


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
class CompoundExpression:
    """Two or more operands joined by one ``operator`` (``AND`` or ``OR``)."""

    operator: str
    operands: tuple[License | CompoundExpression, ...]

    def __str__(self) -> str:
        return f" {self.operator} ".join(
            f"({operand})" if isinstance(operand, CompoundExpression) else str(operand)
            for operand in self.operands
        )


class _Parser:
    """Recursive-descent parser with one method per grammar rule."""

    def __init__(self, text: str) -> None:
        self._tokens = _TOKEN_RE.findall(text)
        self._position = 0
        self._depth = 0

    def parse(self) -> License | CompoundExpression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        expression = self._or_expression()
        if self._peek() is not None:
            raise self._unexpected()
        return expression

    def _peek(self) -> str | None:
        return self._tokens[self._position] if self._position < len(self._tokens) else None

    def _accept(self, operator: str) -> bool:
        if self._peek() in (operator, operator.lower()):
            self._position += 1
            return True
        return False

    def _unexpected(self) -> LicenseExpressionError:
        """Describe the token found where an operator or the end was expected."""
        token = self._peek()
        if token == ")":
            return LicenseExpressionError("unbalanced ')'")
        if token == "(":
            return LicenseExpressionError("expected an operator before '('")
        if token in ("WITH", "with"):
            return LicenseExpressionError(f"{token!r} must follow a single license identifier")
        return LicenseExpressionError(f"unknown operator {token!r}; expected AND, OR or WITH")

    def _or_expression(self) -> License | CompoundExpression:
        operands = [self._and_expression()]
        while self._accept("OR"):
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else CompoundExpression("OR", tuple(operands))

    def _and_expression(self) -> License | CompoundExpression:
        operands = [self._primary()]
        while self._accept("AND"):
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else CompoundExpression("AND", tuple(operands))

    def _primary(self) -> License | CompoundExpression:
        if not self._accept("("):
            identifier = self._identifier("license", _LICENSE_RE)
            if self._accept("WITH"):
                return License(identifier, self._identifier("exception", _EXCEPTION_RE))
            return License(identifier)
        self._depth += 1
        if self._depth > MAX_NESTING:
            raise LicenseExpressionError(f"parentheses nested deeper than {MAX_NESTING} levels")
        expression = self._or_expression()
        if not self._accept(")"):
            if self._peek() is None:
                raise LicenseExpressionError("missing ')'")
            raise self._unexpected()
        self._depth -= 1
        return expression

    def _identifier(self, kind: str, pattern: re.Pattern[str]) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {kind} identifier, found end of expression")
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected {kind} identifier, found {token!r}")
        if token.upper() in _NO_LICENSE or not pattern.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        self._position += 1
        return token


def parse_expression(expression: str) -> License | CompoundExpression:
    """Parse an SPDX license expression.

    Raises :class:`LicenseExpressionError` when ``expression`` is not a
    string, is empty, is malformed or uses an unknown operator.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


def _normalize(identifier: str) -> str:
    """Return the case-folded id with deprecated GNU forms made explicit."""
    lowered = identifier.lower()
    match = _GNU_RE.fullmatch(lowered)
    if match is None:
        return lowered
    return lowered[:-1] + "-or-later" if match.group(2) else lowered + "-only"


def _key(license_: License) -> tuple[str, str | None]:
    exception = license_.exception
    return _normalize(license_.identifier), exception.lower() if exception else None


def _policy_keys(field: str, entries: object) -> frozenset[tuple[str, str | None]]:
    keys = set()
    for entry in entries:
        license_ = parse_expression(entry)
        if not isinstance(license_, License):
            raise ValueError(f"{field} entry must be a single license: {entry!r}")
        keys.add(_key(license_))
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses to allow, deny or send to copyleft review.

    Entries are single licenses, optionally ``WITH`` an exception.  A
    malformed entry raises :class:`LicenseExpressionError`, a compound one
    ``ValueError`` and a list that is not a collection ``TypeError``.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = ()

    def __post_init__(self) -> None:
        keys = {}
        for field in ("denylist", "copyleft_review", "allowlist"):
            entries = getattr(self, field)
            if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
                raise TypeError(f"{field} must be a collection of license identifiers")
            entries = tuple(entries)
            object.__setattr__(self, field, entries)
            keys[field] = _policy_keys(field, entries)
        object.__setattr__(self, "_keys", keys)

    def decide(self, license_: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license."""
        identifier, exception = _key(license_)
        identifiers = [identifier]
        if identifier.endswith("+"):
            identifiers.append(identifier[:-1])
        candidates = [(name, exception) for name in identifiers]
        if exception is not None:
            candidates += [(name, None) for name in identifiers]
        for candidate in candidates:
            if candidate in self._keys["denylist"]:
                return "deny", f"{license_} is denylisted"
            if candidate in self._keys["copyleft_review"]:
                return "review", f"{license_} requires copyleft review"
            # An allowlisted bare license does not vouch for an exception.
            if candidate[1] == exception and candidate in self._keys["allowlist"]:
                return "allow", f"{license_} is allowlisted"
        return "deny", f"{license_} is not on the allowlist"

    def evaluate(self, expression: str | License | CompoundExpression) -> tuple[str, str]:
        """Return ``(decision, reason)`` for an expression.

        The reason names the licenses that decided the outcome.  Text that is
        not a valid expression raises :class:`LicenseExpressionError`.
        """
        if not isinstance(expression, (License, CompoundExpression)):
            expression = parse_expression(expression)
        decision, reasons = self._evaluate(expression)
        return decision, "; ".join(dict.fromkeys(reasons))

    def _evaluate(self, node: License | CompoundExpression) -> tuple[str, list[str]]:
        if isinstance(node, License):
            decision, reason = self.decide(node)
            return decision, [reason]
        results = [self._evaluate(operand) for operand in node.operands]
        if node.operator == "OR":
            chosen = min(results, key=lambda result: _RANK[result[0]])
            if chosen[0] == "allow":
                return chosen  # The first allowed option is enough.
        elif node.operator == "AND":
            chosen = max(results, key=lambda result: _RANK[result[0]])
        else:
            raise LicenseExpressionError(f"unknown operator {node.operator!r}")
        decision = chosen[0]
        return decision, [
            reason for result, reasons in results if result == decision for reason in reasons
        ]


def evaluate_expression(expression: str, allowed: Iterable[str]) -> bool:
    """Return whether ``expression`` can be satisfied by the ``allowed`` licenses."""
    return LicensePolicy(allowlist=allowed).evaluate(expression)[0] == "allow"


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component.

    Attributes:
        name: Component name, stripped of surrounding whitespace.
        version: Declared version, or ``""`` when missing.
        license: Declared license text (trimmed), or ``""`` when missing.
        decision: One of :data:`DECISIONS`.
        reason: Human-readable explanation of the decision.
    """

    name: str
    version: str
    license: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "decision": self.decision,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateReport:
    """One decision per component, in inventory order."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The strictest component decision; ``allow`` for an empty inventory."""
        return max((c.decision for c in self.components), key=_RANK.__getitem__, default="allow")

    @property
    def passed(self) -> bool:
        """True only when every component is allowed; pending reviews do not pass."""
        return self.decision == "allow"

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


def _decide_component(component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        raise TypeError(f"component must be a mapping, got {type(component).__name__}")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component 'name' must be a non-empty string")
    name = name.strip()
    version = component.get("version")
    if version is None:
        version = ""
    elif not isinstance(version, str):
        raise TypeError(f"{name}: 'version' must be a string")
    declared = component.get("license")
    text = "" if declared is None else str(declared).strip()
    if not text:
        decision, reason = "deny", "no license declared"
    else:
        try:
            decision, reason = policy.evaluate(parse_expression(declared))
        except LicenseExpressionError as error:
            decision, reason = "deny", f"invalid license expression: {error}"
    return ComponentDecision(name, version.strip(), text, decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component of an inventory against ``policy``.

    Each component is a mapping with a ``name``, an optional ``version`` and a
    ``license`` expression.  A missing or invalid license is denied; a
    component without a usable name raises ``ValueError`` and wrong container
    types raise ``TypeError``.
    """
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise TypeError("components must be a sequence of component mappings")
    return GateReport(tuple(_decide_component(component, policy) for component in components))
