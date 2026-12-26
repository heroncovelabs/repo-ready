"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, in which ``WITH`` binds tightest and ``OR`` loosest::

    or-expr  = and-expr *( "OR" and-expr )
    and-expr = primary *( "AND" primary )
    primary  = "(" or-expr ")" / license-id [ "WITH" exception-id ]

Operators are all upper case or all lower case.  Anything else, including an
unknown operator, raises :class:`LicenseExpressionError`.

A :class:`LicensePolicy` gives every license one of the :data:`DECISIONS`:
``allow`` (allowlist), ``review`` (copyleft review list) or ``deny`` (denylist
or not listed at all).  ``AND`` takes its most restrictive operand because all
terms apply; ``OR`` takes its least restrictive one because the consumer may
choose.  Identifiers are matched as follows:

- comparison ignores case, ``GPL-2.0`` equals ``GPL-2.0-only`` and
  ``GPL-2.0+`` equals ``GPL-2.0-or-later``;
- the most specific policy entry wins: an entry naming ``<license> WITH
  <exception>`` precedes one for the bare license, and an "or later" entry
  precedes one for the single version.  Exceptions only grant additional
  permissions, so without an entry of its own the bare license decides;
- a license on several lists gets the most restrictive decision.

:func:`evaluate_inventory` returns one decision per component.  A component
with a missing or malformed license is denied and does not hide the others.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DECISIONS",
    "MAX_NESTING",
    "ComponentDecision",
    "CompoundNode",
    "ExpressionDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from least to most restrictive.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

#: Deepest accepted parenthesis nesting.
MAX_NESTING = 64

_RANK: dict[str, int] = {decision: rank for rank, decision in enumerate(DECISIONS)}
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_ID = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_LICENSE_RE = re.compile(
    rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}|(?!LicenseRef-|DocumentRef-){_ID}\+?"
)
_EXCEPTION_RE = re.compile(_ID)

#: Normalised ``(license, exception)``; the exception is ``""`` when absent.
_Key = tuple[str, str]


class LicenseExpressionError(ValueError):
    """An SPDX license expression is missing, malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseNode:
    """A license identifier with its optional ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        return f"{self.license_id} WITH {self.exception}" if self.exception else self.license_id


@dataclass(frozen=True)
class CompoundNode:
    """Two or more operands joined by ``operator`` (``"AND"`` or ``"OR"``)."""

    operator: str
    operands: tuple[LicenseNode | CompoundNode, ...]


class _Parser:
    """Recursive-descent parser with one method per grammar rule."""

    def __init__(self, expression: str) -> None:
        self._tokens = _TOKEN_RE.findall(expression)
        self._position = 0
        self._depth = 0

    def parse(self) -> LicenseNode | CompoundNode:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expression()
        token = self._peek()
        if token is None:
            return node
        if token in ("(", ")") or token.upper() in _OPERATORS and self._operator():
            raise LicenseExpressionError(f"unexpected {token!r}")
        raise LicenseExpressionError(f"unknown operator {token!r}")

    def _peek(self) -> str | None:
        return self._tokens[self._position] if self._position < len(self._tokens) else None

    def _operator(self) -> str | None:
        """Return the operator at the current position in upper case, if any."""
        token = self._peek()
        if token is None or token not in (token.upper(), token.lower()):
            return None
        return token.upper() if token.upper() in _OPERATORS else None

    def _take(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, found end of expression")
        self._position += 1
        return token

    def _identifier(self, pattern: re.Pattern[str], expected: str) -> str:
        token = self._take(expected)
        if token.upper() in _OPERATORS or not pattern.fullmatch(token):
            raise LicenseExpressionError(f"expected {expected}, found {token!r}")
        return token

    def _or_expression(self) -> LicenseNode | CompoundNode:
        operands = [self._and_expression()]
        while self._operator() == "OR":
            self._position += 1
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else CompoundNode("OR", tuple(operands))

    def _and_expression(self) -> LicenseNode | CompoundNode:
        operands = [self._primary()]
        while self._operator() == "AND":
            self._position += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else CompoundNode("AND", tuple(operands))

    def _primary(self) -> LicenseNode | CompoundNode:
        if self._peek() == "(":
            return self._group()
        license_id = self._identifier(_LICENSE_RE, "a license identifier")
        if self._operator() != "WITH":
            return LicenseNode(license_id)
        self._position += 1
        return LicenseNode(license_id, self._identifier(_EXCEPTION_RE, "an exception identifier"))

    def _group(self) -> LicenseNode | CompoundNode:
        self._position += 1
        self._depth += 1
        if self._depth > MAX_NESTING:
            raise LicenseExpressionError(f"parentheses nested deeper than {MAX_NESTING} levels")
        node = self._or_expression()
        token = self._peek()
        if token not in (None, "(", ")") and token.upper() not in _OPERATORS:
            raise LicenseExpressionError(f"unknown operator {token!r}")
        token = self._take("')'")
        if token != ")":
            raise LicenseExpressionError(f"expected ')', found {token!r}")
        self._depth -= 1
        return node


def parse_expression(expression: str) -> LicenseNode | CompoundNode:
    """Parse an SPDX ``expression`` into a syntax tree.

    Raises :class:`LicenseExpressionError` for anything but a well-formed
    expression, including values that are not strings.
    """
    if not isinstance(expression, str):
        raise LicenseExpressionError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


def _normalise(license_id: str) -> str:
    """Fold case and the ``-only`` / ``-or-later`` spellings of an identifier."""
    key = license_id.lower()
    if "licenseref-" in key:
        return key
    if key.endswith("-or-later"):
        return key.removesuffix("-or-later") + "+"
    return key.removesuffix("-only")


def _candidates(node: LicenseNode) -> list[_Key]:
    """Return the policy keys that cover ``node``, most specific first."""
    license_key = _normalise(node.license_id)
    licenses = [license_key]
    if license_key.endswith("+"):
        licenses.append(license_key[:-1])
    exceptions = [node.exception.lower(), ""] if node.exception else [""]
    return [(license_id, exception) for exception in exceptions for license_id in licenses]


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses to allow, deny or send to copyleft review.

    Every entry is a license identifier, optionally ``WITH`` an exception.
    A malformed or compound entry raises :class:`LicenseExpressionError`; a
    list that is not a collection of entries raises ``TypeError``.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = ()
    _index: dict[_Key, tuple[str, str]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        # Later lists overwrite earlier ones, so the most restrictive list wins.
        for name, label, decision in (
            ("allowlist", "allowlist", "allow"),
            ("copyleft_review", "copyleft review list", "review"),
            ("denylist", "denylist", "deny"),
        ):
            entries = getattr(self, name)
            if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Iterable):
                raise TypeError(f"{name} must be a collection of license identifiers")
            entries = tuple(entries)
            object.__setattr__(self, name, entries)
            for entry in entries:
                node = parse_expression(entry)
                if not isinstance(node, LicenseNode):
                    raise LicenseExpressionError(
                        f"{name} entry must be a single license, got {entry!r}"
                    )
                reason = f"matches {label} entry {str(node)!r}"
                self._index[_candidates(node)[0]] = (decision, reason)

    def decide(self, node: LicenseNode) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license."""
        for key in _candidates(node):
            if key in self._index:
                decision, reason = self._index[key]
                return decision, f"{node} {reason}"
        return "deny", f"{node} is not listed in the policy"


@dataclass(frozen=True)
class ExpressionDecision:
    """The decision for an expression and the licenses that led to it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate(node: LicenseNode | CompoundNode, policy: LicensePolicy) -> ExpressionDecision:
    if isinstance(node, LicenseNode):
        decision, reason = policy.decide(node)
        return ExpressionDecision(decision, (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    pick = max if node.operator == "AND" else min
    decision = pick((result.decision for result in results), key=_RANK.__getitem__)
    reasons = (
        reason for result in results if result.decision == decision for reason in result.reasons
    )
    return ExpressionDecision(decision, tuple(dict.fromkeys(reasons)))


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionDecision:
    """Evaluate an SPDX ``expression`` against ``policy``.

    Raises :class:`LicenseExpressionError` when the expression is malformed.
    """
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component.

    Attributes:
        name: Component name, stripped of surrounding whitespace.
        version: Declared version, or ``""`` when omitted.
        license: The declared license text (trimmed); ``""`` when missing.
        decision: One of :data:`DECISIONS`.
        reasons: Human-readable explanations of the decision.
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
    def status(self) -> str:
        """``fail`` with any denial, else ``review`` with any review, else ``pass``."""
        decisions = {component.decision for component in self.components}
        if "deny" in decisions:
            return "fail"
        return "review" if "review" in decisions else "pass"

    @property
    def passed(self) -> bool:
        """True only when every component is allowed without review."""
        return self.status == "pass"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict with a count per decision."""
        counts = {decision: 0 for decision in DECISIONS}
        for component in self.components:
            counts[component.decision] += 1
        return {
            "status": self.status,
            "passed": self.passed,
            "counts": counts,
            "components": [component.to_dict() for component in self.components],
        }


def _decide_component(record: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(record, Mapping):
        raise TypeError(f"component must be a mapping, got {type(record).__name__}")
    name = record.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component 'name' must be a non-empty string")
    name = name.strip()
    version = record.get("version")
    if version is not None and not isinstance(version, str):
        raise TypeError(f"{name}: 'version' must be a string")
    declared = record.get("license")
    text = "" if declared is None else str(declared).strip()
    if declared is None or text == "":
        result = ExpressionDecision("deny", ("no license declared",))
    else:
        try:
            result = evaluate_expression(declared, policy)
        except LicenseExpressionError as error:
            result = ExpressionDecision("deny", (f"invalid license expression: {error}",))
    return ComponentDecision(name, (version or "").strip(), text, result.decision, result.reasons)


def evaluate_inventory(components: object, policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory against ``policy``.

    ``components`` maps component names to license expressions, or is an
    iterable of mappings with a ``name``, a ``license`` and an optional
    ``version``.  Missing and malformed licenses are denied.  A wrongly shaped
    inventory raises ``TypeError`` and an empty name raises ``ValueError``.
    An empty inventory passes.
    """
    if isinstance(components, Mapping):
        records: Iterable[object] = [
            {"name": name, "license": declared} for name, declared in components.items()
        ]
    elif isinstance(components, (str, bytes, bytearray)) or not isinstance(components, Iterable):
        raise TypeError("components must be a mapping or an iterable of component mappings")
    else:
        records = components
    decisions = [_decide_component(record, policy) for record in records]
    decisions.sort(key=lambda c: (c.name, c.version, c.license))
    return GateReport(tuple(decisions))
