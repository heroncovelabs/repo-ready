"""Evaluate SPDX license expressions and gate dependency inventories on them.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, in which ``WITH`` binds tightest, then ``AND``, then ``OR``::

    or-expression  = and-expression *("OR" and-expression)
    and-expression = primary *("AND" primary)
    primary        = "(" or-expression ")" / license-id ["WITH" exception-id]

Operators are accepted in all upper or all lower case.  Anything else (unknown
operators, stray characters, unbalanced parentheses, ``NONE`` and
``NOASSERTION``) raises :class:`LicenseExpressionError`.  Identifiers are
checked for syntax only: an identifier the policy does not list is denied.

:func:`evaluate_expression` reduces an expression to one of :data:`DECISIONS`.
``OR`` lets the consumer pick the most favourable operand, ``AND`` imposes the
least favourable one.  A single license is looked up as follows:

- an entry naming the same license *and* exception wins over an entry naming
  just the license, so ``GPL-2.0-only`` can be denied while
  ``GPL-2.0-only WITH Classpath-exception-2.0`` is allowed;
- within one level the denylist wins over copyleft review, which wins over the
  allowlist;
- a license that is allowed only without its exception needs review;
- a license that is not listed at all is denied.

Identifiers match case-insensitively.  The deprecated GNU spellings ``GPL-2.0``
and ``GPL-2.0+`` equal ``GPL-2.0-only`` and ``GPL-2.0-or-later``; for other
licenses an entry for ``X`` also covers ``X+``.

:func:`evaluate_inventory` applies a policy to every component.  Components
with a missing or malformed license are denied, and the gate passes only when
every component is allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "COPYLEFT_LICENSES",
    "DECISIONS",
    "MAX_NESTING_DEPTH",
    "ComponentDecision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicenseNode",
    "LicensePolicy",
    "OperatorNode",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

#: Deepest accepted parenthesis nesting.
MAX_NESTING_DEPTH = 64

#: Common copyleft licenses, ready to use as ``LicensePolicy.copyleft_review``.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "CDDL-1.0",
        "CDDL-1.1",
        "EPL-1.0",
        "EPL-2.0",
        "EUPL-1.1",
        "EUPL-1.2",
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
    }
)

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_NOT_LICENSES = frozenset({"NONE", "NOASSERTION"})
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_LICENSE_RE = re.compile(
    r"(?:DocumentRef-[a-z0-9.-]+:)?LicenseRef-[a-z0-9.-]+"
    r"|(?!DocumentRef-|LicenseRef-)[a-z0-9][a-z0-9.-]*\+?",
    re.ASCII | re.IGNORECASE,
)
_EXCEPTION_RE = re.compile(r"[a-z0-9][a-z0-9.-]*", re.ASCII | re.IGNORECASE)
_GNU_RE = re.compile(r"(?:[al]?gpl|gfdl)-[0-9]\.[0-9]")


class LicenseExpressionError(ValueError):
    """Raised when a license expression is not valid."""


@dataclass(frozen=True)
class LicenseNode:
    """A license identifier with an optional ``WITH`` exception."""

    license: str
    exception: str | None = None

    def __str__(self) -> str:
        return f"{self.license} WITH {self.exception}" if self.exception else self.license


@dataclass(frozen=True)
class OperatorNode:
    """An ``AND`` or ``OR`` over two or more operands."""

    operator: str
    operands: tuple[LicenseNode | OperatorNode, ...]


class _Parser:
    """Recursive-descent parser with one method per grammar rule."""

    def __init__(self, expression: str) -> None:
        self._tokens = _TOKEN_RE.findall(expression)
        self._position = 0
        self._depth = 0

    def parse(self) -> LicenseNode | OperatorNode:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expression()
        token = self._peek()
        if token is None:
            return node
        if token in ("(", ")") or self._operator() is not None:
            raise LicenseExpressionError(f"unexpected {token!r}")
        raise LicenseExpressionError(f"unknown operator {token!r}")

    def _peek(self) -> str | None:
        return self._tokens[self._position] if self._position < len(self._tokens) else None

    def _take(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, found end of expression")
        self._position += 1
        return token

    def _operator(self) -> str | None:
        """Return the upper-cased operator at the current position, if any."""
        token = self._peek()
        if token is None or token not in (token.upper(), token.lower()):
            return None
        return token.upper() if token.upper() in _OPERATORS else None

    def _or_expression(self) -> LicenseNode | OperatorNode:
        operands = [self._and_expression()]
        while self._operator() == "OR":
            self._position += 1
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else OperatorNode("OR", tuple(operands))

    def _and_expression(self) -> LicenseNode | OperatorNode:
        operands = [self._primary()]
        while self._operator() == "AND":
            self._position += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else OperatorNode("AND", tuple(operands))

    def _primary(self) -> LicenseNode | OperatorNode:
        if self._peek() != "(":
            return self._license()
        self._position += 1
        self._depth += 1
        if self._depth > MAX_NESTING_DEPTH:
            raise LicenseExpressionError(
                f"parentheses nested deeper than {MAX_NESTING_DEPTH} levels"
            )
        node = self._or_expression()
        token = self._take("')'")
        if token != ")":
            raise LicenseExpressionError(f"expected an operator or ')', found {token!r}")
        self._depth -= 1
        return node

    def _license(self) -> LicenseNode:
        token = self._take("a license identifier")
        if token.upper() in _OPERATORS or token == ")":
            raise LicenseExpressionError(f"expected a license identifier, found {token!r}")
        if (
            not _LICENSE_RE.fullmatch(token)
            or token.upper() in _NOT_LICENSES
            or token.lower().endswith(("-only+", "-or-later+"))
        ):
            raise LicenseExpressionError(f"invalid license identifier {token!r}")
        if self._operator() != "WITH":
            return LicenseNode(token)
        self._position += 1
        exception = self._take("an exception identifier")
        if exception.upper() in _OPERATORS or not _EXCEPTION_RE.fullmatch(exception):
            raise LicenseExpressionError(f"expected an exception identifier, found {exception!r}")
        return LicenseNode(token, exception)


def parse_expression(expression: str) -> LicenseNode | OperatorNode:
    """Parse an SPDX ``expression``.

    Raises :class:`LicenseExpressionError` when it is malformed and
    ``TypeError`` when it is not a string.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    return _Parser(expression).parse()


def _normalize(license_id: str) -> str:
    """Return the comparison form of a license identifier."""
    key = license_id.lower()
    base = key.removesuffix("+")
    if _GNU_RE.fullmatch(base):
        return base + ("-only" if base == key else "-or-later")
    return key


def _policy_keys(name: str, entries: object) -> frozenset[tuple[str, str]]:
    """Return the ``(license, exception)`` comparison keys of a policy list."""
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError(f"{name} must be a collection of license identifiers")
    keys = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} must contain only strings")
        try:
            node = parse_expression(entry)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{name} entry {entry!r}: {error}") from error
        if not isinstance(node, LicenseNode):
            raise LicenseExpressionError(f"{name} entry {entry!r} must be a single license")
        keys.add((_normalize(node.license), (node.exception or "").lower()))
    return frozenset(keys)


class LicensePolicy:
    """The licenses to allow, to deny and to send to copyleft review.

    Every entry is a license identifier, optionally ``WITH`` an exception.
    Invalid entries raise :class:`LicenseExpressionError`.
    """

    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
    ) -> None:
        # Ordered by precedence.
        self._lists = (
            ("deny", "is on the denylist", _policy_keys("denylist", denylist)),
            ("review", "requires copyleft review", _policy_keys("copyleft_review", copyleft_review)),
            ("allow", "is on the allowlist", _policy_keys("allowlist", allowlist)),
        )

    def _lookup(self, license_id: str, exception: str) -> tuple[str, str] | None:
        key = _normalize(license_id)
        for candidate in dict.fromkeys((key, key.removesuffix("+"))):
            for decision, reason, keys in self._lists:
                if (candidate, exception) in keys:
                    return decision, reason
        return None

    def decide(self, node: LicenseNode) -> tuple[str, str]:
        """Return ``(decision, reason)`` for a single license."""
        found = self._lookup(node.license, (node.exception or "").lower())
        if found is None and node.exception:
            found = self._lookup(node.license, "")
            if found is not None and found[0] == "allow":
                found = ("review", f"requires review: only {node.license} itself is allowlisted")
        decision, reason = found or ("deny", "is not covered by the policy")
        return decision, f"{node} {reason}"


@dataclass(frozen=True)
class Evaluation:
    """The decision for an expression and the reasons that led to it."""

    decision: str
    reasons: tuple[str, ...]


def _evaluate(node: LicenseNode | OperatorNode, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, LicenseNode):
        decision, reason = policy.decide(node)
        return Evaluation(decision, (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    pick = min if node.operator == "OR" else max
    chosen = pick(results, key=lambda result: DECISIONS.index(result.decision))
    if node.operator == "OR" and chosen.decision != "deny":
        return chosen
    reasons = (
        reason
        for result in results
        if result.decision == chosen.decision
        for reason in result.reasons
    )
    return Evaluation(chosen.decision, tuple(dict.fromkeys(reasons)))


def evaluate_expression(expression: str, policy: LicensePolicy) -> Evaluation:
    """Evaluate an SPDX ``expression`` against ``policy``.

    Raises :class:`LicenseExpressionError` when the expression is malformed.
    """
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component of an inventory."""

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
    """Component decisions sorted by name and version."""

    components: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> str:
        """The least favourable component decision; ``allow`` when empty."""
        return max((c.decision for c in self.components), key=DECISIONS.index, default="allow")

    @property
    def passed(self) -> bool:
        """True when every component is allowed."""
        return self.decision == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        decisions = [component.decision for component in self.components]
        return {
            "passed": self.passed,
            "decision": self.decision,
            "counts": {decision: decisions.count(decision) for decision in DECISIONS},
            "components": [component.to_dict() for component in self.components],
        }


def _evaluate_component(component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        raise TypeError(f"component must be a mapping, got {type(component).__name__}")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component 'name' must be a non-empty string")
    name = name.strip()
    texts = []
    for key in ("version", "license"):
        value = component.get(key)
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name}: {key!r} must be a string or None")
        texts.append((value or "").strip())
    version, license_text = texts
    if not license_text:
        result = Evaluation("deny", ("no license declared",))
    else:
        try:
            result = evaluate_expression(license_text, policy)
        except LicenseExpressionError as error:
            result = Evaluation("deny", (f"malformed license expression: {error}",))
    return ComponentDecision(name, version, license_text, result.decision, result.reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component of an inventory against ``policy``.

    ``components`` holds mappings with a ``name`` and optional ``version`` and
    ``license`` strings.  A missing or malformed license denies the component;
    wrong types raise ``TypeError`` and empty names raise ``ValueError``.
    """
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise TypeError("components must be a collection of mappings")
    decisions = [_evaluate_component(component, policy) for component in components]
    decisions.sort(key=lambda c: (c.name.lower(), c.name, c.version, c.license))
    return GateReport(tuple(decisions))
