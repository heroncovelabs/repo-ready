"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions::

    or-expr   := and-expr ("OR" and-expr)*
    and-expr  := term ("AND" term)*
    term      := "(" or-expr ")" | license-id ["+"] ["WITH" exception-id]

So ``WITH`` binds tightest, then ``AND``, then ``OR``.  Operators are written
all upper case or all lower case.  Anything else raises
:class:`LicenseExpressionError`.

:func:`evaluate_inventory` gates a component inventory against a
:class:`LicensePolicy`.  Every component gets one of :data:`DECISIONS`:
``OR`` picks the best option, ``AND`` takes the worst operand.

A single license term is decided as follows:

- an entry naming the exact ``license WITH exception`` pair beats an entry
  naming only the license;
- at the same level ``deny`` beats ``copyleft_review`` beats ``allow``;
- ``deny`` and ``copyleft_review`` entries for a license also cover it with
  any exception, but ``allow`` entries do not: list the pair to allow it;
- a term that matches no entry is denied.

The gate fails closed: a missing or malformed license denies the component.
Identifiers match case-insensitively.  ``GPL-2.0`` means ``GPL-2.0-only`` and
``GPL-2.0+`` means ``GPL-2.0-or-later`` (likewise for LGPL, AGPL and GFDL).
Any other ``X+`` is also covered by entries for ``X``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DECISIONS",
    "DEFAULT_COPYLEFT_REVIEW",
    "ComponentDecision",
    "GateReport",
    "InventoryError",
    "License",
    "LicenseExpressionError",
    "LicensePolicy",
    "Operation",
    "PolicyError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")

#: Copyleft licenses sent to review unless the policy says otherwise.
DEFAULT_COPYLEFT_REVIEW: tuple[str, ...] = (
    "AGPL-3.0-only",
    "AGPL-3.0-or-later",
    "CDDL-1.0",
    "CDDL-1.1",
    "EPL-1.0",
    "EPL-2.0",
    "EUPL-1.2",
    "GPL-2.0-only",
    "GPL-2.0-or-later",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "MPL-2.0",
    "OSL-3.0",
    "SSPL-1.0",
)

MAX_LENGTH = 4096
MAX_DEPTH = 64

_TOKEN = re.compile(r"[()]|[^\s()]+")
_IDSTRING = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")
_LICENSE = re.compile(
    r"(?:(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+"
    r"|[A-Za-z0-9][A-Za-z0-9.-]*\+?)"
)
_GNU = re.compile(r"(?:a?gpl|lgpl|gfdl)-\d+\.\d+(?:-invariants|-no-invariants)?")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})


class LicenseExpressionError(ValueError):
    """A license expression that is not valid SPDX syntax."""


class PolicyError(ValueError):
    """A license policy that cannot be applied safely."""


class InventoryError(ValueError):
    """A component inventory with an unusable record."""


@dataclass(frozen=True)
class License:
    """One license term, optionally with an exception.

    ``identifier`` keeps the spelling of the expression, including any ``+``.
    """

    identifier: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.identifier
        return f"{self.identifier} WITH {self.exception}"


@dataclass(frozen=True)
class Operation:
    """An ``AND`` or ``OR`` of two or more operands."""

    operator: str
    operands: tuple[License | Operation, ...]

    def __str__(self) -> str:
        parts = (f"({item})" if isinstance(item, Operation) else str(item) for item in self.operands)
        return f" {self.operator} ".join(parts)


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.position += 1
        return token

    def accept(self, operator: str) -> bool:
        if self.peek() in (operator, operator.lower()):
            self.position += 1
            return True
        return False

    def or_expression(self, depth: int) -> License | Operation:
        operands = [self.and_expression(depth)]
        while self.accept("OR"):
            operands.append(self.and_expression(depth))
        return operands[0] if len(operands) == 1 else Operation("OR", tuple(operands))

    def and_expression(self, depth: int) -> License | Operation:
        operands = [self.term(depth)]
        while self.accept("AND"):
            operands.append(self.term(depth))
        return operands[0] if len(operands) == 1 else Operation("AND", tuple(operands))

    def term(self, depth: int) -> License | Operation:
        token = self.take()
        if token == "(":
            if depth >= MAX_DEPTH:
                raise LicenseExpressionError("parentheses are nested too deeply")
            node = self.or_expression(depth + 1)
            closing = self.take()
            if closing != ")":
                raise LicenseExpressionError(f"expected ')' but found {closing!r}")
            return node
        identifier = self.identifier(token, _LICENSE, "license")
        if not self.accept("WITH"):
            return License(identifier)
        return License(identifier, self.identifier(self.take(), _IDSTRING, "exception"))

    @staticmethod
    def identifier(token: str, pattern: re.Pattern[str], kind: str) -> str:
        if token.lower() in _RESERVED or pattern.fullmatch(token) is None:
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(expression: str) -> License | Operation:
    """Parse ``expression``, raising :class:`LicenseExpressionError` if invalid."""
    if not isinstance(expression, str):
        raise LicenseExpressionError("license expression must be a string")
    if len(expression) > MAX_LENGTH:
        raise LicenseExpressionError(f"license expression exceeds {MAX_LENGTH} characters")
    parser = _Parser(_TOKEN.findall(expression))
    if not parser.tokens:
        raise LicenseExpressionError("license expression is empty")
    node = parser.or_expression(0)
    if parser.peek() is not None:
        raise LicenseExpressionError(f"unexpected token or unknown operator {parser.peek()!r}")
    return node


def _canonical(identifier: str) -> str:
    """Return the matching key of a license identifier."""
    key = identifier.lower()
    base = key.removesuffix("+")
    if _GNU.fullmatch(base):
        return f"{base}-or-later" if key.endswith("+") else f"{base}-only"
    return key


def _key(term: License) -> tuple[str, str | None]:
    return _canonical(term.identifier), term.exception and term.exception.lower()


def _policy_keys(name: str, entries: object) -> frozenset[tuple[str, str | None]]:
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise PolicyError(f"{name} must be a collection of license identifiers")
    keys = set()
    for entry in entries:
        try:
            term = parse_expression(entry)
        except LicenseExpressionError as error:
            raise PolicyError(f"{name}: invalid entry {entry!r}: {error}") from error
        if not isinstance(term, License):
            raise PolicyError(f"{name}: entry {entry!r} must be a single license term")
        keys.add(_key(term))
    return frozenset(keys)


class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms."""

    def __init__(
        self,
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
        copyleft_review: Iterable[str] = DEFAULT_COPYLEFT_REVIEW,
    ) -> None:
        # Checked worst first, so the first match wins.
        self._rules = (
            ("deny", "denylist", _policy_keys("deny", deny)),
            ("review", "copyleft-review list", _policy_keys("copyleft_review", copyleft_review)),
            ("allow", "allowlist", _policy_keys("allow", allow)),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> LicensePolicy:
        """Build a policy from ``allow``, ``deny`` and ``copyleft_review`` keys."""
        if not isinstance(data, Mapping):
            raise PolicyError("policy must be a mapping")
        unknown = sorted(str(key) for key in data if key not in ("allow", "deny", "copyleft_review"))
        if unknown:
            raise PolicyError(f"unknown policy keys: {', '.join(unknown)}")
        return cls(**data)

    def decide(self, term: License) -> tuple[str, str]:
        """Return ``(decision, reason)`` for one license term."""
        identifier, exception = _key(term)
        names = [identifier]
        if identifier.endswith("+"):
            names.append(identifier[:-1])
        levels = [exception, None] if exception else [None]
        for level in levels:
            for decision, label, keys in self._rules:
                # A bare allow entry says nothing about an exception.
                if decision == "allow" and level != exception:
                    continue
                if any((name, level) in keys for name in names):
                    return decision, f"{term} is on the {label}"
        return "deny", f"{term} is not on the allowlist"


@dataclass(frozen=True)
class _Result:
    decision: str
    reasons: tuple[str, ...]
    licenses: tuple[str, ...]


def _evaluate(node: License | Operation, policy: LicensePolicy) -> _Result:
    if isinstance(node, License):
        decision, reason = policy.decide(node)
        return _Result(decision, (reason,), (str(node),))
    results = [_evaluate(operand, policy) for operand in node.operands]
    pick = min if node.operator == "OR" else max
    decision = pick((item.decision for item in results), key=DECISIONS.index)
    deciding = [item for item in results if item.decision == decision]
    if node.operator == "OR" and decision != "deny":
        deciding = deciding[:1]  # the option the consumer elects
    # An AND that passes obliges the consumer to comply with every operand.
    applying = results if node.operator == "AND" and decision != "deny" else deciding
    return _Result(
        decision,
        tuple(reason for item in deciding for reason in item.reasons),
        tuple(name for item in applying for name in item.licenses),
    )


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return the decision for ``expression``.

    Raises :class:`LicenseExpressionError` if it is malformed.
    """
    return _evaluate(parse_expression(expression), policy).decision


@dataclass(frozen=True)
class ComponentDecision:
    """The verdict for one component.

    ``licenses`` are the terms that apply: for an allowed or reviewed
    component, the elected ``OR`` options and every ``AND`` operand; for a
    denied one, the offending terms.  ``error`` is set when the license was
    missing or malformed.
    """

    name: str
    version: str
    expression: str
    decision: str
    reasons: tuple[str, ...]
    licenses: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "version": self.version,
            "expression": self.expression,
            "decision": self.decision,
            "reasons": list(self.reasons),
            "licenses": list(self.licenses),
            "error": self.error,
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions, sorted by name, version and expression."""

    components: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """``fail`` on any denial, else ``review`` if needed, else ``pass``."""
        decisions = {component.decision for component in self.components}
        if "deny" in decisions:
            return "fail"
        return "review" if "review" in decisions else "pass"

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.status == "pass"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        counts = {decision: 0 for decision in DECISIONS}
        for component in self.components:
            counts[component.decision] += 1
        return {
            "status": self.status,
            "passed": self.passed,
            "counts": counts,
            "components": [component.to_dict() for component in self.components],
        }


def _component(record: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(record, Mapping):
        raise InventoryError("each component must be a mapping")
    name = record.get("name")
    if not isinstance(name, str) or not name.strip():
        raise InventoryError("component name must be a non-empty string")
    version = record.get("version")
    if version is None:
        version = ""
    if not isinstance(version, str):
        raise InventoryError(f"{name}: version must be a string")
    expression = record.get("license")
    text = expression if isinstance(expression, str) else ""
    try:
        if expression is None:
            raise LicenseExpressionError("no license declared")
        result = _evaluate(parse_expression(expression), policy)
    except LicenseExpressionError as error:
        message = str(error)
        return ComponentDecision(name, version, text, "deny", (message,), error=message)
    return ComponentDecision(
        name, version, text, result.decision, result.reasons, result.licenses
    )


def evaluate_inventory(components: Iterable[object], policy: LicensePolicy) -> GateReport:
    """Gate every component against ``policy``.

    Each component is a mapping with a ``name``, an SPDX ``license`` expression
    and an optional ``version``.  Raises :class:`InventoryError` when the
    inventory itself is unusable.
    """
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise InventoryError("components must be a sequence of mappings")
    decisions = [_component(record, policy) for record in components]
    decisions.sort(key=lambda item: (item.name, item.version, item.expression))
    return GateReport(tuple(decisions))
