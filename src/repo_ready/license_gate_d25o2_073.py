"""Evaluate SPDX license expressions and gate dependency licenses by policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, and :func:`evaluate_inventory` judges every
dependency of a repository against a :class:`LicensePolicy`.

Grammar, from the loosest to the tightest binding::

    or-expression   = and-expression *( "OR" and-expression )
    and-expression  = operand *( "AND" operand )
    operand         = "(" or-expression ")" / simple [ "WITH" exception ]
    simple          = license-id [ "+" ] / [ "DocumentRef-x:" ] "LicenseRef-y"
    exception       = exception-id / [ "DocumentRef-x:" ] "AdditionRef-y"

Operators are written all upper case or all lower case.  Tokens are separated
by spaces, tabs or newlines; parentheses need no surrounding space.

Decisions are ``allow`` < ``review`` < ``deny``.  ``AND`` takes the worst
operand and ``OR`` the best one.  A license is matched against the policy from
the most to the least specific form (``L+ WITH E``, ``L WITH E``, ``L+``,
``L``).  A deny entry for any of these forms wins.  Otherwise the most specific
form listed for review or allowance decides, and an unlisted license is denied.
A custom ``AdditionRef-`` may add obligations, so allowing only the bare
license yields ``review`` for it.  License and exception identifiers match
case-insensitively; ``LicenseRef-``, ``DocumentRef-`` and ``AdditionRef-``
references match case-sensitively.

Deliberate limits:

- identifiers are checked for syntax only, not against the SPDX License List;
- identifiers must start with a letter or digit;
- ``NONE`` and ``NOASSERTION`` are not license expressions and are rejected;
- no aliasing is done (``GPL-2.0+`` does not match ``GPL-2.0-or-later``);
- an expression has at most :data:`MAX_EXPRESSION_LENGTH` characters and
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
    "InventoryError",
    "License",
    "LicensePolicy",
    "PolicyError",
    "SPDXExpressionError",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Decisions ordered from best to worst.
DECISIONS: tuple[str, ...] = ("allow", "review", "deny")
MAX_EXPRESSION_LENGTH = 4096
MAX_NESTING_DEPTH = 64

# Each parenthesis level adds at most an OR and an AND node to the tree.
_MAX_TREE_HEIGHT = 2 * MAX_NESTING_DEPTH + 2

_RANK = {decision: rank for rank, decision in enumerate(DECISIONS)}
_TOKEN = re.compile(r"(?P<space>[ \t\r\n]+)|(?P<token>[()]|[A-Za-z0-9.:+-]+)")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")
_LICENSE_REF = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+")
_ADDITION_REF = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?AdditionRef-[A-Za-z0-9.-]+")
_REF_PREFIXES = ("licenseref-", "documentref-", "additionref-")
_RESERVED = frozenset({"and", "or", "with", "none", "noassertion"})


class SPDXExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


class PolicyError(ValueError):
    """A license policy is empty, malformed or contradictory."""


class InventoryError(ValueError):
    """A component inventory or a decision record has invalid content."""


def _is_identifier(text: str, reference: re.Pattern[str]) -> bool:
    """Tell whether ``text`` is a plain identifier or a ``reference``."""
    if text.lower() in _RESERVED:
        return False
    if text.lower().startswith(_REF_PREFIXES):
        return reference.fullmatch(text) is not None
    return _ID.fullmatch(text) is not None


@dataclass(frozen=True)
class License:
    """A single license, optionally "or later" and with an exception.

    Raises ``TypeError`` for wrong field types and
    :class:`SPDXExpressionError` for invalid identifiers.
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
        if not _is_identifier(self.license_id, _LICENSE_REF):
            raise SPDXExpressionError(f"invalid license identifier: {self.license_id!r}")
        if self.or_later and self.license_id.startswith(("LicenseRef-", "DocumentRef-")):
            raise SPDXExpressionError(f"'+' cannot follow a reference: {self.license_id!r}")
        if self.exception is not None and not _is_identifier(self.exception, _ADDITION_REF):
            raise SPDXExpressionError(f"invalid exception identifier: {self.exception!r}")

    def __str__(self) -> str:
        text = self.license_id + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """Two or more expressions joined by ``AND`` or ``OR``.

    Raises ``TypeError`` for wrong field types and
    :class:`SPDXExpressionError` for an unknown operator, fewer than two
    operands or a tree nested too deeply.
    """

    operator: str
    operands: tuple[License | Compound, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")
        if not isinstance(self.operands, tuple) or not all(
            isinstance(item, (License, Compound)) for item in self.operands
        ):
            raise TypeError("operands must be a tuple of License or Compound")
        if self.operator not in ("AND", "OR"):
            raise SPDXExpressionError(f"unknown operator: {self.operator!r}")
        if len(self.operands) < 2:
            raise SPDXExpressionError(f"{self.operator} needs at least two operands")
        if _height(self) > _MAX_TREE_HEIGHT:
            raise SPDXExpressionError("expression tree is nested too deeply")

    def __str__(self) -> str:
        parts = []
        for item in self.operands:
            wrap = self.operator == "AND" and isinstance(item, Compound) and item.operator == "OR"
            parts.append(f"({item})" if wrap else str(item))
        return f" {self.operator} ".join(parts)


def _height(node: License | Compound) -> int:
    if isinstance(node, License):
        return 0
    return 1 + max(_height(item) for item in node.operands)


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise SPDXExpressionError(
                f"invalid character {text[position]!r} at position {position}"
            )
        if match.lastgroup == "token":
            tokens.append(match.group())
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser over a token list."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise SPDXExpressionError("unexpected end of expression")
        self.position += 1
        return token

    def accept(self, operator: str) -> bool:
        if self.peek() not in (operator, operator.lower()):
            return False
        self.position += 1
        return True

    def parse_or(self, depth: int) -> License | Compound:
        operands = [self.parse_and(depth)]
        while self.accept("OR"):
            operands.append(self.parse_and(depth))
        return operands[0] if len(operands) == 1 else Compound("OR", tuple(operands))

    def parse_and(self, depth: int) -> License | Compound:
        operands = [self.parse_operand(depth)]
        while self.accept("AND"):
            operands.append(self.parse_operand(depth))
        return operands[0] if len(operands) == 1 else Compound("AND", tuple(operands))

    def parse_operand(self, depth: int) -> License | Compound:
        token = self.take()
        if token == "(":
            if depth >= MAX_NESTING_DEPTH:
                raise SPDXExpressionError(f"more than {MAX_NESTING_DEPTH} nested parentheses")
            node = self.parse_or(depth + 1)
            if self.take() != ")":
                raise SPDXExpressionError("expected ')' or a known operator")
            return node
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        exception = self.take() if self.accept("WITH") else None
        return License(license_id, or_later, exception)


def parse_expression(expression: str) -> License | Compound:
    """Parse an SPDX license expression into a tree.

    Raises ``TypeError`` if ``expression`` is not a string and
    :class:`SPDXExpressionError` if it is empty, too long, nested too deeply,
    malformed or uses an unknown operator.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise SPDXExpressionError(f"expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    tokens = _tokenize(expression)
    if not tokens:
        raise SPDXExpressionError("expression is empty")
    parser = _Parser(tokens)
    node = parser.parse_or(0)
    if parser.peek() is not None:
        raise SPDXExpressionError(f"unknown operator or unexpected token: {parser.peek()!r}")
    return node


def _fold(identifier: str) -> str:
    """Lower-case an identifier unless it is a case-sensitive reference."""
    if identifier.startswith(("LicenseRef-", "DocumentRef-", "AdditionRef-")):
        return identifier
    return identifier.lower()


def _key(license_id: str, or_later: bool, exception: str | None) -> str:
    key = _fold(license_id) + ("+" if or_later else "")
    return key if exception is None else f"{key} WITH {_fold(exception)}"


def _policy_keys(field: str, entries: object) -> frozenset[str]:
    if not isinstance(entries, (list, tuple, set, frozenset)):
        raise TypeError(f"{field} must be a list, tuple or set of strings")
    if not all(isinstance(entry, str) for entry in entries):
        raise TypeError(f"{field} entries must be strings")
    keys = set()
    # Sorted so that the reported bad entry does not depend on set ordering.
    for entry in sorted(entries):
        try:
            node = parse_expression(entry)
        except SPDXExpressionError as error:
            raise PolicyError(f"{field}: invalid entry {entry!r}: {error}") from error
        if not isinstance(node, License):
            raise PolicyError(f"{field}: entry {entry!r} must be a single license")
        keys.add(_key(node.license_id, node.or_later, node.exception))
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review licenses.

    Each entry is one license such as ``MIT``, ``GPL-2.0+`` or
    ``GPL-2.0-only WITH Classpath-exception-2.0``.  Any list may be empty, but
    not all three.  Entries are stored as normalised frozensets.

    Raises ``TypeError`` for wrong types and :class:`PolicyError` for invalid
    entries, a license present in two lists or a wholly empty policy.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        names = ("allow", "deny", "copyleft_review")
        for name in names:
            object.__setattr__(self, name, _policy_keys(name, getattr(self, name)))
        if not (self.allow or self.deny or self.copyleft_review):
            raise PolicyError("policy is empty")
        overlap = (
            (self.allow & self.deny)
            | (self.allow & self.copyleft_review)
            | (self.deny & self.copyleft_review)
        )
        if overlap:
            raise PolicyError(f"licenses listed more than once: {', '.join(sorted(overlap))}")


def _judge_license(node: License, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    exceptions = [None] if node.exception is None else [node.exception, None]
    later = [True, False] if node.or_later else [False]
    keys = [_key(node.license_id, plus, exc) for exc in exceptions for plus in later]
    if any(key in policy.deny for key in keys):
        return "deny", (f"{node}: on the denylist",)
    for key in keys:
        if key in policy.copyleft_review:
            return "review", (f"{node}: requires copyleft review",)
        if key in policy.allow:
            custom = node.exception is not None and "AdditionRef-" in node.exception
            if custom and " WITH " not in key:
                return "review", (f"{node}: custom addition requires review",)
            return "allow", (f"{node}: on the allowlist",)
    return "deny", (f"{node}: not listed in the policy",)


def _judge(node: License | Compound, policy: LicensePolicy) -> tuple[str, tuple[str, ...]]:
    if isinstance(node, License):
        return _judge_license(node, policy)
    results = [_judge(item, policy) for item in node.operands]
    pick = max if node.operator == "AND" else min
    decision = pick((result[0] for result in results), key=_RANK.__getitem__)
    deciding = [reasons for verdict, reasons in results if verdict == decision]
    # An allowed or reviewable OR needs only one branch: report the first.
    if node.operator == "OR" and decision != "deny":
        deciding = deciding[:1]
    return decision, tuple(reason for reasons in deciding for reason in reasons)


def evaluate_expression(
    expression: str | License | Compound, policy: LicensePolicy
) -> tuple[str, tuple[str, ...]]:
    """Return ``(decision, reasons)`` for one expression under ``policy``.

    Raises ``TypeError`` for wrong argument types and
    :class:`SPDXExpressionError` for an invalid expression string.
    """
    if not isinstance(expression, (str, License, Compound)):
        raise TypeError("expression must be a string, License or Compound")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    node = parse_expression(expression) if isinstance(expression, str) else expression
    return _judge(node, policy)


def _check_text(field: str, value: object, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value and allow_empty:
        return
    if not value or value != value.strip() or not value.isprintable():
        raise InventoryError(
            f"{field} must be printable text without surrounding whitespace: {value!r}"
        )


@dataclass(frozen=True)
class Component:
    """A dependency and its license expression.

    ``version`` may be ``""`` when unknown.  Raises ``TypeError`` for wrong
    types, :class:`InventoryError` for a bad name or version and
    :class:`SPDXExpressionError` for a bad or missing license expression.
    """

    name: str
    license: str
    version: str = ""

    def __post_init__(self) -> None:
        _check_text("name", self.name)
        _check_text("version", self.version, allow_empty=True)
        if not isinstance(self.license, str):
            raise TypeError(f"component {self.name!r}: license must be a string")
        try:
            parse_expression(self.license)
        except SPDXExpressionError as error:
            raise SPDXExpressionError(f"component {self.name!r}: {error}") from error


@dataclass(frozen=True)
class ComponentDecision:
    """The decision for one component and the reasons behind it.

    Raises ``TypeError`` for wrong types, :class:`InventoryError` for an
    unknown decision or empty reasons, and the errors of :class:`Component`.
    """

    component: Component
    decision: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.component, Component):
            raise TypeError("component must be a Component")
        if not isinstance(self.decision, str):
            raise TypeError("decision must be a string")
        if not isinstance(self.reasons, tuple):
            raise TypeError("reasons must be a tuple of strings")
        if self.decision not in DECISIONS:
            raise InventoryError(f"unknown decision: {self.decision!r}")
        if not self.reasons:
            raise InventoryError("reasons must not be empty")
        for reason in self.reasons:
            _check_text("reason", reason)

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
    """Per-component decisions, in inventory order.

    ``decisions`` may be empty (a repository without dependencies passes).
    Raises ``TypeError`` for wrong types.
    """

    decisions: tuple[ComponentDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.decisions, tuple) or not all(
            isinstance(item, ComponentDecision) for item in self.decisions
        ):
            raise TypeError("decisions must be a tuple of ComponentDecision")

    @property
    def verdict(self) -> str:
        """``fail`` if anything is denied, else ``review`` if needed, else ``pass``."""
        found = {item.decision for item in self.decisions}
        if "deny" in found:
            return "fail"
        return "review" if "review" in found else "pass"

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.verdict == "pass"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "components": [item.to_dict() for item in self.decisions],
        }


def evaluate_inventory(
    components: list[Component] | tuple[Component, ...], policy: LicensePolicy
) -> GateReport:
    """Judge every component of an inventory against ``policy``.

    An empty inventory is accepted, since a repository may have no
    dependencies, and passes.  Raises ``TypeError`` for wrong types and
    :class:`InventoryError` for a repeated ``(name, version)`` pair.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of Component")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    seen: set[tuple[str, str]] = set()
    decisions = []
    for component in components:
        if not isinstance(component, Component):
            raise TypeError("components must be a list or tuple of Component")
        identity = (component.name, component.version)
        if identity in seen:
            raise InventoryError(f"duplicate component: {identity!r}")
        seen.add(identity)
        decision, reasons = evaluate_expression(component.license, policy)
        decisions.append(ComponentDecision(component, decision, reasons))
    return GateReport(tuple(decisions))
