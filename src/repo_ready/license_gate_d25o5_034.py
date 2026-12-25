"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` turns an SPDX expression into
a small syntax tree with a recursive-descent parser for this grammar, listed
from loosest to tightest binding::

    expression  := conjunction ( "OR" conjunction )*
    conjunction := primary ( "AND" primary )*
    primary     := "(" expression ")" | license [ "WITH" exception ]

Operators may be all upper or all lower case, as in SPDX 3.  Anything else
(mixed-case or unknown operators, stray characters, unbalanced parentheses,
``NONE``/``NOASSERTION``) raises :class:`LicenseExpressionError`.

:class:`LicensePolicy` holds three lists of licenses, each entry being a single
license with an optional ``WITH`` exception.  A license is decided as follows:

- the most specific matching entry wins, so ``GPL-2.0-only WITH
  Classpath-exception-2.0`` can be allowed while ``GPL-2.0-only`` is denied;
- if one license is on several lists, the denylist beats the copyleft-review
  list, which beats the allowlist;
- an entry for a bare license also covers it with ``+`` or with an exception,
  except that an exception no entry names turns "allow" into "review";
- a license on no list is denied.

``OR`` takes the most permissive operand and ``AND`` the most restrictive one.
Identifiers match case-insensitively, and the deprecated GNU forms ``GPL-2.0``
and ``GPL-2.0+`` equal ``GPL-2.0-only`` and ``GPL-2.0-or-later``.

:func:`evaluate_inventory` applies a policy to every component.  A component
whose license is missing or malformed is denied rather than skipped, and the
gate passes only when every component is allowed.  Reports are sorted and hold
no timestamps, paths or environment values.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "DEFAULT_POLICY",
    "MAX_NESTING_DEPTH",
    "Component",
    "ComponentDecision",
    "CompoundExpression",
    "Decision",
    "Evaluation",
    "GateReport",
    "LicenseExpressionError",
    "LicenseGateError",
    "LicenseInventoryError",
    "LicensePolicy",
    "LicensePolicyError",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

#: Deepest accepted parenthesis nesting; bounds the parser's recursion.
MAX_NESTING_DEPTH = 64

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_NON_LICENSES = frozenset({"NONE", "NOASSERTION"})

_TOKEN_RE = re.compile(r"[()]|[^ \t\r\n()]+")
_ID = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_ID_RE = re.compile(_ID)
_LICENSE_REF_RE = re.compile(rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}", re.IGNORECASE)
_REF_PREFIXES = ("licenseref-", "documentref-")
_GNU_RE = re.compile(r"(AGPL|LGPL|GPL|GFDL)-([0-9]+\.[0-9]+)(-only|-or-later)?", re.IGNORECASE)

# Normalised license id, "or later" flag and normalised exception id.
_TermKey = tuple[str, bool, str | None]


class LicenseGateError(ValueError):
    """Base class of every error raised by this module."""


class LicenseExpressionError(LicenseGateError):
    """An SPDX expression is malformed.

    Attributes:
        expression: The offending expression.
        position: Zero-based character offset of the problem.
    """

    def __init__(self, message: str, expression: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {expression!r}")
        self.expression = expression
        self.position = position


class LicensePolicyError(LicenseGateError):
    """A license policy is malformed."""


class LicenseInventoryError(LicenseGateError):
    """A component inventory is malformed."""


class Decision(Enum):
    """Policy outcome, defined from most permissive to most restrictive."""

    ALLOW = "allow"
    REVIEW = "review"
    DENY = "deny"

    @property
    def severity(self) -> int:
        """Return 0 for allow, 1 for review and 2 for deny."""
        return list(Decision).index(self)


@dataclass(frozen=True)
class LicenseTerm:
    """One license, optionally "or later" (``+``) and with an exception."""

    license: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        """Return the term in SPDX syntax."""
        suffix = f" WITH {self.exception}" if self.exception else ""
        return f"{self.license}{'+' if self.or_later else ''}{suffix}"


@dataclass(frozen=True)
class CompoundExpression:
    """Two or more operands joined by one operator, ``"AND"`` or ``"OR"``."""

    operator: str
    operands: tuple[Expression, ...]

    def __str__(self) -> str:
        """Return the expression in SPDX syntax with only the needed parentheses."""
        parts = [
            f"({operand})"
            if self.operator == "AND"
            and isinstance(operand, CompoundExpression)
            and operand.operator == "OR"
            else str(operand)
            for operand in self.operands
        ]
        return f" {self.operator} ".join(parts)


Expression = LicenseTerm | CompoundExpression


def _operator(token: str | None) -> str | None:
    """Return the canonical operator for ``token``, or None if it is not one."""
    if token is not None and token.upper() in _OPERATORS and token in (token.upper(), token.lower()):
        return token.upper()
    return None


class _Parser:
    """Recursive-descent parser over the tokens of one expression."""

    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = [(m.group(), m.start()) for m in _TOKEN_RE.finditer(expression)]
        self._index = 0
        self._depth = 0

    def parse(self) -> Expression:
        """Parse the whole expression."""
        if not self._tokens:
            raise self._error("empty license expression")
        node = self._parse_or()
        token = self._peek()
        if token is None:
            return node
        if token == ")":
            raise self._error("unbalanced ')'")
        if token == "(":
            raise self._error("expected an operator before '('")
        if _operator(token) == "WITH":
            raise self._error("'WITH' must directly follow a single license")
        raise self._error(f"unknown operator {token!r}")

    def _peek(self) -> str | None:
        return self._tokens[self._index][0] if self._index < len(self._tokens) else None

    def _error(self, message: str) -> LicenseExpressionError:
        """Build an error located at the current token."""
        at_end = self._index >= len(self._tokens)
        position = len(self._expression) if at_end else self._tokens[self._index][1]
        return LicenseExpressionError(message, self._expression, position)

    def _parse_or(self) -> Expression:
        operands = [self._parse_and()]
        while _operator(self._peek()) == "OR":
            self._index += 1
            operands.append(self._parse_and())
        return operands[0] if len(operands) == 1 else CompoundExpression("OR", tuple(operands))

    def _parse_and(self) -> Expression:
        operands = [self._parse_primary()]
        while _operator(self._peek()) == "AND":
            self._index += 1
            operands.append(self._parse_primary())
        return operands[0] if len(operands) == 1 else CompoundExpression("AND", tuple(operands))

    def _parse_primary(self) -> Expression:
        if self._peek() != "(":
            return self._parse_term()
        if self._depth == MAX_NESTING_DEPTH:
            raise self._error(f"parentheses nested deeper than {MAX_NESTING_DEPTH}")
        self._index += 1
        self._depth += 1
        node = self._parse_or()
        token = self._peek()
        if token is None:
            raise self._error("missing ')'")
        if token != ")":
            if _operator(token) == "WITH":
                raise self._error("'WITH' must directly follow a single license")
            raise self._error(f"expected an operator or ')', found {token!r}")
        self._index += 1
        self._depth -= 1
        return node

    def _parse_term(self) -> LicenseTerm:
        license_id, or_later = self._parse_license()
        exception = None
        if _operator(self._peek()) == "WITH":
            self._index += 1
            exception = self._identifier("an exception identifier")
            if not _ID_RE.fullmatch(exception):
                raise self._error(f"invalid exception identifier {exception!r}")
            self._index += 1
        return LicenseTerm(license_id, or_later, exception)

    def _identifier(self, expected: str) -> str:
        """Return the current token if it can be an identifier."""
        token = self._peek()
        if token is None:
            raise self._error(f"expected {expected}, found end of expression")
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise self._error(f"expected {expected}, found {token!r}")
        return token

    def _parse_license(self) -> tuple[str, bool]:
        """Consume a license id and return it normalised with its ``+`` flag."""
        token = self._identifier("a license identifier")
        if token.upper() in _NON_LICENSES:
            raise self._error(f"{token!r} does not declare a license")
        or_later = token.endswith("+")
        base = token[:-1] if or_later else token
        if base.lower().startswith(_REF_PREFIXES):
            valid = not or_later and _LICENSE_REF_RE.fullmatch(base) is not None
        else:
            valid = _ID_RE.fullmatch(base) is not None
        if or_later and base.lower().endswith(("-only", "-or-later")):
            valid = False
        if not valid:
            raise self._error(f"invalid license identifier {token!r}")
        self._index += 1
        gnu = _GNU_RE.fullmatch(base)
        if gnu is None:
            return base, or_later
        suffix = gnu[3] or ("-or-later" if or_later else "-only")
        return f"{gnu[1].upper()}-{gnu[2]}{suffix.lower()}", False


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into its syntax tree.

    Raises:
        LicenseExpressionError: If ``expression`` is empty or malformed.
        TypeError: If ``expression`` is not a string.
    """
    if not isinstance(expression, str):
        raise TypeError(f"expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def _policy_entries(name: str, entries: Iterable[str]) -> dict[_TermKey, str]:
    """Validate one policy list and map its normalised terms to display text."""
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise LicensePolicyError(f"{name} must be a collection of license strings")
    result: dict[_TermKey, str] = {}
    for entry in entries:
        if not isinstance(entry, str):
            raise LicensePolicyError(f"{name} entries must be strings, got {type(entry).__name__}")
        try:
            term = parse_expression(entry)
        except LicenseExpressionError as error:
            raise LicensePolicyError(f"invalid {name} entry: {error}") from error
        if not isinstance(term, LicenseTerm):
            raise LicensePolicyError(f"{name} entry must name a single license: {entry!r}")
        exception = term.exception.lower() if term.exception else None
        result.setdefault((term.license.lower(), term.or_later, exception), str(term))
    return result


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses that are allowed, denied, or need a copyleft review.

    Entries are normalised to sorted, de-duplicated tuples on construction;
    an invalid list or entry raises :class:`LicensePolicyError`.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = ()
    _rules: dict[_TermKey, tuple[Decision, str]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate the lists and index their entries, most restrictive last."""
        for name, label, decision in (
            ("allowlist", "allowlist", Decision.ALLOW),
            ("copyleft_review", "copyleft-review list", Decision.REVIEW),
            ("denylist", "denylist", Decision.DENY),
        ):
            entries = _policy_entries(name, getattr(self, name))
            object.__setattr__(self, name, tuple(sorted(entries.values())))
            for key, text in entries.items():
                self._rules[key] = (decision, f"{text} is on the {label}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Iterable[str]]) -> LicensePolicy:
        """Build a policy from a mapping, rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise LicensePolicyError(f"policy must be a mapping, got {type(data).__name__}")
        known = {"allowlist", "denylist", "copyleft_review"}
        unknown = sorted(repr(key) for key in data if key not in known)
        if unknown:
            raise LicensePolicyError(f"unknown policy keys: {', '.join(unknown)}")
        return cls(**data)

    def decide(self, term: LicenseTerm) -> tuple[Decision, str]:
        """Return the decision for one license and the reason for it."""
        license_id = term.license.lower()
        exception = term.exception.lower() if term.exception else None
        # Candidate entries, from most to least specific.
        for wanted_exception in dict.fromkeys((exception, None)):
            for or_later in dict.fromkeys((term.or_later, False)):
                rule = self._rules.get((license_id, or_later, wanted_exception))
                if rule is None:
                    continue
                decision, reason = rule
                if decision is Decision.ALLOW and wanted_exception != exception:
                    return (
                        Decision.REVIEW,
                        f"{reason}, but exception {term.exception} is not covered by the policy",
                    )
                return decision, reason
        return Decision.DENY, f"{term} is not covered by the policy"


#: Policy used when none is given: common permissive licenses are allowed,
#: copyleft licenses need review and source-available licenses are denied.
DEFAULT_POLICY = LicensePolicy(
    allowlist=(
        "0BSD",
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "CC0-1.0",
        "ISC",
        "MIT",
        "MIT-0",
        "PSF-2.0",
        "Python-2.0",
        "Unlicense",
        "Zlib",
    ),
    denylist=("BUSL-1.1", "Elastic-2.0", "SSPL-1.0"),
    copyleft_review=(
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
    ),
)


@dataclass(frozen=True)
class Evaluation:
    """Outcome of an expression: the decision and the reasons that decided it."""

    decision: Decision
    reasons: tuple[str, ...]


def _evaluate(node: Expression, policy: LicensePolicy) -> Evaluation:
    if isinstance(node, LicenseTerm):
        decision, reason = policy.decide(node)
        return Evaluation(decision, (reason,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    pick = min if node.operator == "OR" else max
    decision = pick((result.decision for result in results), key=lambda item: item.severity)
    deciding = [result for result in results if result.decision is decision]
    if node.operator == "OR" and decision is not Decision.DENY:
        # The consumer needs only one acceptable alternative: the first.
        deciding = deciding[:1]
    reasons = dict.fromkeys(reason for result in deciding for reason in result.reasons)
    return Evaluation(decision, tuple(reasons))


def evaluate_expression(
    expression: str | Expression, policy: LicensePolicy = DEFAULT_POLICY
) -> Evaluation:
    """Evaluate an SPDX expression, given as text or parsed, against ``policy``.

    Raises:
        LicenseExpressionError: If a textual expression is malformed.
        TypeError: If ``expression`` is neither a string nor a parsed expression.
    """
    if isinstance(expression, (LicenseTerm, CompoundExpression)):
        return _evaluate(expression, policy)
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class Component:
    """An inventory entry; ``license`` is None when none is declared."""

    name: str
    version: str = ""
    license: str | None = None

    def __post_init__(self) -> None:
        """Reject wrongly typed fields and blank names."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise LicenseInventoryError("component 'name' must be a non-empty string")
        if not isinstance(self.version, str):
            raise LicenseInventoryError(f"{self.name}: 'version' must be a string")
        if self.license is not None and not isinstance(self.license, str):
            raise LicenseInventoryError(f"{self.name}: 'license' must be a string or null")

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> Component:
        """Build a component from ``name``, ``version`` and ``license`` keys.

        Other keys are ignored, so richer inventory records can be passed as is.
        """
        if not isinstance(data, Mapping):
            raise LicenseInventoryError(f"component must be a mapping, got {type(data).__name__}")
        version = data.get("version")
        return cls(data.get("name"), "" if version is None else version, data.get("license"))


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component and the reasons behind it."""

    component: Component
    decision: Decision
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "name": self.component.name,
            "version": self.component.version,
            "license": self.component.license,
            "decision": self.decision.value,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class GateReport:
    """Per-component decisions, sorted by name, version and license."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def decision(self) -> Decision:
        """Return the most restrictive component decision; allow when empty."""
        return max(
            (item.decision for item in self.decisions),
            key=lambda item: item.severity,
            default=Decision.ALLOW,
        )

    @property
    def passed(self) -> bool:
        """Return True when no component is denied or awaiting review."""
        return self.decision is Decision.ALLOW

    def with_decision(self, decision: Decision) -> tuple[ComponentDecision, ...]:
        """Return the component decisions equal to ``decision``."""
        return tuple(item for item in self.decisions if item.decision is decision)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision.value,
            "totals": {item.value: len(self.with_decision(item)) for item in Decision},
            "components": [item.to_dict() for item in self.decisions],
        }


def _decide_component(component: Component, policy: LicensePolicy) -> ComponentDecision:
    if component.license is None or not component.license.strip():
        return ComponentDecision(component, Decision.DENY, ("no license declared",))
    try:
        result = evaluate_expression(component.license, policy)
    except LicenseExpressionError as error:
        reason = f"malformed license expression: {error}"
        return ComponentDecision(component, Decision.DENY, (reason,))
    return ComponentDecision(component, result.decision, result.reasons)


def evaluate_inventory(
    components: Iterable[Component | Mapping[str, object]],
    policy: LicensePolicy = DEFAULT_POLICY,
) -> GateReport:
    """Decide every component of an inventory against ``policy``.

    A missing or malformed license denies that component without hiding the
    decisions for the others.  An empty inventory passes.

    Raises:
        LicenseInventoryError: If the inventory or one of its records is malformed.
    """
    if isinstance(components, (str, bytes, Mapping)) or not isinstance(components, Iterable):
        raise LicenseInventoryError("inventory must be a collection of components")
    parsed = [
        item if isinstance(item, Component) else Component.from_mapping(item) for item in components
    ]
    parsed.sort(key=lambda c: (c.name.lower(), c.name, c.version, c.license or ""))
    return GateReport(tuple(_decide_component(component, policy) for component in parsed))
