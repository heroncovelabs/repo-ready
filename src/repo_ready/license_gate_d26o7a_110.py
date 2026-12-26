"""Evaluate SPDX license expressions and gate dependencies on a license policy.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for this grammar, where ``WITH`` binds tightest and ``OR`` loosest::

    or-expression  := and-expression ("OR" and-expression)*
    and-expression := primary ("AND" primary)*
    primary        := "(" or-expression ")" | license ["WITH" exception]

Operators are upper case, as SPDX writes them.  Anything outside the grammar
raises :class:`LicenseExpressionError`.

:func:`evaluate_expression` reduces an expression to one of :data:`DECISIONS`
under a :class:`LicensePolicy`.  ``OR`` lets the consumer pick the most
favourable operand, ``AND`` imposes the least favourable one.  A single
license is matched against the policy as follows:

- identifiers match case-insensitively, and the deprecated GNU forms
  ``GPL-2.0`` and ``GPL-2.0+`` equal ``GPL-2.0-only`` and ``GPL-2.0-or-later``;
- the most specific entry decides: ``<license> WITH <exception>`` comes before
  the bare license, and an "or later" license before its base version;
- an entry on several lists takes the strictest: denylist, then
  copyleft review, then allowlist;
- an allowlist entry for the bare license also covers it with one of the
  :data:`KNOWN_EXCEPTIONS`; any other exception, such as an ``AdditionRef-*``,
  may add restrictions and needs its own entry;
- a license on no list is denied.

:func:`evaluate_inventory` applies this to every component.  A missing or
malformed license denies that component without hiding the others.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ALLOW",
    "COPYLEFT_LICENSES",
    "DECISIONS",
    "DENY",
    "KNOWN_EXCEPTIONS",
    "MAX_NESTING",
    "REVIEW",
    "ComponentDecision",
    "CompoundExpression",
    "ExpressionDecision",
    "GateReport",
    "LicenseExpressionError",
    "LicensePolicy",
    "LicenseTerm",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

#: Decisions ordered from most to least favourable.
DECISIONS: tuple[str, ...] = (ALLOW, REVIEW, DENY)

#: Common copyleft licenses, ready to use as ``LicensePolicy.copyleft_review``.
COPYLEFT_LICENSES: tuple[str, ...] = (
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
)

#: SPDX exceptions that only grant permissions on top of the license.
KNOWN_EXCEPTIONS: tuple[str, ...] = (
    "Autoconf-exception-2.0",
    "Autoconf-exception-3.0",
    "Bison-exception-2.2",
    "Bootloader-exception",
    "Classpath-exception-2.0",
    "Font-exception-2.0",
    "GCC-exception-2.0",
    "GCC-exception-3.1",
    "Libtool-exception",
    "Linux-syscall-note",
    "LLVM-exception",
    "OCaml-LGPL-linking-exception",
    "OpenJDK-assembly-exception-1.0",
    "Swift-exception",
    "u-boot-exception-2.0",
    "Universal-FOSS-exception-1.0",
    "WxWindows-exception-3.1",
)
_KNOWN_EXCEPTION_KEYS = frozenset(exception.lower() for exception in KNOWN_EXCEPTIONS)

#: Deepest accepted parenthesis nesting; bounds the parser's recursion.
MAX_NESTING = 100

_OPERATORS = frozenset({"AND", "OR", "WITH"})
_NON_LICENSES = frozenset({"NONE", "NOASSERTION"})
_TOKEN_RE = re.compile(r"[()]|[^\s()]+")
_LICENSE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*\+?")
_LICENSE_REF_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+")
_EXCEPTION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")
_ADDITION_REF_RE = re.compile(r"(?:DocumentRef-[A-Za-z0-9.-]+:)?AdditionRef-[A-Za-z0-9.-]+")
_REF_PREFIXES = ("licenseref-", "documentref-", "additionref-")
_BARE_GNU_RE = re.compile(r"(?:agpl|gfdl|gpl|lgpl)-[0-9]+\.[0-9]+")


class LicenseExpressionError(ValueError):
    """An SPDX license expression is empty, malformed or uses an unknown operator."""


@dataclass(frozen=True)
class LicenseTerm:
    """A single license, optionally modified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class CompoundExpression:
    """Two or more operands joined by ``operator`` (``"AND"`` or ``"OR"``)."""

    operator: str
    operands: tuple[LicenseTerm | CompoundExpression, ...]


class _Parser:
    def __init__(self, expression: str) -> None:
        self._tokens: list[str] = _TOKEN_RE.findall(expression)
        self._position = 0
        self._depth = 0

    def parse(self) -> LicenseTerm | CompoundExpression:
        if not self._tokens:
            raise LicenseExpressionError("empty license expression")
        node = self._or_expression()
        token = self._peek()
        if token is None:
            return node
        if token == ")":
            raise LicenseExpressionError("unbalanced ')'")
        raise self._bad_operator(token)

    def _peek(self) -> str | None:
        return self._tokens[self._position] if self._position < len(self._tokens) else None

    def _take(self, expected: str) -> str:
        token = self._peek()
        if token is None:
            raise LicenseExpressionError(f"expected {expected}, found end of expression")
        self._position += 1
        return token

    @staticmethod
    def _bad_operator(token: str) -> LicenseExpressionError:
        if token == "(":
            return LicenseExpressionError("expected an operator, found '('")
        if token == "WITH":
            return LicenseExpressionError("WITH must directly follow a single license")
        return LicenseExpressionError(f"unknown operator {token!r}; expected AND, OR or WITH")

    def _or_expression(self) -> LicenseTerm | CompoundExpression:
        operands = [self._and_expression()]
        while self._peek() == "OR":
            self._position += 1
            operands.append(self._and_expression())
        return operands[0] if len(operands) == 1 else CompoundExpression("OR", tuple(operands))

    def _and_expression(self) -> LicenseTerm | CompoundExpression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._position += 1
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else CompoundExpression("AND", tuple(operands))

    def _primary(self) -> LicenseTerm | CompoundExpression:
        token = self._take("a license")
        if token == "(":
            return self._group()
        license_id = self._identifier(token, "license", _LICENSE_RE, _LICENSE_REF_RE)
        if license_id.upper() in _NON_LICENSES:
            raise LicenseExpressionError(f"{license_id} is not a license")
        if self._peek() != "WITH":
            return LicenseTerm(license_id)
        self._position += 1
        exception = self._identifier(
            self._take("an exception"), "exception", _EXCEPTION_RE, _ADDITION_REF_RE
        )
        return LicenseTerm(license_id, exception)

    def _group(self) -> LicenseTerm | CompoundExpression:
        self._depth += 1
        if self._depth > MAX_NESTING:
            raise LicenseExpressionError(f"parentheses nested deeper than {MAX_NESTING} levels")
        node = self._or_expression()
        closing = self._take("')'")
        if closing != ")":
            raise self._bad_operator(closing)
        self._depth -= 1
        return node

    @staticmethod
    def _identifier(
        token: str, kind: str, plain: re.Pattern[str], reference: re.Pattern[str]
    ) -> str:
        if token in ("(", ")") or token.upper() in _OPERATORS:
            raise LicenseExpressionError(f"expected a {kind} identifier, found {token!r}")
        pattern = reference if token.lower().startswith(_REF_PREFIXES) else plain
        if not pattern.fullmatch(token):
            raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")
        return token


def parse_expression(expression: str) -> LicenseTerm | CompoundExpression:
    """Parse an SPDX license ``expression`` into a syntax tree.

    Raises :class:`LicenseExpressionError` when it is empty or malformed and
    ``TypeError`` when it is not a string.
    """
    if not isinstance(expression, str):
        raise TypeError("license expression must be a string")
    return _Parser(expression).parse()


def _license_keys(license_id: str) -> tuple[str, ...]:
    """Return the normalised policy keys of ``license_id``, most specific first."""
    key = license_id.lower()
    or_later = key.endswith("+")
    base = key.removesuffix("+")
    if _BARE_GNU_RE.fullmatch(base):
        key = f"{base}-or-later" if or_later else f"{base}-only"
    if key.endswith("+"):
        return key, base
    if _BARE_GNU_RE.fullmatch(key.removesuffix("-or-later")):
        return key, key.removesuffix("-or-later") + "-only"
    return (key,)


#: A normalised license id and exception.
_Key = tuple[str, str | None]


def _policy_keys(name: str, entries: tuple[str, ...]) -> frozenset[_Key]:
    keys: set[_Key] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} must contain only strings")
        term = parse_expression(entry)
        if not isinstance(term, LicenseTerm):
            raise ValueError(f"{name} entry must be a single license: {entry!r}")
        exception = term.exception.lower() if term.exception else None
        keys.add((_license_keys(term.license_id)[0], exception))
    return frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Licenses to allow, deny or send to copyleft review.

    Every entry is one license, optionally ``WITH`` an exception.  Malformed
    entries raise :class:`LicenseExpressionError`, compound expressions
    ``ValueError`` and wrong types ``TypeError``.
    """

    allowlist: Iterable[str] = ()
    denylist: Iterable[str] = ()
    copyleft_review: Iterable[str] = ()
    _rules: tuple[tuple[str, str, frozenset[_Key]], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        rules = []
        # Strictest list first, so that it wins when an entry is on several.
        for name, decision in (
            ("denylist", DENY),
            ("copyleft_review", REVIEW),
            ("allowlist", ALLOW),
        ):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise TypeError(f"{name} must be a collection of strings")
            entries = tuple(value)
            object.__setattr__(self, name, entries)
            rules.append((name, decision, _policy_keys(name, entries)))
        object.__setattr__(self, "_rules", tuple(rules))


@dataclass(frozen=True)
class ExpressionDecision:
    """One of :data:`DECISIONS` and the reasons that led to it."""

    decision: str
    reasons: tuple[str, ...]


_LIST_REASONS = {
    "denylist": "is on the denylist",
    "copyleft_review": "requires copyleft review",
    "allowlist": "is on the allowlist",
}


def _evaluate_term(term: LicenseTerm, policy: LicensePolicy) -> ExpressionDecision:
    license_keys = _license_keys(term.license_id)
    exception = term.exception.lower() if term.exception else None
    candidates: list[_Key] = [(key, exception) for key in license_keys]
    if exception is not None:
        candidates += [(key, None) for key in license_keys]
    unknown_exception = exception is not None and exception not in _KNOWN_EXCEPTION_KEYS
    for candidate in candidates:
        for name, decision, keys in policy._rules:
            if candidate not in keys:
                continue
            if decision == ALLOW and unknown_exception and candidate[1] is None:
                continue
            return ExpressionDecision(decision, (f"{term} {_LIST_REASONS[name]}",))
    return ExpressionDecision(DENY, (f"{term} is not on any policy list",))


def _evaluate_node(
    node: LicenseTerm | CompoundExpression, policy: LicensePolicy
) -> ExpressionDecision:
    if isinstance(node, LicenseTerm):
        return _evaluate_term(node, policy)
    results = [_evaluate_node(operand, policy) for operand in node.operands]
    choose = min if node.operator == "OR" else max
    decision = choose((result.decision for result in results), key=DECISIONS.index)
    deciding = [result for result in results if result.decision == decision]
    if node.operator == "OR" and decision != DENY:
        deciding = deciding[:1]  # The consumer picks one alternative.
    reasons = dict.fromkeys(reason for result in deciding for reason in result.reasons)
    return ExpressionDecision(decision, tuple(reasons))


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionDecision:
    """Evaluate an SPDX license ``expression`` under ``policy``.

    Raises :class:`LicenseExpressionError` when the expression is malformed.
    """
    return _evaluate_node(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component of the inventory."""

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
        return max((c.decision for c in self.components), key=DECISIONS.index, default=ALLOW)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed; a pending review blocks."""
        return self.decision == ALLOW

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "decision": self.decision,
            "counts": {d: sum(c.decision == d for c in self.components) for d in DECISIONS},
            "components": [component.to_dict() for component in self.components],
        }


def _evaluate_component(component: object, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        raise TypeError("each component must be a mapping")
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
        result = ExpressionDecision(DENY, ("no license declared",))
    else:
        try:
            result = evaluate_expression(license_text, policy)
        except LicenseExpressionError as error:
            result = ExpressionDecision(DENY, (f"invalid license expression: {error}",))
    return ComponentDecision(name, version, license_text, result.decision, result.reasons)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Evaluate every component of an inventory under ``policy``.

    Each component is a mapping with a ``name`` and optional ``version`` and
    ``license`` (an SPDX expression).  Missing and malformed licenses are
    denied; wrong types raise ``TypeError`` and empty names ``ValueError``.
    """
    decisions = [_evaluate_component(component, policy) for component in components]
    decisions.sort(key=lambda c: (c.name.lower(), c.name, c.version, c.license))
    return GateReport(tuple(decisions))
