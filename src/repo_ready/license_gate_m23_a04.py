"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` is a recursive-descent parser
for SPDX license expressions, :func:`evaluate_expression` applies a
:class:`LicensePolicy` to one expression and :func:`evaluate_components`
applies it to a whole component inventory.

Grammar, from the loosest to the tightest binding::

    or-expression   = and-expression *("OR" and-expression)
    and-expression  = with-expression *("AND" with-expression)
    with-expression = "(" or-expression ")" / simple ["WITH" exception]
    simple          = license-id ["+"] / ["DocumentRef-x:"] "LicenseRef-y"
    exception       = exception-id / ["DocumentRef-x:"] "AdditionRef-y"

Operators are all upper case or all lower case; mixed case is rejected.

Each license term is decided as follows, ``deny`` winning over ``review``
(the copyleft-review list), which wins over ``allow``:

- a ``deny`` or ``copyleft_review`` entry without ``+`` or with it matches the
  identifier both with and without ``+``;
- an ``allow`` entry matches only the exact term, including ``+``;
- ``X WITH E`` is decided by entries naming ``X WITH E`` when there are any.
  Otherwise it inherits ``deny``/``review`` from ``X`` but never ``allow``;
- a term that no entry matches is denied.

``OR`` takes the best operand (``allow`` before ``review`` before ``deny``)
and ``AND`` the worst.

Deliberate limits:

- No SPDX license list is bundled: identifiers are checked for syntax only,
  and ``NONE``/``NOASSERTION`` are ordinary identifiers (denied if unlisted).
- Identifiers match case-insensitively.  No aliasing is done between
  ``GPL-2.0+``, ``GPL-2.0-only`` and ``GPL-2.0-or-later``.
- Expressions are limited to :data:`MAX_EXPRESSION_LENGTH` characters and
  :data:`MAX_DEPTH` nested parentheses.
- Only space, tab, CR and LF count as whitespace.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "MAX_EXPRESSION_LENGTH",
    "STATUSES",
    "And",
    "ComponentDecision",
    "ComponentError",
    "ExpressionResult",
    "GateReport",
    "License",
    "LicenseExpressionError",
    "LicenseFinding",
    "LicensePolicy",
    "LicensePolicyError",
    "Or",
    "evaluate_components",
    "evaluate_expression",
    "parse_expression",
]

MAX_EXPRESSION_LENGTH = 4096
MAX_DEPTH = 64

#: Decision statuses ordered from best to worst.
STATUSES: tuple[str, ...] = ("allow", "review", "deny")

_TOKEN = re.compile(r"(?P<space>[ \t\r\n]+)|(?P<token>[()]|[A-Za-z0-9.+:-]+)")
_ID = r"[A-Za-z0-9.-]+"
_LICENSE_REF = re.compile(rf"(?:DocumentRef-{_ID}:)?LicenseRef-{_ID}")
_ADDITION_REF = re.compile(rf"(?:DocumentRef-{_ID}:)?AdditionRef-{_ID}")
_LICENSE_ID = re.compile(rf"{_ID}\+?")
_EXCEPTION_ID = re.compile(_ID)
_REF_PREFIXES = ("documentref-", "licenseref-", "additionref-")
_OPERATORS = frozenset({"and", "or", "with"})


class LicenseExpressionError(ValueError):
    """A license expression is empty, malformed or uses an unknown operator."""


class LicensePolicyError(ValueError):
    """A policy entry is not a single license term."""


class ComponentError(ValueError):
    """A component inventory or one of its records is malformed."""


@dataclass(frozen=True)
class License:
    """One license term, optionally "or later" and with an exception."""

    identifier: str
    or_later: bool = False
    exception: str | None = None

    def __str__(self) -> str:
        text = self.identifier + ("+" if self.or_later else "")
        return text if self.exception is None else f"{text} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    """All operands apply."""

    operands: tuple[Expression, ...]


@dataclass(frozen=True)
class Or:
    """Any one operand may be chosen."""

    operands: tuple[Expression, ...]


Expression = Union[License, And, Or]


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise LicenseExpressionError(
                f"invalid character {expression[position]!r} at position {position}"
            )
        if match.lastgroup == "token":
            tokens.append(match.group())
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.index = 0
        self.depth = 0

    def peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, expected: str) -> str:
        token = self.peek()
        if token is None:
            raise LicenseExpressionError(f"unexpected end of expression, expected {expected}")
        self.index += 1
        return token

    def accept(self, operator: str) -> bool:
        if self.peek() not in (operator, operator.lower()):
            return False
        self.index += 1
        return True

    def parse_or(self) -> Expression:
        operands = [self.parse_and()]
        while self.accept("OR"):
            operands.append(self.parse_and())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def parse_and(self) -> Expression:
        operands = [self.parse_with()]
        while self.accept("AND"):
            operands.append(self.parse_with())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def parse_with(self) -> Expression:
        token = self.take("a license")
        if token == "(":
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise LicenseExpressionError(f"parentheses nested deeper than {MAX_DEPTH}")
            node = self.parse_or()
            closing = self.take("')'")
            if closing != ")":
                raise LicenseExpressionError(f"expected ')' or an operator, got {closing!r}")
            self.depth -= 1
            # A following WITH is left over and rejected by the caller.
            return node
        _check_name(token, _LICENSE_ID, _LICENSE_REF, "license")
        or_later = token.endswith("+")
        identifier = token[:-1] if or_later else token
        exception = None
        if self.accept("WITH"):
            exception = self.take("an exception")
            _check_name(exception, _EXCEPTION_ID, _ADDITION_REF, "exception")
        return License(identifier, or_later, exception)


def _check_name(token: str, plain: re.Pattern[str], ref: re.Pattern[str], kind: str) -> None:
    if ref.fullmatch(token):
        return
    lowered = token.lower()
    if (
        lowered in _OPERATORS
        or lowered.startswith(_REF_PREFIXES)
        or not plain.fullmatch(token)
    ):
        raise LicenseExpressionError(f"invalid {kind} identifier {token!r}")


def parse_expression(expression: str) -> Expression:
    """Parse an SPDX license expression into a :data:`Expression` tree.

    Raises:
        TypeError: ``expression`` is not a string.
        LicenseExpressionError: it is empty, blank, too long, nested too
            deeply, malformed or uses an unknown operator.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise LicenseExpressionError(
            f"expression is longer than {MAX_EXPRESSION_LENGTH} characters"
        )
    tokens = _tokenize(expression)
    if not tokens:
        raise LicenseExpressionError("expression is empty")
    parser = _Parser(tokens)
    node = parser.parse_or()
    leftover = parser.peek()
    if leftover is not None:
        raise LicenseExpressionError(f"unknown operator or unexpected token {leftover!r}")
    return node


_Key = tuple[str, bool, Union[str, None]]


def _key(term: License) -> _Key:
    exception = None if term.exception is None else term.exception.lower()
    return term.identifier.lower(), term.or_later, exception


def _policy_keys(name: str, entries: object) -> tuple[frozenset[str], frozenset[_Key]]:
    if not isinstance(entries, (list, tuple, set, frozenset)):
        raise TypeError(f"{name} must be a list, tuple or set of strings")
    if not all(isinstance(entry, str) for entry in entries):
        raise TypeError(f"every {name} entry must be a string")
    keys: set[_Key] = set()
    for entry in sorted(entries):
        try:
            node = parse_expression(entry)
        except LicenseExpressionError as error:
            raise LicensePolicyError(f"invalid {name} entry {entry!r}: {error}") from error
        if not isinstance(node, License):
            raise LicensePolicyError(f"{name} entry {entry!r} must be a single license term")
        keys.add(_key(node))
    return frozenset(entries), frozenset(keys)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of license terms.

    Each entry is one term such as ``MIT``, ``GPL-2.0+`` or
    ``GPL-2.0-only WITH Classpath-exception-2.0``.  Any list may be empty,
    since a policy need not use all three; an empty policy denies everything.

    Raises:
        TypeError: a list is not a list, tuple or set, or holds a non-string.
        LicensePolicyError: an entry is empty, malformed or compound.
    """

    allow: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    _keys: tuple[frozenset[_Key], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        keys = []
        for name in ("allow", "deny", "copyleft_review"):
            entries, parsed = _policy_keys(name, getattr(self, name))
            object.__setattr__(self, name, entries)
            keys.append(parsed)
        object.__setattr__(self, "_keys", tuple(keys))


@dataclass(frozen=True)
class LicenseFinding:
    """The decision for one license term."""

    license: str
    status: str
    reason: str


@dataclass(frozen=True)
class ExpressionResult:
    """The status of an expression and the term findings that produced it.

    For a satisfiable ``OR`` only the chosen (first best) operand is kept when
    it is allowed; otherwise the findings of every alternative are kept.
    """

    status: str
    findings: tuple[LicenseFinding, ...]


def _decide(term: License, policy: LicensePolicy) -> LicenseFinding:
    allow, deny, review = policy._keys
    identifier, or_later, exception = _key(term)

    def match(wanted: str | None) -> tuple[str, str] | None:
        broad = {(identifier, False, wanted), (identifier, True, wanted)}
        if broad & deny:
            return "deny", "is on the denylist"
        if broad & review:
            return "review", "requires copyleft review"
        if wanted == exception and (identifier, or_later, wanted) in allow:
            return "allow", "is on the allowlist"
        return None

    outcome = match(exception)
    if outcome is None and exception is not None:
        outcome = match(None)
    status, why = outcome or ("deny", "is not listed by the policy")
    return LicenseFinding(str(term), status, f"{term} {why}")


def _evaluate(node: Expression, policy: LicensePolicy) -> ExpressionResult:
    if isinstance(node, License):
        finding = _decide(node, policy)
        return ExpressionResult(finding.status, (finding,))
    results = [_evaluate(operand, policy) for operand in node.operands]
    pick = min if isinstance(node, Or) else max
    chosen = pick(results, key=lambda result: STATUSES.index(result.status))
    if isinstance(node, Or) and chosen.status == "allow":
        return chosen
    findings = tuple(finding for result in results for finding in result.findings)
    return ExpressionResult(chosen.status, findings)


def evaluate_expression(expression: str, policy: LicensePolicy) -> ExpressionResult:
    """Parse ``expression`` and decide it under ``policy``.

    Raises:
        TypeError: ``expression`` is not a string or ``policy`` is not a
            :class:`LicensePolicy`.
        LicenseExpressionError: the expression is empty or malformed.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return _evaluate(parse_expression(expression), policy)


@dataclass(frozen=True)
class ComponentDecision:
    """The policy decision for one component."""

    name: str
    version: str | None
    expression: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-ready dict."""
        return {
            "name": self.name,
            "version": self.version,
            "license": self.expression,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateReport:
    """Decisions in inventory order."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def status(self) -> str:
        """The worst component status."""
        return max((d.status for d in self.decisions), key=STATUSES.index)

    @property
    def passed(self) -> bool:
        """True only when every component is allowed."""
        return self.status == "allow"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {
            "passed": self.passed,
            "status": self.status,
            "components": [decision.to_dict() for decision in self.decisions],
        }


def _text(record: Mapping[object, object], key: str, where: str) -> str:
    if key not in record:
        raise ComponentError(f"{where} has no {key!r}")
    value = record[key]
    if not isinstance(value, str):
        raise TypeError(f"{where}: {key} must be a string")
    return value


def _label(record: Mapping[object, object], key: str, where: str) -> str:
    value = _text(record, key, where)
    if not value.strip() or not value.isprintable():
        raise ComponentError(f"{where}: {key} must be non-blank printable text")
    return value


def evaluate_components(components: object, policy: LicensePolicy) -> GateReport:
    """Decide every component of an inventory under ``policy``.

    ``components`` is a non-empty list or tuple of mappings with a ``name``, a
    ``license`` expression and an optional ``version`` (a string or ``None``).
    Other keys are ignored.  An empty inventory is rejected so that a failed
    dependency scan cannot pass the gate.  No partial report is returned.

    Raises:
        TypeError: wrong type for an argument, record or field.
        ComponentError: the inventory is empty, a field is missing, or a name
            or version is blank or unprintable.
        LicenseExpressionError: a license is empty or malformed; the message
            names the component.
    """
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    if not isinstance(components, (list, tuple)):
        raise TypeError("components must be a list or tuple of mappings")
    if not components:
        raise ComponentError("component inventory is empty")
    decisions: list[ComponentDecision] = []
    for index, record in enumerate(components):
        where = f"component {index}"
        if not isinstance(record, Mapping):
            raise TypeError(f"{where} must be a mapping")
        name = _label(record, "name", where)
        version = None
        if record.get("version") is not None:
            version = _label(record, "version", where)
        expression = _text(record, "license", where)
        try:
            result = evaluate_expression(expression, policy)
        except LicenseExpressionError as error:
            raise LicenseExpressionError(f"{where} ({name}): {error}") from error
        reason = "; ".join(
            dict.fromkeys(f.reason for f in result.findings if f.status == result.status)
        )
        decisions.append(ComponentDecision(name, version, expression, result.status, reason))
    return GateReport(tuple(decisions))
