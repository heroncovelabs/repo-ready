"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

:func:`parseSpdxExpression` turns an SPDX license expression into an AST
using a recursive-descent parser.  Grammar (``AND`` binds tighter than ``OR``,
``WITH`` binds to a single license id)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := primary ( "AND" primary )*
    primary    := "(" expression ")" | license [ "WITH" exception ]
    license    := id [ "+" ]

Operators are case-sensitive, as the SPDX specification requires.  Any
malformed input, unknown operator or unknown license id raises
:class:`SpdxSyntaxError` (fail-closed).

:func:`evaluatePolicy` evaluates a component inventory against an allowlist,
a denylist and a copyleft-review list.  Each component receives one
:class:`ComponentDecision` with status ``"allow"``, ``"deny"`` or ``"review"``.
Input that is not a list or tuple raises :class:`TypeError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "AndNode",
    "ComponentDecision",
    "LicenseNode",
    "OrNode",
    "PolicyResult",
    "SpdxSyntaxError",
    "evaluateExpression",
    "evaluatePolicy",
    "parseSpdxExpression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"
DECISIONS: tuple[str, ...] = (ALLOW, DENY, REVIEW)

# Small built-in catalogue of SPDX license identifiers and exception ids.
KNOWN_LICENSES: frozenset[str] = frozenset(
    {
        "0BSD", "AFL-3.0", "Apache-1.1", "Apache-2.0", "BSD-2-Clause",
        "BSD-3-Clause", "BSL-1.0", "CC0-1.0", "EPL-2.0", "GPL-2.0-only",
        "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later", "ISC",
        "LGPL-2.1-only", "LGPL-2.1-or-later", "LGPL-3.0-only",
        "LGPL-3.0-or-later", "MIT", "MPL-2.0", "Unlicense", "Zlib",
        "AGPL-3.0-only", "AGPL-3.0-or-later",
    }
)
KNOWN_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "Classpath-exception-2.0", "GCC-exception-3.1", "LLVM-exception",
        "Linux-syscall-note", "OpenJDK-assembly-exception-1.0",
    }
)
#: Licenses that trigger a copyleft review by default.
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "AGPL-3.0-only", "AGPL-3.0-or-later", "GPL-2.0-only", "GPL-2.0-or-later",
        "GPL-3.0-only", "GPL-3.0-or-later", "LGPL-2.1-only", "LGPL-2.1-or-later",
        "LGPL-3.0-only", "LGPL-3.0-or-later", "MPL-2.0", "EPL-2.0",
    }
)

_LICENSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]*\+?$")
_OPERATORS = frozenset({"AND", "OR", "WITH"})


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions, unknown operators or ids."""


@dataclass(frozen=True)
class LicenseNode:
    """A single license id, optionally with ``+`` and a WITH exception."""

    license_id: str
    or_later: bool = False
    exception: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"type": "license", **asdict(self)}


@dataclass(frozen=True)
class AndNode:
    """Conjunction of its operands."""

    operands: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"type": "AND", "operands": [op.to_dict() for op in self.operands]}


@dataclass(frozen=True)
class OrNode:
    """Disjunction of its operands."""

    operands: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"type": "OR", "operands": [op.to_dict() for op in self.operands]}


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    position = 0
    stripped = text.rstrip()
    while position < len(stripped):
        if stripped[position].isspace():
            position += 1
            continue
        if stripped[position] in "()":
            tokens.append(stripped[position])
            position += 1
            continue
        match = re.match(r"[^\s()]+", stripped[position:])
        if match is None:  # pragma: no cover - guarded by the loop condition
            raise SpdxSyntaxError(f"unexpected character {stripped[position]!r}")
        tokens.append(match.group(0))
        position += len(match.group(0))
    return tokens


class _Parser:
    """Recursive-descent parser over the token list from :func:`_tokenize`."""

    def __init__(self, tokens: list[str], text: str) -> None:
        self._tokens = tokens
        self._text = text
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError(f"unexpected end of expression in {self._text!r}")
        self._pos += 1
        return token

    def parse(self) -> Any:
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            raise SpdxSyntaxError(f"unexpected token {token!r} in {self._text!r}")
        return node

    def _or_expr(self) -> Any:
        # OR has the lowest precedence: it collects AND-groups.
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._next()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else OrNode(tuple(operands))

    def _and_expr(self) -> Any:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._next()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else AndNode(tuple(operands))

    def _primary(self) -> Any:
        token = self._next()
        if token == "(":
            node = self._or_expr()
            closing = self._peek()
            if closing != ")":
                raise SpdxSyntaxError(f"missing ')' in {self._text!r}")
            self._next()
            return node
        if token == ")":
            raise SpdxSyntaxError(f"unexpected ')' in {self._text!r}")
        if token in _OPERATORS:
            raise SpdxSyntaxError(f"operator {token!r} is missing an operand in {self._text!r}")
        return self._license(token)

    def _license(self, token: str) -> LicenseNode:
        if not _LICENSE_RE.match(token):
            raise SpdxSyntaxError(f"invalid license id {token!r} in {self._text!r}")
        or_later = token.endswith("+")
        license_id = token[:-1] if or_later else token
        if license_id not in KNOWN_LICENSES:
            raise SpdxSyntaxError(f"unknown license id {license_id!r} in {self._text!r}")
        exception = None
        if self._peek() == "WITH":
            self._next()
            exception_token = self._next()
            if exception_token not in KNOWN_EXCEPTIONS:
                raise SpdxSyntaxError(
                    f"unknown license exception {exception_token!r} in {self._text!r}"
                )
            exception = exception_token
        return LicenseNode(license_id, or_later, exception)


def parseSpdxExpression(text: object) -> Any:
    """Parse an SPDX license expression into a :class:`LicenseNode` / AND / OR tree.

    Raises:
        SpdxSyntaxError: For empty, malformed, or unknown input (fail-closed).
        TypeError: When ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression must not be empty")
    tokens = _tokenize(text)
    return _Parser(tokens, text).parse()


#: Evaluation rank: lower is better.  OR picks the best operand, AND the worst.
_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}


def _leaf_decision(
    node: LicenseNode,
    allowlist: frozenset[str],
    denylist: frozenset[str],
    copyleft: frozenset[str],
) -> str:
    # Denylist beats everything; copyleft always needs review; anything not
    # explicitly allowed is denied (fail-closed).
    if node.license_id in denylist:
        return DENY
    if node.license_id in copyleft:
        return REVIEW
    if node.license_id in allowlist:
        return ALLOW
    return DENY


def _evaluate_node(
    node: Any,
    allowlist: frozenset[str],
    denylist: frozenset[str],
    copyleft: frozenset[str],
) -> str:
    if isinstance(node, LicenseNode):
        return _leaf_decision(node, allowlist, denylist, copyleft)
    decisions = [_evaluate_node(op, allowlist, denylist, copyleft) for op in node.operands]
    if isinstance(node, OrNode):
        return min(decisions, key=_RANK.__getitem__)
    return max(decisions, key=_RANK.__getitem__)


def evaluateExpression(
    text: object,
    allowlist: Iterable[str],
    denylist: Iterable[str] = (),
    copyleft: Iterable[str] = COPYLEFT_LICENSES,
) -> str:
    """Return ``"allow"``, ``"review"`` or ``"deny"`` for one SPDX expression.

    ``OR`` takes the most favourable operand; ``AND`` takes the least favourable.
    A ``WITH`` exception does not change the decision of its license.

    Raises:
        SpdxSyntaxError: When the expression cannot be parsed.
        TypeError: When a list argument is not a collection of strings.
    """
    node = parseSpdxExpression(text)
    return _evaluate_node(
        node,
        _as_license_set(allowlist, "allowlist"),
        _as_license_set(denylist, "denylist"),
        _as_license_set(copyleft, "copyleft"),
    )


def _as_license_set(value: object, name: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be a collection of license ids")
    items = list(value)
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise TypeError(f"{name} must contain only non-empty strings")
    return frozenset(item.strip() for item in items)


@dataclass(frozen=True)
class ComponentDecision:
    """Policy outcome for one component.

    ``decision`` is ``"allow"``, ``"deny"`` or ``"review"``; ``reason`` says why.
    """

    name: str
    license: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyResult:
    """All component decisions plus the overall verdict."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        """True only when every component is allowed (empty inventory passes)."""
        return all(item.decision == ALLOW for item in self.decisions)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "decisions": [item.to_dict() for item in self.decisions]}


def _component_decision(
    name: str,
    license_text: str,
    allowlist: frozenset[str],
    denylist: frozenset[str],
    copyleft: frozenset[str],
) -> ComponentDecision:
    try:
        node = parseSpdxExpression(license_text)
    except SpdxSyntaxError as error:
        # Fail-closed: an expression we cannot read is never allowed.
        return ComponentDecision(name, license_text, DENY, f"malformed license expression: {error}")
    decision = _evaluate_node(node, allowlist, denylist, copyleft)
    reasons = {
        ALLOW: "license is allowed by policy",
        REVIEW: "copyleft license requires review",
        DENY: "license is denied by policy or not on the allowlist",
    }
    return ComponentDecision(name, license_text, decision, reasons[decision])


def evaluatePolicy(
    components: object,
    allowlist: Iterable[str],
    denylist: Iterable[str] = (),
    copyleft: Iterable[str] = COPYLEFT_LICENSES,
) -> PolicyResult:
    """Evaluate a dependency inventory against the license policy.

    Each component is a mapping with a non-empty string ``name`` and a string
    ``license`` SPDX expression.  Malformed expressions are reported as
    ``"deny"`` decisions rather than raised.

    Raises:
        TypeError: When ``components`` is not a list or tuple, a component is
            not a mapping, or a policy list is not a collection of strings.
        ValueError: When a component lacks a non-empty string ``name`` or a
            string ``license``.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    allowed = _as_license_set(allowlist, "allowlist")
    denied = _as_license_set(denylist, "denylist")
    review = _as_license_set(copyleft, "copyleft")
    decisions: list[ComponentDecision] = []
    for index, component in enumerate(components):
        if not isinstance(component, Mapping):
            raise TypeError(f"components[{index}] must be a mapping")
        name = component.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"components[{index}].name must be a non-empty string")
        license_text = component.get("license")
        if not isinstance(license_text, str):
            raise ValueError(f"components[{index}].license must be a string")
        decisions.append(
            _component_decision(name.strip(), license_text, allowed, denied, review)
        )
    return PolicyResult(tuple(decisions))
