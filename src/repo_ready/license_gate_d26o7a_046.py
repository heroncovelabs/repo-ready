"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_spdx_expression` turns an SPDX license
expression into a tree with a recursive-descent parser.  Grammar (``AND``
binds tighter than ``OR``, parentheses group, ``WITH`` attaches an exception
to a single license identifier)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := atom ( "AND" atom )*
    atom       := "(" expression ")" | license_id [ "WITH" exception_id ]

Operators are upper-case words.  Any other operator-like word (``XOR``,
``and``, ``NOT`` ...) and any malformed input raises :class:`SpdxSyntaxError`,
so the gate fails closed.

:func:`evaluate_spdx_expression` evaluates a parsed expression against a
predicate that says whether a single license is acceptable.  ``AND`` needs all
operands acceptable, ``OR`` needs any operand acceptable.

:func:`evaluate_inventory` checks a component inventory against a
:class:`LicensePolicy` (allowlist, denylist and copyleft review) and returns a
report with one decision per component:

- ``"pass"``: the expression is acceptable under every policy rule;
- ``"review"``: the expression can only be satisfied with a copyleft license;
- ``"fail"``: denied, outside the allowlist, missing or malformed.

The gate ``passed`` flag is true only when no component fails or needs review.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional, Union

__all__ = [
    "COPYLEFT_LICENSES",
    "DECISIONS",
    "LicensePolicy",
    "SpdxCompound",
    "SpdxLicense",
    "SpdxSyntaxError",
    "evaluate_component",
    "evaluate_inventory",
    "evaluate_spdx_expression",
    "parse_spdx_expression",
]

DECISIONS = ("pass", "review", "fail")

COPYLEFT_LICENSES = frozenset(
    {
        "agpl-1.0",
        "agpl-3.0",
        "cddl-1.0",
        "cddl-1.1",
        "epl-1.0",
        "epl-2.0",
        "eupl-1.2",
        "gpl-2.0",
        "gpl-3.0",
        "lgpl-2.0",
        "lgpl-2.1",
        "lgpl-3.0",
        "mpl-1.1",
        "mpl-2.0",
    }
)

_OPERATORS = ("AND", "OR", "WITH")
_RESERVED_WORDS = frozenset({"AND", "OR", "WITH", "NOT", "XOR", "NAND", "NOR"})
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-+:]*")


class SpdxSyntaxError(ValueError):
    """Raised for malformed SPDX expressions and unknown operators."""


@dataclass(frozen=True)
class SpdxLicense:
    """A single license identifier with an optional ``WITH`` exception."""

    license_id: str
    exception: Optional[str] = None


@dataclass(frozen=True)
class SpdxCompound:
    """An ``AND`` or ``OR`` node over two or more operands."""

    operator: str
    operands: tuple


Node = Union[SpdxLicense, SpdxCompound]


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char in "()":
            tokens.append((char, char))
            pos += 1
        else:
            match = _WORD_RE.match(text, pos)
            if match is None:
                raise SpdxSyntaxError(f"invalid character {char!r} at offset {pos}")
            tokens.append(("WORD", match.group()))
            pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._index = 0

    def _peek(self) -> Optional[tuple[str, str]]:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> tuple[str, str]:
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _describe(self, token: Optional[tuple[str, str]]) -> str:
        return "end of expression" if token is None else repr(token[1])

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._or_expr()
        token = self._peek()
        if token is not None:
            raise SpdxSyntaxError(f"unexpected {self._describe(token)}")
        return node

    def _or_expr(self) -> Node:
        operands = [self._and_expr()]
        while self._is_operator("OR"):
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else SpdxCompound("OR", tuple(operands))

    def _and_expr(self) -> Node:
        operands = [self._atom()]
        while self._is_operator("AND"):
            self._advance()
            operands.append(self._atom())
        return operands[0] if len(operands) == 1 else SpdxCompound("AND", tuple(operands))

    def _atom(self) -> Node:
        token = self._peek()
        if token is not None and token[0] == "(":
            self._advance()
            node = self._or_expr()
            closing = self._peek()
            if closing is None or closing[0] != ")":
                raise SpdxSyntaxError(f"expected ')', got {self._describe(closing)}")
            self._advance()
            return node
        license_id = self._identifier("license identifier")
        exception = None
        if self._is_operator("WITH"):
            self._advance()
            exception = self._identifier("exception identifier")
        return SpdxLicense(license_id, exception)

    def _identifier(self, what: str) -> str:
        token = self._peek()
        if token is None or token[0] != "WORD":
            raise SpdxSyntaxError(f"expected {what}, got {self._describe(token)}")
        word = token[1]
        if word in _OPERATORS:
            raise SpdxSyntaxError(f"expected {what}, got operator {word!r}")
        if word.upper() in _RESERVED_WORDS:
            raise SpdxSyntaxError(f"unknown operator {word!r}")
        self._advance()
        return word

    def _is_operator(self, name: str) -> bool:
        token = self._peek()
        if token is not None and token[0] == "WORD" and token[1] == name:
            return True
        if (
            token is not None
            and token[0] == "WORD"
            and token[1].upper() in _RESERVED_WORDS
            and token[1] not in _OPERATORS
        ):
            raise SpdxSyntaxError(f"unknown operator {token[1]!r}")
        return False


def parse_spdx_expression(expression: str) -> Node:
    """Parse an SPDX license expression into a tree.

    Raises :class:`SpdxSyntaxError` for non-strings, empty input, malformed
    syntax, unbalanced parentheses and unknown or misplaced operators.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(f"license expression must be a string, got {type(expression).__name__}")
    return _Parser(expression).parse()


def evaluate_spdx_expression(
    expression: Union[str, Node], is_acceptable: Callable[[SpdxLicense], bool]
) -> bool:
    """Evaluate an expression: ``AND`` needs all operands, ``OR`` any operand.

    ``is_acceptable`` is called once per license leaf.  A string is parsed
    first, so malformed input raises :class:`SpdxSyntaxError`.
    """
    node = parse_spdx_expression(expression) if isinstance(expression, str) else expression
    return _evaluate(node, is_acceptable)


def _evaluate(node: Node, is_acceptable: Callable[[SpdxLicense], bool]) -> bool:
    if isinstance(node, SpdxLicense):
        return bool(is_acceptable(node))
    results = (_evaluate(operand, is_acceptable) for operand in node.operands)
    return all(results) if node.operator == "AND" else any(results)


def _key(name: str) -> str:
    return name.strip().lower().rstrip("+")


def _family(name: str) -> str:
    key = _key(name)
    for suffix in ("-or-later", "-only"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def _leaf_in(leaf: SpdxLicense, names: frozenset) -> bool:
    base = _key(leaf.license_id)
    if base in names:
        return True
    return leaf.exception is not None and f"{base} with {_key(leaf.exception)}" in names


def _normalise_names(values: Iterable[str], field: str) -> frozenset:
    names = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} entries must be non-empty strings, got {value!r}")
        names.add(_key(value))
    return frozenset(names)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review rules.

    ``allowlist`` of ``None`` means no allowlist is enforced; an empty
    allowlist rejects every license.  Entries are case-insensitive SPDX ids,
    optionally written as ``"<id> WITH <exception>"``.
    """

    allowlist: Optional[Iterable[str]] = None
    denylist: Iterable[str] = ()
    copyleft: Iterable[str] = COPYLEFT_LICENSES

    def __post_init__(self) -> None:
        if self.allowlist is not None:
            object.__setattr__(self, "allowlist", _normalise_names(self.allowlist, "allowlist"))
        object.__setattr__(self, "denylist", _normalise_names(self.denylist, "denylist"))
        object.__setattr__(self, "copyleft", frozenset(_family(n) for n in _normalise_names(self.copyleft, "copyleft")))


def _record_license(record: Mapping) -> Any:
    if "license" in record:
        return record["license"]
    return record.get("license_expression")


def evaluate_component(record: Mapping, policy: LicensePolicy) -> dict:
    """Return the decision for one component record."""
    name = record.get("name")
    version = record.get("version")
    expression = _record_license(record)
    decision: dict = {
        "name": "" if name is None else str(name),
        "version": "" if version is None else str(version),
        "license": expression,
    }

    if expression is None or (isinstance(expression, str) and not expression.strip()):
        decision.update(decision="fail", reasons=["missing license"])
        return decision
    try:
        node = parse_spdx_expression(expression)
    except SpdxSyntaxError as error:
        decision.update(decision="fail", reasons=[f"malformed license expression: {error}"])
        return decision

    failures = []
    reviews = []
    if not _evaluate(node, lambda leaf: not _leaf_in(leaf, policy.denylist)):
        failures.append("license is denied by denylist")
    if policy.allowlist is not None and not _evaluate(
        node, lambda leaf: _leaf_in(leaf, policy.allowlist)
    ):
        failures.append("license is not in allowlist")
    if not _evaluate(node, lambda leaf: _family(leaf.license_id) not in policy.copyleft):
        reviews.append("copyleft license requires review")

    if failures:
        status = "fail"
    elif reviews:
        status = "review"
    else:
        status = "pass"
    decision.update(decision=status, reasons=failures + reviews)
    return decision


def evaluate_inventory(components: Any, policy: Optional[LicensePolicy] = None) -> dict:
    """Evaluate a component inventory and return a JSON-ready gate report.

    ``components`` is a sequence of records, or a mapping with a
    ``dependencies`` sequence.  Each record has ``name``, optional ``version``
    and ``license`` (or ``license_expression``).
    """
    if isinstance(components, Mapping):
        components = components.get("dependencies", [])
    if isinstance(components, (str, bytes)) or not isinstance(components, Iterable):
        raise TypeError("components must be a sequence of records or a mapping with 'dependencies'")
    policy = policy if policy is not None else LicensePolicy()

    decisions = [evaluate_component(record, policy) for record in components]
    decisions.sort(key=lambda d: (d["name"], d["version"], str(d["license"])))
    summary = {status: sum(1 for d in decisions if d["decision"] == status) for status in DECISIONS}
    return {
        "passed": summary["fail"] == 0 and summary["review"] == 0,
        "summary": summary,
        "components": decisions,
    }
