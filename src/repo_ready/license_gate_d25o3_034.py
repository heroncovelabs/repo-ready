"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.  :func:`parse_expression` turns an SPDX expression such
as ``"MIT OR (Apache-2.0 WITH LLVM-exception AND GPL-2.0-only)"`` into a tree
using a recursive-descent parser.  Grammar (``AND`` binds tighter than ``OR``)::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := atom ( "WITH" exception_id )?
    atom       := license_id | "(" expression ")"

Operators are case-sensitive keywords, as SPDX requires.  Any malformed input
raises :class:`SpdxSyntaxError`; unknown operators are never guessed at.

:func:`evaluate_component` decides one component of an inventory against a
:class:`LicensePolicy`; :func:`evaluate_inventory` does this for a list.
Decisions are ``"allow"``, ``"deny"`` or ``"review"``.  Anything that cannot be
proven allowed fails closed: an expression that cannot be parsed is a
``"deny"`` with reason ``"invalid_expression"`` rather than an exception, so a
single bad component cannot abort the whole gate.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = [
    "ALLOW",
    "DENY",
    "REVIEW",
    "ComponentDecision",
    "LicensePolicy",
    "SpdxSyntaxError",
    "evaluate_component",
    "evaluate_expression",
    "evaluate_inventory",
    "parse_expression",
]

ALLOW = "allow"
DENY = "deny"
REVIEW = "review"

#: Keywords are reserved and cannot be used as license identifiers.
_KEYWORDS = frozenset({"AND", "OR", "WITH"})
_LICENSE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*(?::[A-Za-z0-9.\-+]+)?$")
_EXCEPTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-+]*$")
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


class SpdxSyntaxError(ValueError):
    """Raised for any malformed SPDX expression or unknown operator."""


# ---------------------------------------------------------------------------
# AST nodes.  ``License`` is a leaf; ``WithException`` pairs a license with an
# exception; ``And``/``Or`` hold two or more operands.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    license_id: str


@dataclass(frozen=True)
class WithException:
    license_id: str
    exception_id: str


@dataclass(frozen=True)
class And:
    operands: tuple[Any, ...]


@dataclass(frozen=True)
class Or:
    operands: tuple[Any, ...]


def _tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"expression must be a string, got {type(text).__name__}")
    if not text.strip():
        raise SpdxSyntaxError("expression is empty")
    return _TOKEN_RE.findall(text)


class _Parser:
    """Recursive-descent parser over the token list produced by :func:`_tokenize`."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> Any:
        node = self._expression()
        leftover = self._peek()
        if leftover is not None:
            raise SpdxSyntaxError(f"unexpected token {leftover!r} at position {self._pos}")
        return node

    def _expression(self) -> Any:
        operands = [self._and_expr()]
        while self._peek() == "OR":
            self._advance()
            operands.append(self._and_expr())
        return operands[0] if len(operands) == 1 else Or(tuple(operands))

    def _and_expr(self) -> Any:
        operands = [self._with_expr()]
        while self._peek() == "AND":
            self._advance()
            operands.append(self._with_expr())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_expr(self) -> Any:
        atom = self._atom()
        if self._peek() == "WITH":
            self._advance()
            if not isinstance(atom, License):
                raise SpdxSyntaxError("WITH must follow a simple license identifier")
            exception = self._peek()
            if exception is None or exception in ("(", ")") or exception in _KEYWORDS:
                raise SpdxSyntaxError("WITH must be followed by an exception identifier")
            self._advance()
            if not _EXCEPTION_ID_RE.match(exception):
                raise SpdxSyntaxError(f"invalid exception identifier {exception!r}")
            return WithException(atom.license_id, exception)
        return atom

    def _atom(self) -> Any:
        token = self._peek()
        if token is None:
            raise SpdxSyntaxError("unexpected end of expression")
        if token == "(":
            self._advance()
            node = self._expression()
            if self._peek() != ")":
                raise SpdxSyntaxError("missing closing parenthesis")
            self._advance()
            return node
        if token == ")":
            raise SpdxSyntaxError("unexpected ')'")
        if token in _KEYWORDS:
            raise SpdxSyntaxError(f"unexpected operator {token!r}; expected a license identifier")
        self._advance()
        if not _LICENSE_ID_RE.match(token):
            raise SpdxSyntaxError(f"invalid license identifier {token!r}")
        return License(token)


def parse_expression(text: str) -> Any:
    """Parse an SPDX license expression into an AST.

    Raises:
        SpdxSyntaxError: For empty, malformed or unknown-operator input.
    """
    return _Parser(_tokenize(text)).parse()


def _license_ids(node: Any) -> set[str]:
    """Return every license id (and ``id WITH exc`` pair) mentioned in a tree."""
    if isinstance(node, License):
        return {node.license_id}
    if isinstance(node, WithException):
        # The exception is not a license; only the licensed id is reported.
        return {node.license_id}
    ids: set[str] = set()
    for operand in node.operands:
        ids |= _license_ids(operand)
    return ids


def evaluate_expression(node: Any, satisfied: Callable[[str], bool]) -> bool:
    """Return whether an AST is satisfied.

    ``satisfied`` is called with a license id, or with ``"ID WITH EXC"`` for an
    exception clause.  ``AND`` needs every operand, ``OR`` needs one.
    """
    if isinstance(node, License):
        return bool(satisfied(node.license_id))
    if isinstance(node, WithException):
        return bool(satisfied(f"{node.license_id} WITH {node.exception_id}"))
    if isinstance(node, And):
        return all(evaluate_expression(operand, satisfied) for operand in node.operands)
    if isinstance(node, Or):
        return any(evaluate_expression(operand, satisfied) for operand in node.operands)
    raise TypeError(f"unsupported expression node {type(node).__name__}")


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review sets of SPDX license ids.

    Entries are compared exactly.  ``"ID WITH EXC"`` entries apply to that
    exception clause only.  ``copyleft`` licenses yield ``"review"`` unless they
    are also allowed.  A license matching ``denylist`` is always denied.
    """

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft"):
            value = getattr(self, name)
            if not isinstance(value, (set, frozenset, list, tuple)):
                raise TypeError(f"{name} must be a set, frozenset, list or tuple")
            for item in value:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{name} entries must be non-empty strings, got {item!r}")
            object.__setattr__(self, name, frozenset(item.strip() for item in value))


@dataclass(frozen=True)
class ComponentDecision:
    """Decision for one inventory component.

    ``decision`` is ``"allow"``, ``"deny"`` or ``"review"``.  ``reason`` is one
    of ``"allowed"``, ``"denied"``, ``"copyleft_review"``, ``"not_allowed"``,
    ``"missing_license"`` or ``"invalid_expression"``.  ``licenses`` lists the
    license ids found in the expression, sorted.
    """

    name: str
    expression: str
    decision: str
    reason: str
    licenses: tuple[str, ...] = ()
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": self.expression,
            "decision": self.decision,
            "reason": self.reason,
            "licenses": list(self.licenses),
            "message": self.message,
        }


def _check_satisfied(node: Any, policy: LicensePolicy, pass_copyleft: bool) -> bool:
    """Return whether the expression is satisfied by the policy.

    A denylisted clause is never satisfied, so an ``OR`` with a denied branch
    still passes through an allowed branch.  A bare license is satisfied by the
    allowlist; an ``ID WITH EXC`` clause only by its exact allowlist entry, since
    the base license alone does not vouch for the exception.  When
    ``pass_copyleft`` is set, a copyleft license is also treated as satisfied so
    that it reaches review instead of being denied outright.
    """

    def satisfied(clause: str) -> bool:
        base = clause.split(" WITH ", 1)[0]
        if clause in policy.denylist or base in policy.denylist:
            return False
        if clause in policy.allowlist:
            return True
        if " WITH " not in clause and base in policy.allowlist:
            return True
        return pass_copyleft and base in policy.copyleft

    return evaluate_expression(node, satisfied)


def evaluate_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    """Decide one inventory component.

    ``component`` is a mapping with a non-empty string ``name`` and a string
    ``license`` holding an SPDX expression.  Decision rules, in order:

    1. A missing or blank expression is denied (``missing_license``).
    2. A malformed expression is denied (``invalid_expression``).
    3. An expression satisfied by the allowlist (denylisted clauses never
       count) is allowed; if any license in it is copyleft the result is
       ``review`` (``copyleft_review``) instead.
    4. Otherwise, if a denylisted clause appears it is denied (``denied``).
    5. Otherwise the component is denied (``not_allowed``).

    Raises:
        TypeError: When ``component`` is not a mapping.
        ValueError: When ``name`` is missing or blank.
    """
    if not isinstance(component, Mapping):
        raise TypeError(f"component must be a mapping, got {type(component).__name__}")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    name = name.strip()
    raw = component.get("license")
    expression = raw.strip() if isinstance(raw, str) else ""
    if not expression:
        return ComponentDecision(name, "", DENY, "missing_license", message="no license declared")
    try:
        node = parse_expression(expression)
    except SpdxSyntaxError as error:
        return ComponentDecision(
            name, expression, DENY, "invalid_expression", message=str(error)
        )
    licenses = tuple(sorted(_license_ids(node)))
    # Copyleft-only clauses are satisfied for review, so one expression can be
    # both ``review`` (copyleft involved) and otherwise allowed.
    if _check_satisfied(node, policy, pass_copyleft=True):
        copyleft = sorted(
            {base for base in (clause.split(" WITH ", 1)[0] for clause in licenses) if base in policy.copyleft}
        )
        if copyleft:
            return ComponentDecision(
                name, expression, REVIEW, "copyleft_review", licenses,
                message=f"copyleft license {copyleft[0]!r} requires review",
            )
        return ComponentDecision(name, expression, ALLOW, "allowed", licenses)
    denied = sorted(
        clause
        for clause in licenses
        if clause in policy.denylist or clause.split(" WITH ", 1)[0] in policy.denylist
    )
    if denied:
        return ComponentDecision(
            name, expression, DENY, "denied", licenses,
            message=f"denylisted license {denied[0]!r}",
        )
    return ComponentDecision(
        name, expression, DENY, "not_allowed", licenses,
        message="expression is not satisfied by the allowlist",
    )


def evaluate_inventory(
    components: Sequence[Mapping[str, Any]], policy: LicensePolicy
) -> list[ComponentDecision]:
    """Decide every component, preserving input order.

    Raises:
        TypeError: When ``components`` is not a list or tuple, or the policy is
            not a :class:`LicensePolicy`.
    """
    if not isinstance(components, (list, tuple)):
        raise TypeError(f"components must be a list or tuple, got {type(components).__name__}")
    if not isinstance(policy, LicensePolicy):
        raise TypeError("policy must be a LicensePolicy")
    return [evaluate_component(component, policy) for component in components]

