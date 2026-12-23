"""SPDX license expression evaluation and dependency license policy checks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping, Sequence

class LicenseExpressionError(ValueError):
    """Raised when an SPDX license expression is malformed or unsupported."""

@dataclass(frozen=True)
class License:
    identifier: str
    exception: str | None = None

@dataclass(frozen=True)
class And:
    left: Any
    right: Any

@dataclass(frozen=True)
class Or:
    left: Any
    right: Any

Token = tuple[str, str]

_TOKEN_RE = re.compile(r"\s+|[()]|[^\s()]+")
_OPERATORS = {"AND", "OR", "WITH"}

def _tokens(expression: str) -> list[Token]:
    if not isinstance(expression, str) or not expression.strip():
        raise LicenseExpressionError("license expression must be a non-empty string")

    result: list[Token] = []
    position = 0
    for match in _TOKEN_RE.finditer(expression):
        if match.start() != position:
            raise LicenseExpressionError(
                f"invalid character at position {position}: {expression[position]!r}"
            )
        value = match.group()
        position = match.end()
        if value.isspace():
            continue
        if value in ("(", ")"):
            result.append((value, value))
        elif value in _OPERATORS:
            result.append((value, value))
        elif value.upper() in _OPERATORS:
            raise LicenseExpressionError(
                f"SPDX operators must be uppercase: {value!r}"
            )
        else:
            result.append(("IDENTIFIER", value))

    if position != len(expression):
        raise LicenseExpressionError(
            f"invalid character at position {position}: {expression[position]!r}"
        )
    return result

class _Parser:
    def __init__(self, expression: str) -> None:
        self.tokens = _tokens(expression)
        self.index = 0

    def current(self) -> Token | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]

    def accept(self, kind: str) -> bool:
        token = self.current()
        if token is not None and token[0] == kind:
            self.index += 1
            return True
        return False

    def expect(self, kind: str) -> Token:
        token = self.current()
        if token is None:
            raise LicenseExpressionError(f"expected {kind}, found end of expression")
        if token[0] != kind:
            raise LicenseExpressionError(
                f"expected {kind}, found {token[1]!r}"
            )
        self.index += 1
        return token

    def parse(self) -> Any:
        node = self.parse_or()
        if self.current() is not None:
            token = self.current()
            raise LicenseExpressionError(
                f"unexpected token {token[1]!r}; expected end of expression"
            )
        return node

    def parse_or(self) -> Any:
        node = self.parse_and()
        while self.accept("OR"):
            node = Or(node, self.parse_and())
        return node

    def parse_and(self) -> Any:
        node = self.parse_primary()
        while self.accept("AND"):
            node = And(node, self.parse_primary())
        return node

    def parse_primary(self) -> Any:
        if self.accept("("):
            node = self.parse_or()
            self.expect(")")
            return node

        token = self.current()
        if token is None:
            raise LicenseExpressionError("expected a license identifier")
        if token[0] != "IDENTIFIER":
            raise LicenseExpressionError(
                f"expected a license identifier, found {token[1]!r}"
            )

        self.index += 1
        exception = None
        if self.accept("WITH"):
            exception = self.expect("IDENTIFIER")[1]
        return License(token[1], exception)

def parse_spdx_expression(expression: str) -> Any:
    """Parse an SPDX expression into ``License``, ``And``, and ``Or`` nodes."""
    return _Parser(expression).parse()

def _evaluate(node: Any, allowed: set[str], exceptions: set[str]) -> bool:
    if isinstance(node, License):
        return node.identifier in allowed and (
            node.exception is None or node.exception in exceptions
        )
    if isinstance(node, And):
        return _evaluate(node.left, allowed, exceptions) and _evaluate(
            node.right, allowed, exceptions
        )
    if isinstance(node, Or):
        return _evaluate(node.left, allowed, exceptions) or _evaluate(
            node.right, allowed, exceptions
        )
    raise TypeError(f"unsupported SPDX node: {type(node).__name__}")

def evaluate_spdx_expression(
    expression: str,
    allowed_licenses: Iterable[str],
    allowed_exceptions: Iterable[str] = (),
) -> bool:
    """Return whether an expression can be satisfied by the supplied allowlists."""
    return _evaluate(
        parse_spdx_expression(expression),
        set(allowed_licenses),
        set(allowed_exceptions),
    )

@dataclass(frozen=True)
class LicensePolicy:
    """License policy applied to every dependency component."""

    allowlist: frozenset[str] = frozenset()
    denylist: frozenset[str] = frozenset()
    copyleft_review: frozenset[str] = frozenset()
    allowed_exceptions: frozenset[str] = frozenset()

    def __init__(
        self,
        allowlist: Iterable[str] = (),
        denylist: Iterable[str] = (),
        copyleft_review: Iterable[str] = (),
        allowed_exceptions: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowlist", frozenset(allowlist))
        object.__setattr__(self, "denylist", frozenset(denylist))
        object.__setattr__(self, "copyleft_review", frozenset(copyleft_review))
        object.__setattr__(self, "allowed_exceptions", frozenset(allowed_exceptions))

@dataclass(frozen=True)
class ComponentDecision:
    name: str
    license_expression: str
    allowed: bool
    reason: str

@dataclass(frozen=True)
class PolicyReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(decision.allowed for decision in self.decisions)

    @property
    def failed(self) -> bool:
        return not self.passed

def _component_values(component: Any) -> tuple[str, str]:
    if isinstance(component, Mapping):
        name = component.get("name") or component.get("component")
        expression = (
            component.get("license_expression")
            or component.get("license")
            or component.get("licenses")
        )
    else:
        name = getattr(component, "name", None)
        expression = getattr(component, "license_expression", None)
        if expression is None:
            expression = getattr(component, "license", None)

    if not isinstance(name, str) or not name:
        raise ValueError("each component must have a non-empty name")
    if not isinstance(expression, str) or not expression:
        raise ValueError(f"component {name!r} must have a license expression")
    return name, expression

def _leaf_licenses(node: Any) -> list[License]:
    if isinstance(node, License):
        return [node]
    if isinstance(node, (And, Or)):
        return _leaf_licenses(node.left) + _leaf_licenses(node.right)
    raise TypeError(f"unsupported SPDX node: {type(node).__name__}")

def evaluate_inventory(
    components: Iterable[Any],
    policy: LicensePolicy,
) -> PolicyReport:
    """Evaluate dependency components and return a decision for each component.

    Malformed expressions are denied rather than propagated as an approval.
    """
    decisions: list[ComponentDecision] = []

    for component in components:
        name, expression = _component_values(component)
        try:
            tree = parse_spdx_expression(expression)
        except LicenseExpressionError as error:
            decisions.append(
                ComponentDecision(name, expression, False, f"invalid expression: {error}")
            )
            continue

        licenses = _leaf_licenses(tree)
        identifiers = {item.identifier for item in licenses}
        exceptions = {
            item.exception for item in licenses if item.exception is not None
        }

        denied = identifiers & policy.denylist
        if denied:
            decisions.append(
                ComponentDecision(
                    name, expression, False,
                    f"denied license(s): {', '.join(sorted(denied))}",
                )
            )
            continue

        review = identifiers & policy.copyleft_review
        if review:
            decisions.append(
                ComponentDecision(
                    name, expression, False,
                    f"copyleft review required: {', '.join(sorted(review))}",
                )
            )
            continue

        if policy.allowlist and not evaluate_spdx_expression(
            expression, policy.allowlist, policy.allowed_exceptions
        ):
            missing = identifiers - policy.allowlist
            decisions.append(
                ComponentDecision(
                    name, expression, False,
                    f"license not allowed: {', '.join(sorted(missing or identifiers))}",
                )
            )
            continue

        unapproved_exceptions = exceptions - policy.allowed_exceptions
        if unapproved_exceptions:
            decisions.append(
                ComponentDecision(
                    name, expression, False,
                    "exception not allowed: "
                    + ", ".join(sorted(unapproved_exceptions)),
                )
            )
            continue

        decisions.append(ComponentDecision(name, expression, True, "allowed"))

    return PolicyReport(tuple(decisions))

def check_license_policy(
    components: Iterable[Any],
    *,
    allowlist: Iterable[str] = (),
    denylist: Iterable[str] = (),
    copyleft_review: Iterable[str] = (),
    allowed_exceptions: Iterable[str] = (),
) -> PolicyReport:
    """Convenience wrapper for evaluating an inventory against a policy."""
    return evaluate_inventory(
        components,
        LicensePolicy(
            allowlist=allowlist,
            denylist=denylist,
            copyleft_review=copyleft_review,
            allowed_exceptions=allowed_exceptions,
        ),
    )

evaluate_components = evaluate_inventory
