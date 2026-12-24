"""SPDX license expression evaluator and dependency license policy gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "LicenseExpressionError",
    "LicensePolicy",
    "ComponentDecision",
    "GateResult",
    "parse_expression",
    "evaluate_expression",
    "evaluate_components",
]


class LicenseExpressionError(ValueError):
    """Raised for malformed SPDX expressions or unknown operators."""


_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|([A-Za-z0-9][A-Za-z0-9.\-]*\+?)|(\S))")
_OPERATORS = ("AND", "OR", "WITH")


@dataclass(frozen=True)
class License:
    id: str


@dataclass(frozen=True)
class With:
    license: str
    exception: str


@dataclass(frozen=True)
class And:
    left: object
    right: object


@dataclass(frozen=True)
class Or:
    left: object
    right: object


def _tokenize(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str):
        raise LicenseExpressionError("expression must be a string")
    tokens: list[tuple[str, str]] = []
    pos = 0
    stripped = text.rstrip()
    while pos < len(stripped):
        m = _TOKEN_RE.match(stripped, pos)
        if not m:
            break
        pos = m.end()
        if m.group(1):
            tokens.append(("(", "("))
        elif m.group(2):
            tokens.append((")", ")"))
        elif m.group(3):
            word = m.group(3)
            if word in _OPERATORS:
                tokens.append(("op", word))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionError(f"operator must be upper case: {word!r}")
            else:
                tokens.append(("id", word))
        else:
            raise LicenseExpressionError(f"unexpected character {m.group(4)!r}")
    if not tokens:
        raise LicenseExpressionError("empty expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise LicenseExpressionError("unexpected end of expression")
        self.i += 1
        return tok

    def parse(self):
        node = self.or_expr()
        tok = self.peek()
        if tok is not None:
            raise LicenseExpressionError(f"unexpected token {tok[1]!r}")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == ("op", "OR"):
            self.next()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self):
        node = self.primary()
        while self.peek() == ("op", "AND"):
            self.next()
            node = And(node, self.primary())
        return node

    def primary(self):
        kind, value = self.next()
        if kind == "(":
            node = self.or_expr()
            if self.next()[0] != ")":
                raise LicenseExpressionError("expected ')'")
            return node
        if kind == "id":
            if self.peek() == ("op", "WITH"):
                self.next()
                kind2, exc = self.next()
                if kind2 != "id" or exc.endswith("+"):
                    raise LicenseExpressionError("WITH requires an exception identifier")
                return With(value, exc)
            return License(value)
        raise LicenseExpressionError(f"unexpected token {value!r}")


def parse_expression(text: str):
    """Parse an SPDX expression into an AST (recursive descent)."""
    return _Parser(_tokenize(text)).parse()


@dataclass(frozen=True)
class LicensePolicy:
    allowlist: frozenset = frozenset()
    denylist: frozenset = frozenset()
    copyleft_review: frozenset = frozenset()

    def __post_init__(self) -> None:
        for name in ("allowlist", "denylist", "copyleft_review"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise ValueError(f"{name} must be a collection of identifiers")
            object.__setattr__(self, name, frozenset(str(v).lower() for v in value))


_ALLOWED, _REVIEW, _UNLISTED, _DENIED = 0, 1, 2, 3
_LABELS = {_ALLOWED: "allowed", _REVIEW: "review", _UNLISTED: "unlisted", _DENIED: "denied"}


def _atom_rank(keys: Sequence[str], policy: LicensePolicy) -> int:
    lowered = [k.lower() for k in keys]
    if any(k in policy.denylist for k in lowered):
        return _DENIED
    if any(k in policy.copyleft_review for k in lowered):
        return _REVIEW
    if any(k in policy.allowlist for k in lowered):
        return _ALLOWED
    return _UNLISTED


def _rank(node, policy: LicensePolicy) -> int:
    if isinstance(node, License):
        keys = [node.id]
        if node.id.endswith("+"):
            keys.append(node.id[:-1])
        return _atom_rank(keys, policy)
    if isinstance(node, With):
        # Full "X WITH Y" entry wins; denial of base license still applies.
        combined = f"{node.license} WITH {node.exception}"
        base = _atom_rank([node.license], policy)
        if combined.lower() in policy.denylist:
            return _DENIED
        if combined.lower() in policy.copyleft_review:
            return max(_REVIEW, base) if base == _DENIED else _REVIEW
        if combined.lower() in policy.allowlist:
            return base if base == _DENIED else _ALLOWED
        return base
    if isinstance(node, And):
        return max(_rank(node.left, policy), _rank(node.right, policy))
    if isinstance(node, Or):
        return min(_rank(node.left, policy), _rank(node.right, policy))
    raise LicenseExpressionError("unknown expression node")


def evaluate_expression(expression: str, policy: LicensePolicy) -> str:
    """Return 'allowed', 'review', 'unlisted' or 'denied' for an expression.

    AND takes the worst outcome of its operands, OR the best.
    """
    return _LABELS[_rank(parse_expression(expression), policy)]


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str
    license: str
    decision: str  # "pass", "review" or "fail"
    reason: str


@dataclass
class GateResult:
    decisions: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(d.decision == "pass" for d in self.decisions)

    @property
    def failed(self) -> bool:
        return any(d.decision == "fail" for d in self.decisions)


_REASONS = {
    "allowed": ("pass", "license satisfies allowlist"),
    "review": ("review", "copyleft license requires review"),
    "unlisted": ("fail", "license is not on the allowlist"),
    "denied": ("fail", "license is on the denylist"),
}


def evaluate_components(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateResult:
    """Decide each component ({'name', 'version', 'license'}) against the policy.

    Components with a missing or malformed license fail; they never pass silently.
    """
    result = GateResult()
    for comp in components:
        name = str(comp.get("name", ""))
        version = str(comp.get("version", ""))
        lic = comp.get("license")
        if not isinstance(lic, str) or not lic.strip():
            result.decisions.append(
                ComponentDecision(name, version, "", "fail", "missing license expression")
            )
            continue
        try:
            label = evaluate_expression(lic, policy)
        except LicenseExpressionError as exc:
            result.decisions.append(
                ComponentDecision(name, version, lic, "fail", f"invalid expression: {exc}")
            )
            continue
        decision, reason = _REASONS[label]
        result.decisions.append(ComponentDecision(name, version, lic, decision, reason))
    return result
