"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

Expressions are parsed by a recursive-descent parser with the grammar::

    expression := and_expr ( "OR" and_expr )*
    and_expr   := with_expr ( "AND" with_expr )*
    with_expr  := primary ( "WITH" exception_id )?
    primary    := license_id | "(" expression ")"

``AND`` binds tighter than ``OR``, parentheses group, and ``WITH`` applies to
a simple license identifier only.  Operators are recognised case-insensitively
and identifiers match case-insensitively.  Anything else (unknown operators,
stray characters, unbalanced parentheses, dangling operators) raises
:class:`SpdxSyntaxError`; the parser never guesses.

Policy decisions are made per license:

1. If the whole ``<id> WITH <exception>`` text is named on any policy list, that
   entry decides.  This lets a policy allow one specific combination although
   the base license is denied.
2. Otherwise the base license id decides: on the denylist, or on no list at all,
   means ``deny``; on the review list means ``review``; on the allowlist means
   ``allow``.  When several lists name the same id the most severe applies, so
   the denylist wins over the others.

Combining operands: ``OR`` takes the best outcome of its operands (least
restrictive) and ``AND`` takes the worst (most restrictive).  The order is
``allow`` < ``review`` < ``deny``.

:func:`evaluate_inventory` judges each component on its own.  A component with
a missing, malformed or unparseable license is denied with a reason, and the
remaining components are still judged.  The gate passes only when every
component is ``allow``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "SpdxSyntaxError",
    "LicenseRef",
    "And",
    "Or",
    "Node",
    "LicensePolicy",
    "LeafResult",
    "Evaluation",
    "ComponentDecision",
    "GateResult",
    "parse_spdx",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_MAX_DEPTH = 64

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<lparen>\()
      | (?P<rparen>\))
      | (?P<word>[A-Za-z0-9][A-Za-z0-9.\-:]*\+?)
    )
    """,
    re.VERBOSE,
)
_OPERATORS = {"AND", "OR", "WITH"}


class SpdxSyntaxError(ValueError):
    """Raised for any malformed SPDX expression, including unknown operators."""


@dataclass(frozen=True)
class LicenseRef:
    """A single license identifier, optionally qualified by a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def text(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    operands: tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    operands: tuple["Node", ...]


Node = Union[LicenseRef, And, Or]


@dataclass(frozen=True)
class _Token:
    kind: str  # "lparen", "rparen", "word", "op"
    value: str
    pos: int


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    end = len(expression)
    while pos < end:
        if expression[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(expression, pos)
        if match is None or match.end() == pos:
            raise SpdxSyntaxError(
                f"unexpected character {expression[pos]!r} at position {pos}"
            )
        if match.group("lparen"):
            tokens.append(_Token("lparen", "(", pos))
        elif match.group("rparen"):
            tokens.append(_Token("rparen", ")", pos))
        else:
            word = match.group("word")
            if word.upper() in _OPERATORS:
                tokens.append(_Token("op", word.upper(), pos))
            else:
                tokens.append(_Token("word", word, pos))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, expression: str) -> None:
        self._expression = expression
        self._tokens = _tokenize(expression)
        self._index = 0
        self._depth = 0

    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expression_rule()
        if self._index != len(self._tokens):
            tok = self._tokens[self._index]
            raise SpdxSyntaxError(
                f"unexpected {self._describe(tok)} at position {tok.pos}"
            )
        return node

    @staticmethod
    def _describe(tok: _Token) -> str:
        if tok.kind == "op":
            return f"operator {tok.value}"
        if tok.kind == "word":
            return f"identifier {tok.value!r}"
        return f"token {tok.value!r}"

    def _peek(self) -> _Token | None:
        if self._index < len(self._tokens):
            return self._tokens[self._index]
        return None

    def _advance(self) -> _Token:
        tok = self._tokens[self._index]
        self._index += 1
        return tok

    def _end_of_input(self, wanted: str) -> SpdxSyntaxError:
        return SpdxSyntaxError(f"expected {wanted} but expression ended")

    def _expression_rule(self) -> Node:
        self._depth += 1
        if self._depth > _MAX_DEPTH:
            raise SpdxSyntaxError(f"expression nested deeper than {_MAX_DEPTH} levels")
        try:
            operands = [self._and_rule()]
            while (tok := self._peek()) is not None and tok.kind == "op" and tok.value == "OR":
                self._advance()
                operands.append(self._and_rule())
            return operands[0] if len(operands) == 1 else Or(tuple(operands))
        finally:
            self._depth -= 1

    def _and_rule(self) -> Node:
        operands = [self._with_rule()]
        while (tok := self._peek()) is not None and tok.kind == "op" and tok.value == "AND":
            self._advance()
            operands.append(self._with_rule())
        return operands[0] if len(operands) == 1 else And(tuple(operands))

    def _with_rule(self) -> Node:
        tok = self._peek()
        if tok is not None and tok.kind == "word":
            self._advance()
            nxt = self._peek()
            if nxt is not None and nxt.kind == "op" and nxt.value == "WITH":
                self._advance()
                exc = self._peek()
                if exc is None:
                    raise self._end_of_input("exception identifier after WITH")
                if exc.kind != "word":
                    raise SpdxSyntaxError(
                        f"expected exception identifier after WITH, got {self._describe(exc)}"
                    )
                self._advance()
                return LicenseRef(tok.value, exc.value)
            return LicenseRef(tok.value)
        if tok is not None and tok.kind == "lparen":
            self._advance()
            inner = self._expression_rule()
            closing = self._peek()
            if closing is None:
                raise SpdxSyntaxError("missing ')' before end of expression")
            if closing.kind != "rparen":
                raise SpdxSyntaxError(
                    f"expected ')' at position {closing.pos}, got {self._describe(closing)}"
                )
            self._advance()
            return inner
        if tok is None:
            raise self._end_of_input("license identifier or '('")
        raise SpdxSyntaxError(
            f"expected license identifier or '(' at position {tok.pos}, got {self._describe(tok)}"
        )


def parse_spdx(expression: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for anything that is not a well-formed
    expression.
    """
    if not isinstance(expression, str):
        raise SpdxSyntaxError(
            f"license expression must be a string, got {type(expression).__name__}"
        )
    return _Parser(expression).parse()


def _normalize(text: str) -> str:
    return " ".join(text.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review list of SPDX ids.

    Entries may be plain ids (``"MIT"``) or whole ``WITH`` combinations
    (``"GPL-2.0-only WITH Classpath-exception-2.0"``). Matching ignores case.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed", frozenset(_normalize(x) for x in self.allowed))
        object.__setattr__(self, "denied", frozenset(_normalize(x) for x in self.denied))
        object.__setattr__(self, "review", frozenset(_normalize(x) for x in self.review))

    def listed(self, key: str) -> str | None:
        """Return the decision of the list naming ``key``, or ``None`` if none does.

        When several lists name the key, the most severe decision wins.
        """
        norm = _normalize(key)
        if norm in self.denied:
            return DENY
        if norm in self.review:
            return REVIEW
        if norm in self.allowed:
            return ALLOW
        return None


@dataclass(frozen=True)
class LeafResult:
    text: str
    decision: str
    reason: str


@dataclass(frozen=True)
class Evaluation:
    expression: str
    decision: str
    leaves: tuple[LeafResult, ...]


def _decide_leaf(leaf: LicenseRef, policy: LicensePolicy) -> LeafResult:
    if leaf.exception is not None:
        whole = leaf.text()
        decision = policy.listed(whole)
        if decision is not None:
            return LeafResult(whole, decision, f"{whole} is listed as {decision}")
    decision = policy.listed(leaf.license_id)
    if decision is None:
        return LeafResult(leaf.text(), DENY, f"{leaf.text()} is not on any policy list")
    return LeafResult(leaf.text(), decision, f"{leaf.text()} is listed as {decision}")


def _walk(node: Node, policy: LicensePolicy, leaves: list[LeafResult]) -> str:
    if isinstance(node, LicenseRef):
        result = _decide_leaf(node, policy)
        leaves.append(result)
        return result.decision
    outcomes = [_walk(op, policy, leaves) for op in node.operands]
    if isinstance(node, Or):
        return min(outcomes, key=_RANK.__getitem__)
    return max(outcomes, key=_RANK.__getitem__)


def evaluate_expression(expression: str, policy: LicensePolicy) -> Evaluation:
    """Parse and judge one SPDX expression. Raises :class:`SpdxSyntaxError`."""
    node = parse_spdx(expression)
    leaves: list[LeafResult] = []
    decision = _walk(node, policy, leaves)
    return Evaluation(expression=expression, decision=decision, leaves=tuple(leaves))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    decision: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    passed: bool
    decisions: tuple[ComponentDecision, ...]

    def count(self, decision: str) -> int:
        return sum(1 for d in self.decisions if d.decision == decision)


def _judge_component(component: Mapping[str, Any], policy: LicensePolicy) -> ComponentDecision:
    name_raw = component.get("name")
    name = str(name_raw) if name_raw not in (None, "") else "<unnamed>"
    version_raw = component.get("version")
    version = None if version_raw in (None, "") else str(version_raw)
    license_value = component.get("license")

    def denied(reason: str) -> ComponentDecision:
        return ComponentDecision(name, version, license_value, DENY, reason)

    if license_value is None or (isinstance(license_value, str) and not license_value.strip()):
        return denied("missing license")
    try:
        evaluation = evaluate_expression(license_value, policy)
    except SpdxSyntaxError as exc:
        return denied(f"malformed license expression {license_value!r}: {exc}")

    if evaluation.decision == ALLOW:
        reason = f"all licenses allowed: {license_value}"
    else:
        reason = "; ".join(
            leaf.reason for leaf in evaluation.leaves if leaf.decision == evaluation.decision
        )
    return ComponentDecision(name, version, license_value, evaluation.decision, reason)


def evaluate_inventory(
    components: Iterable[Mapping[str, Any]], policy: LicensePolicy
) -> GateResult:
    """Judge every component independently and decide whether the gate passes.

    Each component mapping has ``name``, optional ``version`` and ``license``.
    The gate passes only if every component is ``allow``; ``review`` and
    ``deny`` both fail it.
    """
    decisions = tuple(_judge_component(c, policy) for c in components)
    passed = all(d.decision == ALLOW for d in decisions)
    return GateResult(passed=passed, decisions=decisions)
