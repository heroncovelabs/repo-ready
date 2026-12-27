"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

* :func:`parse_expression` turns an SPDX license expression such as
  ``"(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"``
  into a small syntax tree using a recursive-descent parser.  Operators are
  ``AND`` (binds tighter), ``OR``, and ``WITH`` (binds a single license id to
  an exception id).  Malformed input raises :class:`LicenseExpressionSyntaxError`;
  operators that are not part of the grammar raise
  :class:`UnknownOperatorError`.  Both derive from :class:`LicenseExpressionError`
  and the gate treats them as denials, never as passes.

* :class:`LicensePolicy` holds three lists: ``allowed``, ``denied`` and
  ``review`` (copyleft review).  Each single license id is decided first:
  ``deny`` when it is on the denied list *or* on no list at all, ``review``
  when it is on the review list, ``allow`` when it is on the allowed list.
  When several lists name the same id the denied list wins, then review.

* For ``<id> WITH <exception>`` the whole string is looked up first.  If no
  list names the whole string, the license id alone decides.

* Expressions are combined with three-valued logic on the ordering
  ``allow < review < deny``: ``OR`` takes the best (lowest) of its operands and
  ``AND`` takes the worst (highest).

* :func:`evaluate_inventory` judges every component of a dependency inventory.
  A component whose license is missing or malformed is denied with a reason and
  the remaining components are still judged.  The gate passes only when every
  component is ``allow``.

Identifiers and list entries match case-insensitively.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "LicenseExpressionError",
    "LicenseExpressionSyntaxError",
    "UnknownOperatorError",
    "License",
    "Compound",
    "Node",
    "LicensePolicy",
    "LeafDecision",
    "EvaluationResult",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "decide_license",
    "evaluate_expression",
    "evaluate_inventory",
]

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

#: Maximum parenthesis nesting accepted; deeper input is rejected fail-closed.
MAX_DEPTH = 64

_OPERATORS = ("AND", "OR", "WITH")
_SYMBOL_OPERATORS = frozenset("&|!,;/<>=~+*")


class LicenseExpressionError(ValueError):
    """Base class for every error raised while parsing a license expression."""


class LicenseExpressionSyntaxError(LicenseExpressionError):
    """The expression is malformed (unbalanced parentheses, dangling operator, ...)."""


class UnknownOperatorError(LicenseExpressionError):
    """The expression uses an operator that is not part of the SPDX grammar."""


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by ``WITH`` an exception id."""

    license_id: str
    exception: str | None = None

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class Compound:
    """``AND`` or ``OR`` over two or more operands."""

    operator: str  # "AND" or "OR"
    operands: tuple["Node", ...]

    def __str__(self) -> str:
        sep = f" {self.operator} "
        return "(" + sep.join(str(o) for o in self.operands) + ")"


Node = Union[License, Compound]


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Token:
    kind: str  # ID, AND, OR, WITH, LPAREN, RPAREN
    value: str
    pos: int


def _is_id_start(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum())


def _is_id_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in ".-")


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(_Token("LPAREN", ch, i))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Token("RPAREN", ch, i))
            i += 1
            continue
        if _is_id_start(ch):
            start = i
            i += 1
            while i < n and _is_id_char(text[i]):
                i += 1
            if i < n and text[i] == "+":
                i += 1
            word = text[start:i]
            if word in _OPERATORS:
                tokens.append(_Token(word, word, start))
            elif word.upper() in _OPERATORS:
                raise LicenseExpressionSyntaxError(
                    f"operator {word!r} at position {start} must be upper case"
                )
            else:
                tokens.append(_Token("ID", word, start))
            continue
        if ch in _SYMBOL_OPERATORS:
            raise UnknownOperatorError(
                f"unknown operator {ch!r} at position {i}"
            )
        raise LicenseExpressionSyntaxError(
            f"unexpected character {ch!r} at position {i}"
        )
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    # helpers -------------------------------------------------------------
    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _unexpected(self, tok: _Token | None, expected: str) -> LicenseExpressionError:
        if tok is None:
            return LicenseExpressionSyntaxError(
                f"unexpected end of expression, expected {expected}"
            )
        if tok.kind == "ID":
            return UnknownOperatorError(
                f"unknown operator or unexpected token {tok.value!r} at position "
                f"{tok.pos}, expected {expected}"
            )
        return LicenseExpressionSyntaxError(
            f"unexpected {tok.value!r} at position {tok.pos}, expected {expected}"
        )

    # grammar -------------------------------------------------------------
    # expression := and_expr ( OR and_expr )*
    # and_expr   := primary ( AND primary )*
    # primary    := '(' expression ')' | ID [ WITH ID ]
    def parse(self) -> Node:
        if not self._tokens:
            raise LicenseExpressionSyntaxError("empty license expression")
        node = self._parse_or(depth=0)
        tok = self._peek()
        if tok is not None:
            raise self._unexpected(tok, "end of expression")
        return node

    def _parse_or(self, depth: int) -> Node:
        operands = [self._parse_and(depth)]
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            operands.append(self._parse_and(depth))
        return operands[0] if len(operands) == 1 else Compound("OR", tuple(operands))

    def _parse_and(self, depth: int) -> Node:
        operands = [self._parse_primary(depth)]
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            operands.append(self._parse_primary(depth))
        return operands[0] if len(operands) == 1 else Compound("AND", tuple(operands))

    def _parse_primary(self, depth: int) -> Node:
        tok = self._peek()
        if tok is None:
            raise LicenseExpressionSyntaxError(
                "unexpected end of expression, expected a license id or '('"
            )
        if tok.kind == "LPAREN":
            if depth + 1 > MAX_DEPTH:
                raise LicenseExpressionSyntaxError(
                    f"parentheses nested deeper than {MAX_DEPTH}"
                )
            self._advance()
            node = self._parse_or(depth + 1)
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise self._unexpected(closing, "')'")
            self._advance()
            return node
        if tok.kind == "ID":
            self._advance()
            exception: str | None = None
            nxt = self._peek()
            if nxt is not None and nxt.kind == "WITH":
                self._advance()
                exc_tok = self._peek()
                if exc_tok is None or exc_tok.kind != "ID" or exc_tok.value.endswith("+"):
                    raise self._unexpected(exc_tok, "an exception id after WITH")
                self._advance()
                exception = exc_tok.value
            return License(tok.value, exception)
        raise self._unexpected(tok, "a license id or '('")


def parse_expression(text: Any) -> Node:
    """Parse an SPDX license expression into a :data:`Node` tree.

    Raises :class:`LicenseExpressionSyntaxError` for malformed input and
    :class:`UnknownOperatorError` for operators outside the SPDX grammar.
    """
    if not isinstance(text, str):
        raise LicenseExpressionSyntaxError(
            f"license expression must be a string, got {type(text).__name__}"
        )
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy and evaluation
# --------------------------------------------------------------------------

def _norm(entry: str) -> str:
    return " ".join(entry.split()).upper()


def _norm_list(name: str, entries: Iterable[str]) -> frozenset[str]:
    if isinstance(entries, str):
        raise TypeError(f"{name} must be a collection of strings, not a single string")
    out = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings, got {type(entry).__name__}")
        if entry.strip():
            out.add(_norm(entry))
    return frozenset(out)


@dataclass(frozen=True)
class LicensePolicy:
    """Allowed, denied and copyleft-review lists of license ids (or ``id WITH exc``)."""

    allowed: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()
    review: frozenset[str] = frozenset()

    def __init__(
        self,
        allowed: Iterable[str] = (),
        denied: Iterable[str] = (),
        review: Iterable[str] = (),
    ) -> None:
        object.__setattr__(self, "allowed", _norm_list("allowed", allowed))
        object.__setattr__(self, "denied", _norm_list("denied", denied))
        object.__setattr__(self, "review", _norm_list("review", review))

    def lists_naming(self, key: str) -> bool:
        return key in self.allowed or key in self.denied or key in self.review

    def classify(self, key: str) -> tuple[str, str]:
        """Decide a single normalised name. Denylist wins, then review, then allow."""
        if key in self.denied:
            return DENY, f"{key} is on the denylist"
        if key in self.review:
            return REVIEW, f"{key} is on the copyleft review list"
        if key in self.allowed:
            return ALLOW, f"{key} is on the allowlist"
        return DENY, f"{key} is not on any policy list"


@dataclass(frozen=True)
class LeafDecision:
    license: str
    verdict: str
    reason: str


def decide_license(lic: License, policy: LicensePolicy) -> LeafDecision:
    """Decide one ``License`` leaf, looking up ``id WITH exc`` as a whole first."""
    if lic.exception is not None:
        whole = _norm(str(lic))
        if policy.lists_naming(whole):
            verdict, reason = policy.classify(whole)
            return LeafDecision(str(lic), verdict, reason)
    verdict, reason = policy.classify(_norm(lic.license_id))
    return LeafDecision(str(lic), verdict, reason)


@dataclass(frozen=True)
class EvaluationResult:
    expression: str
    verdict: str
    leaves: tuple[LeafDecision, ...] = field(default=())

    @property
    def passed(self) -> bool:
        return self.verdict == ALLOW


def _evaluate_node(node: Node, policy: LicensePolicy, leaves: list[LeafDecision]) -> str:
    if isinstance(node, License):
        leaf = decide_license(node, policy)
        leaves.append(leaf)
        return leaf.verdict
    verdicts = [_evaluate_node(child, policy, leaves) for child in node.operands]
    if node.operator == "OR":
        return min(verdicts, key=_RANK.__getitem__)  # best option
    return max(verdicts, key=_RANK.__getitem__)  # AND: worst operand


def evaluate_expression(expression: str, policy: LicensePolicy) -> EvaluationResult:
    """Parse and evaluate an expression; raises on malformed input."""
    tree = parse_expression(expression)
    leaves: list[LeafDecision] = []
    verdict = _evaluate_node(tree, policy, leaves)
    return EvaluationResult(expression, verdict, tuple(leaves))


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    version: str | None
    license: Any
    verdict: str
    reason: str

    @property
    def passed(self) -> bool:
        return self.verdict == ALLOW


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.passed for d in self.decisions)

    def _count(self, verdict: str) -> int:
        return sum(1 for d in self.decisions if d.verdict == verdict)

    @property
    def allowed_count(self) -> int:
        return self._count(ALLOW)

    @property
    def review_count(self) -> int:
        return self._count(REVIEW)

    @property
    def denied_count(self) -> int:
        return self._count(DENY)


def _decide_component(component: Any, policy: LicensePolicy) -> ComponentDecision:
    if not isinstance(component, Mapping):
        return ComponentDecision(
            "<unnamed>", None, None, DENY,
            f"malformed component: expected a mapping, got {type(component).__name__}",
        )
    name_raw = component.get("name")
    name = name_raw if isinstance(name_raw, str) and name_raw else "<unnamed>"
    version_raw = component.get("version")
    version = version_raw if isinstance(version_raw, str) else None
    lic = component.get("license")
    if lic is None or (isinstance(lic, str) and not lic.strip()):
        return ComponentDecision(name, version, lic, DENY, "missing license")
    try:
        result = evaluate_expression(lic, policy)
    except LicenseExpressionError as exc:
        return ComponentDecision(
            name, version, lic, DENY, f"malformed license expression: {exc}"
        )
    reason = "; ".join(f"{leaf.license}: {leaf.reason}" for leaf in result.leaves)
    return ComponentDecision(name, version, lic, result.verdict, reason)


def evaluate_inventory(components: Iterable[Any], policy: LicensePolicy) -> GateReport:
    """Judge every component; the gate passes only if all components are allowed.

    Components are mappings with ``name``, ``version`` and ``license`` keys.
    Missing or malformed licenses are denied with a reason; the others are
    still judged.
    """
    return GateReport(tuple(_decide_component(c, policy) for c in components))
