"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

- :func:`parse_expression` turns an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) into a small AST using a recursive-descent parser.
  Malformed input and unknown operators raise :class:`SPDXSyntaxError` or its
  subclass :class:`UnknownOperatorError`; nothing is silently accepted.
- :class:`Policy` holds three lists: allowed, denied and copyleft review.
  Each license is decided on its own: deny if it is on the denylist or on no
  list at all, review if it is on the review list, allow if it is on the
  allowlist.  When several lists name it, the denylist wins, then review.
- ``LICENSE WITH EXCEPTION`` is looked up as a whole first.  If no list names
  the whole, the license alone decides.
- Combination: ``OR`` takes the best verdict of its operands (allow < review <
  deny) and ``AND`` takes the worst.
- :func:`evaluate_inventory` judges every component.  A component whose
  license is missing or malformed is denied with a reason, and the remaining
  components are still judged.

Identifiers and policy entries match case-insensitively.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence, Union

ALLOW = "allow"
REVIEW = "review"
DENY = "deny"

_RANK = {ALLOW: 0, REVIEW: 1, DENY: 2}

_OPERATORS = ("AND", "OR", "WITH")
_ID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-+:")


class SPDXSyntaxError(ValueError):
    """Raised for any malformed SPDX license expression (fail-closed)."""


class UnknownOperatorError(SPDXSyntaxError):
    """Raised when an operator other than AND, OR or WITH appears."""


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class License:
    """A single license id, optionally qualified by ``WITH`` an exception."""

    license_id: str
    exception: str | None = None

    def key(self) -> str:
        return _normalize(self.license_id)

    def whole_key(self) -> str | None:
        if self.exception is None:
            return None
        return f"{_normalize(self.license_id)} WITH {_normalize(self.exception)}"

    def __str__(self) -> str:
        if self.exception is None:
            return self.license_id
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class And:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or:
    left: "Node"
    right: "Node"

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


Node = Union[License, And, Or]


# --------------------------------------------------------------------------
# Tokenizer and recursive-descent parser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # "ID", "AND", "OR", "WITH", "(", ")"
    text: str
    pos: int


def _normalize(value: str) -> str:
    return " ".join(value.split()).upper()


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
            tokens.append(_Token("(", ch, i))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Token(")", ch, i))
            i += 1
            continue
        if ch in "&|":
            raise UnknownOperatorError(
                f"unknown operator {ch!r} at position {i} in {text!r}; "
                "only AND, OR and WITH are allowed"
            )
        if ch in _ID_CHARS:
            start = i
            while i < n and text[i] in _ID_CHARS:
                i += 1
            word = text[start:i]
            if word in _OPERATORS:
                tokens.append(_Token(word, word, start))
            else:
                tokens.append(_Token("ID", word, start))
            continue
        raise SPDXSyntaxError(
            f"unexpected character {ch!r} at position {i} in {text!r}"
        )
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self._text = text
        self._tokens = _tokenize(text)
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _error(self, message: str) -> SPDXSyntaxError:
        return SPDXSyntaxError(f"{message} in {self._text!r}")

    def parse(self) -> Node:
        if not self._tokens:
            raise self._error("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            if tok.kind == "ID":
                raise UnknownOperatorError(
                    f"unknown or missing operator before {tok.text!r} at position "
                    f"{tok.pos} in {self._text!r}; only AND, OR and WITH are allowed"
                )
            raise self._error(f"unexpected {tok.text!r} at position {tok.pos}")
        return node

    # expr := and_expr ( OR and_expr )*
    def _expr(self) -> Node:
        node = self._and_expr()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._advance()
            node = Or(node, self._and_expr())
        return node

    # and_expr := primary ( AND primary )*
    def _and_expr(self) -> Node:
        node = self._primary()
        while (tok := self._peek()) is not None and tok.kind == "AND":
            self._advance()
            node = And(node, self._primary())
        return node

    # primary := ID [ WITH ID ] | "(" expr ")"
    def _primary(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise self._error("unexpected end of expression")
        if tok.kind == "(":
            self._advance()
            node = self._expr()
            close = self._peek()
            if close is None or close.kind != ")":
                raise self._error("missing ')'")
            self._advance()
            return node
        if tok.kind == "ID":
            self._advance()
            exception = None
            nxt = self._peek()
            if nxt is not None and nxt.kind == "WITH":
                self._advance()
                exc = self._peek()
                if exc is None or exc.kind != "ID":
                    raise self._error("WITH must be followed by an exception id")
                self._advance()
                exception = exc.text
            return License(tok.text, exception)
        raise self._error(f"unexpected {tok.text!r} at position {tok.pos}")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`UnknownOperatorError` for operators other than AND, OR,
    WITH (including ``&``, ``|``, lowercase ``and``/``or`` and stray ids), and
    :class:`SPDXSyntaxError` for any other malformed input.
    """
    if not isinstance(text, str):
        raise SPDXSyntaxError(f"license expression must be a string, not {type(text).__name__}")
    return _Parser(text).parse()


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm_set(entries: Iterable[str] | None) -> frozenset[str]:
    if entries is None:
        return frozenset()
    if isinstance(entries, str):
        raise TypeError("policy list must be an iterable of strings, not a string")
    out = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"policy entries must be strings, not {type(entry).__name__}")
        if entry.strip():
            out.add(_normalize(entry))
    return frozenset(out)


class Policy:
    """Allowlist, denylist and copyleft-review list (case-insensitive ids)."""

    def __init__(
        self,
        allowed: Iterable[str] | None = None,
        denied: Iterable[str] | None = None,
        review: Iterable[str] | None = None,
    ) -> None:
        self.allowed = _norm_set(allowed)
        self.denied = _norm_set(denied)
        self.review = _norm_set(review)

    def _decide_key(self, key: str) -> str | None:
        """Verdict from the lists for one normalized key, or None if unlisted."""
        if key in self.denied:
            return DENY
        if key in self.review:
            return REVIEW
        if key in self.allowed:
            return ALLOW
        return None

    def decide_license(self, lic: License) -> tuple[str, str]:
        """Return ``(verdict, reason)`` for one license leaf."""
        whole = lic.whole_key()
        if whole is not None:
            verdict = self._decide_key(whole)
            if verdict is not None:
                return verdict, f"{lic} is listed as a whole as {verdict}"
        base = self._decide_key(lic.key())
        if base is None:
            return DENY, f"{lic.license_id} is on no policy list"
        return base, f"{lic.license_id} is {base}"

    def decide(self, node: Node) -> tuple[str, list[str]]:
        """Combine leaf verdicts over an AST: OR takes best, AND takes worst."""
        reasons: list[str] = []

        def walk(n: Node) -> str:
            if isinstance(n, License):
                verdict, reason = self.decide_license(n)
                reasons.append(reason)
                return verdict
            left = walk(n.left)
            right = walk(n.right)
            if isinstance(n, Or):
                return min(left, right, key=_RANK.__getitem__)
            return max(left, right, key=_RANK.__getitem__)

        return walk(node), reasons

    def evaluate(self, expression: str) -> tuple[str, list[str]]:
        """Parse and decide an expression.  Raises :class:`SPDXSyntaxError`."""
        return self.decide(parse_expression(expression))


# --------------------------------------------------------------------------
# Inventory gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Component:
    name: str
    license: object  # SPDX expression string; anything else is malformed


@dataclass(frozen=True)
class ComponentDecision:
    name: str
    expression: object
    decision: str
    reason: str


@dataclass(frozen=True)
class GateReport:
    decisions: tuple[ComponentDecision, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(d.decision == ALLOW for d in self.decisions)

    @property
    def failures(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if d.decision != ALLOW)


def evaluate_component(component: Component, policy: Policy) -> ComponentDecision:
    expr = component.license
    if expr is None or (isinstance(expr, str) and not expr.strip()):
        return ComponentDecision(component.name, expr, DENY, "license is missing")
    try:
        verdict, reasons = policy.evaluate(expr)  # type: ignore[arg-type]
    except SPDXSyntaxError as exc:
        return ComponentDecision(component.name, expr, DENY, f"malformed license: {exc}")
    except TypeError as exc:
        return ComponentDecision(component.name, expr, DENY, f"malformed license: {exc}")
    return ComponentDecision(component.name, expr, verdict, "; ".join(reasons))


def evaluate_inventory(
    components: Sequence[Component], policy: Policy
) -> GateReport:
    """Judge every component independently; a bad one never stops the others."""
    return GateReport(
        tuple(evaluate_component(c, policy) for c in components)
    )
