"""SPDX license expression evaluator and dependency license policy gate.

Pure standard library.

* :func:`parse_expression` parses an SPDX license expression (``AND``, ``OR``,
  ``WITH`` and parentheses) with a recursive-descent parser.  Malformed input
  raises :class:`SpdxSyntaxError`; an unknown operator raises
  :class:`SpdxUnknownOperatorError` (a subclass of ``SpdxSyntaxError``).
* :func:`evaluate_expression` decides one expression against a
  :class:`LicensePolicy`.  Every single license is decided first: denied when it
  is on the denylist (the denylist wins over the other lists) or on no list at
  all, otherwise review when on the review list, otherwise allowed.  A
  ``LICENSE WITH EXCEPTION`` term is first looked up as a whole; only when no
  list names the whole does the license alone decide.  ``OR`` then takes the
  best decision of its operands and ``AND`` the worst.
* :func:`evaluate_inventory` judges a component inventory.  A component whose
  license is missing or malformed is denied with a reason, and the remaining
  components are still judged.

Identifiers match case-insensitively.  The gate passes only when every
component is allowed; review and denial both fail it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Union

__all__ = [
    "ALLOW",
    "REVIEW",
    "DENY",
    "Decision",
    "SpdxError",
    "SpdxSyntaxError",
    "SpdxUnknownOperatorError",
    "LicenseTerm",
    "BinaryExpr",
    "Node",
    "LicensePolicy",
    "ComponentDecision",
    "GateReport",
    "parse_expression",
    "evaluate_expression",
    "evaluate_inventory",
]


class SpdxError(ValueError):
    """Base class for SPDX expression errors."""


class SpdxSyntaxError(SpdxError):
    """The license expression is malformed."""


class SpdxUnknownOperatorError(SpdxSyntaxError):
    """The license expression uses an operator that is not AND, OR or WITH."""


class Decision(Enum):
    """Per-license or per-expression verdict, ordered best to worst."""

    ALLOW = 0
    REVIEW = 1
    DENY = 2


ALLOW = Decision.ALLOW
REVIEW = Decision.REVIEW
DENY = Decision.DENY

_KEYWORDS = frozenset({"AND", "OR", "WITH"})
_TOKEN_RE = re.compile(r"\s*(\(|\)|[^\s()]+)")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+\-:]*$")
_MAX_DEPTH = 64


# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseTerm:
    """A single license identifier, optionally with a ``WITH`` exception."""

    license_id: str
    exception: str | None = None

    def whole(self) -> str | None:
        """Return ``"LICENSE WITH EXCEPTION"`` normalised, or None."""
        if self.exception is None:
            return None
        return f"{self.license_id} WITH {self.exception}"


@dataclass(frozen=True)
class BinaryExpr:
    """``AND`` or ``OR`` over one or more operands."""

    operator: str  # "AND" or "OR"
    operands: tuple[Node, ...]


Node = Union[LicenseTerm, BinaryExpr]


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:  # only trailing whitespace can reach here
            break
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[str], source: str) -> None:
        self._tokens = list(tokens)
        self._pos = 0
        self._source = source
        self._depth = 0

    # token helpers ------------------------------------------------------
    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _advance(self) -> str:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _fail_unexpected(self, tok: str | None, expected: str) -> None:
        if tok is None:
            raise SpdxSyntaxError(
                f"unexpected end of expression, expected {expected}: {self._source!r}"
            )
        if tok not in ("(", ")") and tok not in _KEYWORDS and _is_word(tok):
            raise SpdxUnknownOperatorError(
                f"unknown operator {tok!r} in {self._source!r}"
            )
        raise SpdxSyntaxError(
            f"unexpected token {tok!r}, expected {expected}: {self._source!r}"
        )

    # grammar ------------------------------------------------------------
    # expr   := and_expr ( "OR" and_expr )*
    # and    := with_expr ( "AND" with_expr )*
    # with   := atom ( "WITH" EXCEPTION )?
    # atom   := "(" expr ")" | LICENSE_ID
    def parse(self) -> Node:
        if not self._tokens:
            raise SpdxSyntaxError("empty license expression")
        node = self._expr()
        tok = self._peek()
        if tok is not None:
            self._fail_unexpected(tok, "end of expression")
        return node

    def _expr(self) -> Node:
        return self._nary("OR", self._and_expr)

    def _and_expr(self) -> Node:
        return self._nary("AND", self._with_expr)

    def _nary(self, operator: str, operand) -> Node:
        first = operand()
        operands = [first]
        while self._peek() == operator:
            self._advance()
            operands.append(operand())
        if len(operands) == 1:
            return first
        return BinaryExpr(operator, tuple(operands))

    def _with_expr(self) -> Node:
        atom = self._atom()
        if self._peek() == "WITH":
            if not isinstance(atom, LicenseTerm):
                raise SpdxSyntaxError(
                    f"WITH must follow a license identifier, not a group: {self._source!r}"
                )
            self._advance()
            tok = self._peek()
            if tok is None or tok in ("(", ")") or tok in _KEYWORDS or not _is_word(tok):
                self._fail_unexpected(tok, "exception identifier after WITH")
            exc = self._advance()
            _check_id(exc, self._source, "exception")
            return LicenseTerm(atom.license_id, exc)
        return atom

    def _atom(self) -> Node:
        tok = self._peek()
        if tok == "(":
            self._advance()
            self._depth += 1
            if self._depth > _MAX_DEPTH:
                raise SpdxSyntaxError(
                    f"expression nested deeper than {_MAX_DEPTH}: {self._source!r}"
                )
            inner = self._expr()
            self._depth -= 1
            if self._peek() != ")":
                self._fail_unexpected(self._peek(), "')'")
            self._advance()
            return inner
        if tok is None or tok == ")" or tok in _KEYWORDS or not _is_word(tok):
            self._fail_unexpected(tok, "license identifier or '('")
        self._advance()
        _check_id(tok, self._source, "license")
        return LicenseTerm(tok)


def _is_word(tok: str) -> bool:
    return tok not in ("(", ")")


def _check_id(tok: str, source: str, what: str) -> None:
    if not _ID_RE.match(tok):
        raise SpdxSyntaxError(f"malformed {what} identifier {tok!r} in {source!r}")


def parse_expression(text: str) -> Node:
    """Parse an SPDX license expression into an AST.

    Raises :class:`SpdxSyntaxError` for malformed input and
    :class:`SpdxUnknownOperatorError` for unknown operators.
    """
    if not isinstance(text, str):
        raise SpdxSyntaxError(f"license expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    parser = _Parser(tokens, text)
    node = parser.parse()
    return node


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------


def _norm(identifier: str) -> str:
    return " ".join(identifier.split()).upper()


@dataclass(frozen=True)
class LicensePolicy:
    """Allowlist, denylist and copyleft-review lists of SPDX identifiers.

    Entries may be single license ids (``"MIT"``) or whole
    ``"LICENSE WITH EXCEPTION"`` strings.  Matching ignores case.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    denied: frozenset[str] = field(default_factory=frozenset)
    review: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for name in ("allowed", "denied", "review"):
            value = getattr(self, name)
            normalised = _normalise_list(name, value)
            object.__setattr__(self, name, normalised)

    def lookup(self, key: str) -> Decision | None:
        """Return the decision of the lists for ``key``, or None if unlisted.

        Denylist wins over review, which wins over allowlist.
        """
        k = _norm(key)
        if k in self.denied:
            return DENY
        if k in self.review:
            return REVIEW
        if k in self.allowed:
            return ALLOW
        return None


def _normalise_list(name: str, value: Iterable[str]) -> frozenset[str]:
    if isinstance(value, str):
        raise TypeError(f"{name} must be a collection of strings, not a string")
    out = set()
    for entry in value:
        if not isinstance(entry, str):
            raise TypeError(f"{name} entries must be strings, got {type(entry).__name__}")
        out.add(_norm(entry))
    return frozenset(out)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def _term_decision(term: LicenseTerm, policy: LicensePolicy) -> tuple[Decision, str]:
    whole = term.whole()
    if whole is not None:
        decision = policy.lookup(whole)
        if decision is not None:
            return decision, f"{_norm(whole)} is listed as {decision.name.lower()}"
    decision = policy.lookup(term.license_id)
    label = _norm(term.license_id)
    if decision is None:
        return DENY, f"{label} is not on any policy list"
    return decision, f"{label} is listed as {decision.name.lower()}"


def _evaluate_node(node: Node, policy: LicensePolicy) -> tuple[Decision, str]:
    if isinstance(node, LicenseTerm):
        return _term_decision(node, policy)
    results = [_evaluate_node(child, policy) for child in node.operands]
    if node.operator == "OR":
        # OR: the consumer may pick the best option.
        best = min(results, key=lambda r: r[0].value)
        return best[0], f"OR -> {best[1]}"
    # AND: every part applies, so the worst one decides.
    worst = max(results, key=lambda r: r[0].value)
    return worst[0], f"AND -> {worst[1]}"


def evaluate_expression(expression: str, policy: LicensePolicy) -> tuple[Decision, str]:
    """Return ``(decision, reason)`` for an SPDX expression.

    Raises :class:`SpdxSyntaxError` / :class:`SpdxUnknownOperatorError` when the
    expression cannot be parsed.
    """
    node = parse_expression(expression)
    return _evaluate_node(node, policy)


@dataclass(frozen=True)
class ComponentDecision:
    """Verdict for one component of an inventory."""

    name: str
    version: str
    license: object
    decision: Decision
    reason: str

    @property
    def passed(self) -> bool:
        return self.decision is ALLOW


@dataclass(frozen=True)
class GateReport:
    """Result of evaluating a whole inventory."""

    decisions: tuple[ComponentDecision, ...]

    @property
    def passed(self) -> bool:
        return all(d.passed for d in self.decisions)

    def failing(self) -> tuple[ComponentDecision, ...]:
        return tuple(d for d in self.decisions if not d.passed)


def evaluate_inventory(
    components: Iterable[Mapping[str, object]], policy: LicensePolicy
) -> GateReport:
    """Judge each component's license against ``policy``.

    Each component is a mapping with ``name``, optional ``version`` and
    ``license`` (an SPDX expression).  A missing, non-string or malformed
    license is denied with a reason; the other components are still judged.
    """
    decisions: list[ComponentDecision] = []
    for comp in components:
        name = str(comp.get("name", "") or "")
        version = str(comp.get("version", "") or "")
        lic = comp.get("license")
        if lic is None or (isinstance(lic, str) and not lic.strip()):
            decision, reason = DENY, "license is missing"
        elif not isinstance(lic, str):
            decision, reason = DENY, f"license is malformed: {lic!r}"
        else:
            try:
                decision, reason = evaluate_expression(lic, policy)
            except SpdxError as exc:
                decision, reason = DENY, f"malformed license {lic!r}: {exc}"
        decisions.append(ComponentDecision(name, version, lic, decision, reason))
    return GateReport(tuple(decisions))
