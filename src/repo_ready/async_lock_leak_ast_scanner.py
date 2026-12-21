"""Flag manual lock and semaphore ``.acquire()`` calls that can leak.

``scan_lock_leaks`` takes a mapping of ``path -> source text`` (files from a
public repo or a private repo checkout alike) and returns one
:class:`LockLeakFinding` per ``.acquire()`` call that is not paired with a
``try/finally`` block releasing the same receiver.  Both sync
(``lock.acquire()``) and async (``await sem.acquire()``) forms are covered;
``with``/``async with`` blocks never call ``.acquire()`` explicitly and so are
always safe.

Rules
-----
An ``.acquire()`` call on receiver ``R`` is guarded when any of these hold:

- the statement right after the acquiring statement is a ``try`` whose
  ``finally`` block calls ``R.release()``;
- the acquire sits in an ``if`` test and the first statement of that ``if``
  body is such a ``try`` (``if R.acquire(blocking=False): try: ...``);
- the acquiring statement is nested, at any depth within the same function,
  inside the body of a ``try`` whose ``finally`` block calls ``R.release()``.

Receivers are compared by their unparsed source text, so ``self._lock`` only
pairs with ``self._lock.release()``.  Acquires made directly inside methods
named ``acquire``, ``__enter__`` or ``__aenter__`` are skipped: those are
lock wrappers whose release lives in a sibling method by design.

Spans use 1-based lines and 1-based columns; ``end_column`` is exclusive.
Sources that fail to parse yield a single ``parse-error`` finding instead of
aborting the scan.  Output is sorted by path, then position, then rule id,
so results are deterministic.  Non-string paths or sources raise
:class:`TypeError`.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

__all__ = [
    "PARSE_ERROR",
    "UNGUARDED_ACQUIRE",
    "LockLeakFinding",
    "scan_lock_leaks",
]

PARSE_ERROR = "parse-error"
UNGUARDED_ACQUIRE = "unguarded-acquire"

_TRY_TYPES: tuple[type[ast.stmt], ...] = (ast.Try, ast.TryStar)
_SCOPE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_WRAPPER_NAMES = frozenset({"acquire", "__enter__", "__aenter__"})


@dataclass(frozen=True)
class LockLeakFinding:
    """One ``.acquire()`` call (or parse failure) at an exact source span."""

    path: str
    line: int
    column: int
    end_line: int
    end_column: int
    rule_id: str
    receiver: str
    message: str


def scan_lock_leaks(source_map: Mapping[str, str]) -> list[LockLeakFinding]:
    """Scan every ``path -> source`` entry and return the sorted findings."""
    if not isinstance(source_map, Mapping):
        raise TypeError(
            f"source_map must be a mapping, got {type(source_map).__name__}"
        )
    for path, source in source_map.items():
        if not isinstance(path, str):
            raise TypeError(f"path must be str, got {type(path).__name__}")
        if not isinstance(source, str):
            raise TypeError(
                f"source for {path!r} must be str, got {type(source).__name__}"
            )

    findings: list[LockLeakFinding] = []
    for path in sorted(source_map):
        findings.extend(_scan_source(path, source_map[path]))
    findings.sort(
        key=lambda f: (f.path, f.line, f.column, f.rule_id, f.receiver)
    )
    return findings


def _scan_source(path: str, source: str) -> list[LockLeakFinding]:
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        line = getattr(exc, "lineno", None) or 1
        column = getattr(exc, "offset", None) or 1
        detail = getattr(exc, "msg", None) or str(exc)
        return [
            LockLeakFinding(
                path=path,
                line=line,
                column=column,
                end_line=line,
                end_column=column,
                rule_id=PARSE_ERROR,
                receiver="",
                message=f"could not parse source: {detail}",
            )
        ]

    # Split only on the line endings the tokenizer recognises.
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    findings: list[LockLeakFinding] = []
    _scan_body(tree.body, frozenset(), False, path, lines, findings)
    return findings


def _scan_body(
    stmts: list[ast.stmt],
    guarded: frozenset[str],
    in_wrapper: bool,
    path: str,
    lines: list[str],
    out: list[LockLeakFinding],
) -> None:
    """Check each statement in ``stmts`` and recurse into nested bodies.

    ``guarded`` holds the receivers released by enclosing ``finally`` blocks
    of the current function scope.
    """
    for index, stmt in enumerate(stmts):
        following = stmts[index + 1] if index + 1 < len(stmts) else None
        if not in_wrapper:
            for call, receiver in _header_acquires(stmt):
                if not _is_guarded(receiver, stmt, following, guarded):
                    out.append(_finding(path, lines, call, receiver))

        if isinstance(stmt, _SCOPE_TYPES):
            wrapper = (
                not isinstance(stmt, ast.ClassDef)
                and stmt.name in _WRAPPER_NAMES
            )
            _scan_body(stmt.body, frozenset(), wrapper, path, lines, out)
            continue
        if isinstance(stmt, _TRY_TYPES):
            inner = guarded | _released(stmt.finalbody)
            _scan_body(stmt.body, inner, in_wrapper, path, lines, out)
        for body in _child_bodies(stmt):
            _scan_body(body, guarded, in_wrapper, path, lines, out)


def _child_bodies(stmt: ast.stmt) -> Iterator[list[ast.stmt]]:
    """Yield nested statement lists, except a ``try`` body (handled apart)."""
    for name, value in ast.iter_fields(stmt):
        if not isinstance(value, list):
            continue
        if isinstance(stmt, _TRY_TYPES) and name == "body":
            continue
        for item in value:
            if isinstance(item, (ast.ExceptHandler, ast.match_case)):
                yield item.body
        if value and isinstance(value[0], ast.stmt):
            yield value


def _header_acquires(stmt: ast.stmt) -> Iterator[tuple[ast.Call, str]]:
    """Yield ``.acquire()`` calls in a statement's own expressions.

    Nested statement bodies are skipped; they are visited separately.
    """
    for _, field in ast.iter_fields(stmt):
        nodes = field if isinstance(field, list) else [field]
        for node in nodes:
            if not isinstance(node, ast.AST) or isinstance(
                node, (ast.stmt, ast.ExceptHandler, ast.match_case)
            ):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    receiver = _method_receiver(sub, "acquire")
                    if receiver is not None:
                        yield sub, receiver


def _method_receiver(call: ast.Call, method: str) -> str | None:
    """Return the receiver source if ``call`` is ``<receiver>.method(...)``."""
    if isinstance(call.func, ast.Attribute) and call.func.attr == method:
        return ast.unparse(call.func.value)
    return None


def _released(finalbody: list[ast.stmt]) -> frozenset[str]:
    """Receivers whose ``.release()`` is called inside ``finalbody``."""
    receivers: set[str] = set()
    for stmt in finalbody:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                receiver = _method_receiver(node, "release")
                if receiver is not None:
                    receivers.add(receiver)
    return frozenset(receivers)


def _releases(stmt: ast.stmt | None, receiver: str) -> bool:
    return isinstance(stmt, _TRY_TYPES) and receiver in _released(
        stmt.finalbody
    )


def _is_guarded(
    receiver: str,
    stmt: ast.stmt,
    following: ast.stmt | None,
    guarded: frozenset[str],
) -> bool:
    if receiver in guarded or _releases(following, receiver):
        return True
    return (
        isinstance(stmt, ast.If)
        and bool(stmt.body)
        and _releases(stmt.body[0], receiver)
    )


def _char_column(lines: list[str], line: int, byte_offset: int) -> int:
    """Convert an ast UTF-8 byte offset into a 1-based character column."""
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    prefix = text.encode("utf-8")[:byte_offset]
    return len(prefix.decode("utf-8", errors="ignore")) + 1


def _finding(
    path: str, lines: list[str], call: ast.Call, receiver: str
) -> LockLeakFinding:
    end_line = call.end_lineno if call.end_lineno is not None else call.lineno
    end_col = call.end_col_offset
    if end_col is None:
        end_col = call.col_offset
    return LockLeakFinding(
        path=path,
        line=call.lineno,
        column=_char_column(lines, call.lineno, call.col_offset),
        end_line=end_line,
        end_column=_char_column(lines, end_line, end_col),
        rule_id=UNGUARDED_ACQUIRE,
        receiver=receiver,
        message=(
            f"{receiver}.acquire() is not paired with a try/finally "
            f"that calls {receiver}.release()"
        ),
    )
