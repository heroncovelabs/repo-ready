"""Tokenize PostgreSQL DDL text into code, string, quoted-identifier, dollar-quoted and comment spans.

Standard library only. Works on public repo and private repo SQL files alike.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CODE = "code"
SINGLE_QUOTED = "single_quoted"
DOUBLE_QUOTED = "double_quoted"
DOLLAR_QUOTED = "dollar_quoted"
LINE_COMMENT = "line_comment"
BLOCK_COMMENT = "block_comment"

KINDS = (CODE, SINGLE_QUOTED, DOUBLE_QUOTED, DOLLAR_QUOTED, LINE_COMMENT, BLOCK_COMMENT)

_TAG_RE = re.compile(r"\$(?:[A-Za-z_\u0080-\uffff][A-Za-z_0-9\u0080-\uffff]*)?\$")
_IDENT_CHAR = re.compile(r"[A-Za-z_0-9$\u0080-\uffff]")


@dataclass(frozen=True)
class Token:
    kind: str
    start: int
    end: int
    text: str
    terminated: bool = True

    @property
    def is_code(self) -> bool:
        return self.kind == CODE


def tokenize(sql: str) -> list[Token]:
    """Split ``sql`` into contiguous tokens covering the whole input."""
    tokens: list[Token] = []
    n = len(sql)
    i = 0
    code_start = 0

    def flush(upto: int) -> None:
        if upto > code_start:
            tokens.append(Token(CODE, code_start, upto, sql[code_start:upto]))

    def add(kind: str, start: int, end: int, term: bool) -> None:
        tokens.append(Token(kind, start, end, sql[start:end], term))

    while i < n:
        c = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if c == "-" and nxt == "-":
            flush(i)
            j = sql.find("\n", i)
            end = n if j < 0 else j + 1
            add(LINE_COMMENT, i, end, True)
            i = code_start = end
        elif c == "/" and nxt == "*":
            flush(i)
            depth, j = 1, i + 2
            while j < n and depth:
                if sql.startswith("/*", j):
                    depth += 1
                    j += 2
                elif sql.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            add(BLOCK_COMMENT, i, j, depth == 0)
            i = code_start = j
        elif c == "'":
            backslash = (
                i > code_start
                and sql[i - 1] in "eE"
                and not (i > 1 and i - 1 > code_start and _IDENT_CHAR.match(sql[i - 2]))
            )
            start = i - 1 if backslash else i
            flush(start)
            j, term = i + 1, False
            while j < n:
                if backslash and sql[j] == "\\":
                    j += 2
                    continue
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    term = True
                    break
                j += 1
            j = min(j, n)
            add(SINGLE_QUOTED, start, j, term)
            i = code_start = j
        elif c == '"':
            flush(i)
            j, term = i + 1, False
            while j < n:
                if sql[j] == '"':
                    if j + 1 < n and sql[j + 1] == '"':
                        j += 2
                        continue
                    j += 1
                    term = True
                    break
                j += 1
            add(DOUBLE_QUOTED, i, j, term)
            i = code_start = j
        elif c == "$" and not (i > 0 and _IDENT_CHAR.match(sql[i - 1])):
            m = _TAG_RE.match(sql, i)
            if m:
                flush(i)
                tag = m.group(0)
                k = sql.find(tag, m.end())
                if k < 0:
                    add(DOLLAR_QUOTED, i, n, False)
                    i = code_start = n
                else:
                    end = k + len(tag)
                    add(DOLLAR_QUOTED, i, end, True)
                    i = code_start = end
            else:
                i += 1
        else:
            i += 1
    flush(n)
    return tokens


def mask_non_code(sql: str) -> str:
    """Length-preserving mask: non-code characters become spaces, newlines kept."""
    out = []
    for t in tokenize(sql):
        if t.kind == CODE:
            out.append(t.text)
        else:
            out.append("".join(ch if ch == "\n" else " " for ch in t.text))
    return "".join(out)


def code_only(sql: str, placeholder: str = " ") -> str:
    """Return ``sql`` with each non-code span replaced by ``placeholder``."""
    return "".join(t.text if t.kind == CODE else placeholder for t in tokenize(sql))


def split_statements(sql: str) -> list[str]:
    """Split on semicolons that occur in executable code only."""
    stmts: list[str] = []
    start = 0
    for t in tokenize(sql):
        if t.kind != CODE:
            continue
        for m in re.finditer(";", t.text):
            pos = t.start + m.start() + 1
            stmts.append(sql[start:pos])
            start = pos
    rest = sql[start:]
    if rest.strip():
        stmts.append(rest)
    return stmts
