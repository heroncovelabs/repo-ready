"""Strict ``.env`` parser that never touches :data:`os.environ`.

Supported syntax, one entry per line:

- blank lines and lines starting with ``#`` are ignored;
- ``KEY=value`` with an optional ``export `` prefix;
- unquoted values end at an inline `` #`` comment and are stripped;
- single-quoted values are literal (no escapes);
- double-quoted values support ``\\n \\t \\r \\" \\\\`` escapes;
- only whitespace or a ``#`` comment may follow a closing quote.

Anything else (bad keys, unterminated quotes, unknown escapes, trailing
junk, duplicate keys) raises :class:`DotenvError`.
"""

from __future__ import annotations

import re
from pathlib import Path

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


class DotenvError(ValueError):
    """Raised for any malformed or duplicate entry."""


def _err(lineno: int, msg: str) -> DotenvError:
    return DotenvError(f"line {lineno}: {msg}")


def _check_tail(tail: str, lineno: int) -> None:
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise _err(lineno, "unexpected text after closing quote")


def _parse_value(raw: str, lineno: int) -> str:
    raw = raw.lstrip()
    if raw.startswith("'"):
        end = raw.find("'", 1)
        if end == -1:
            raise _err(lineno, "unterminated single quote")
        _check_tail(raw[end + 1 :], lineno)
        return raw[1:end]
    if raw.startswith('"'):
        out: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == "\\":
                if i + 1 >= len(raw) or raw[i + 1] not in _ESCAPES:
                    raise _err(lineno, "invalid escape sequence")
                out.append(_ESCAPES[raw[i + 1]])
                i += 2
                continue
            if ch == '"':
                _check_tail(raw[i + 1 :], lineno)
                return "".join(out)
            out.append(ch)
            i += 1
        raise _err(lineno, "unterminated double quote")
    m = re.search(r"\s#", raw)
    if m:
        raw = raw[: m.start()]
    return raw.strip()


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``text`` into a dict (insertion order); reject duplicates."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    result: dict[str, str] = {}
    if text.startswith("\ufeff"):
        text = text[1:]
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export") and stripped[6:7].isspace():
            stripped = stripped[6:].lstrip()
        key, sep, rest = stripped.partition("=")
        if not sep:
            raise _err(lineno, "missing '='")
        key = key.strip()
        if not _KEY_RE.fullmatch(key):
            raise _err(lineno, f"invalid key {key!r}")
        if key in result:
            raise _err(lineno, f"duplicate key {key!r}")
        result[key] = _parse_value(rest, lineno)
    return result


def parse_dotenv_file(path: str | Path) -> dict[str, str]:
    """Read ``path`` as UTF-8 and parse it; invalid UTF-8 raises DotenvError."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DotenvError(f"{path}: not valid UTF-8") from exc
    return parse_dotenv(text)
