"""Strict .env parser. Pure: never reads or mutates ``os.environ``."""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["DotenvError", "parse_dotenv", "parse_dotenv_file"]

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "$": "$"}


class DotenvError(ValueError):
    """Raised for any malformed or duplicate .env content."""


def _err(lineno: int, msg: str) -> DotenvError:
    return DotenvError(f"line {lineno}: {msg}")


def _check_tail(tail: str, lineno: int) -> None:
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise _err(lineno, "unexpected content after closing quote")


def _parse_value(raw: str, lineno: int) -> str:
    raw = raw.lstrip()
    if raw.startswith("'"):
        end = raw.find("'", 1)
        if end == -1:
            raise _err(lineno, "unterminated single-quoted value")
        _check_tail(raw[end + 1 :], lineno)
        return raw[1:end]
    if raw.startswith('"'):
        out: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == "\\":
                if i + 1 >= len(raw):
                    break
                nxt = raw[i + 1]
                if nxt not in _ESCAPES:
                    raise _err(lineno, f"invalid escape sequence '\\{nxt}'")
                out.append(_ESCAPES[nxt])
                i += 2
                continue
            if ch == '"':
                _check_tail(raw[i + 1 :], lineno)
                return "".join(out)
            out.append(ch)
            i += 1
        raise _err(lineno, "unterminated double-quoted value")
    # Unquoted: a comment starts at '#' preceded by whitespace.
    m = re.search(r"\s#", raw)
    if m:
        raw = raw[: m.start()]
    elif raw.startswith("#"):
        raw = ""
    value = raw.strip()
    if "'" in value or '"' in value:
        raise _err(lineno, "quote character in unquoted value")
    return value


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse .env text into a dict (insertion order = file order)."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    result: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export") and stripped[6:7].isspace():
            stripped = stripped[6:].lstrip()
        if "=" not in stripped:
            raise _err(lineno, "missing '='")
        key, _, rest = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise _err(lineno, f"invalid key {key!r}")
        if key in result:
            raise _err(lineno, f"duplicate key {key!r}")
        result[key] = _parse_value(rest, lineno)
    return result


def parse_dotenv_file(path: str | Path) -> dict[str, str]:
    """Read a UTF-8 file and parse it with :func:`parse_dotenv`."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DotenvError(f"cannot read {path}: {exc}") from exc
    return parse_dotenv(text)
