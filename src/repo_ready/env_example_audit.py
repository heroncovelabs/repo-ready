"""Audit a repository's ``.env.example`` file.

Three checks are made against ``root/.env.example``:

- every referenced environment variable is documented (has a key);
- keys whose names look secret (``SECRET``, ``TOKEN``, ``PASSWORD``, ``KEY``, ...)
  carry a placeholder value rather than something that looks real. Only the
  key names are reported; the values are never echoed;
- keys are alphabetically sorted within each group, where groups are runs of
  consecutive assignments separated by blank lines or comment lines.

Lines are ``KEY=value`` with an optional ``export`` prefix. Values may be
wrapped in single or double quotes; unquoted values drop a trailing
`` # comment``. Lines that are not valid assignments are ignored, and a
repeated key keeps its last value.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

__all__ = ["ENV_EXAMPLE", "SECRET_NAME_PARTS", "audit_env_example", "parse_env_keys"]

ENV_EXAMPLE = ".env.example"

# A key looks secret when one of its ``_``-separated parts is in this set.
SECRET_NAME_PARTS: frozenset[str] = frozenset(
    {"APIKEY", "CREDENTIAL", "CREDENTIALS", "KEY", "PASSWD", "PASSWORD", "PRIVATE", "PWD", "SECRET", "TOKEN"}
)

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_INLINE_COMMENT = re.compile(r"\s+#.*$")

# Lower-cased substrings that mark a value as an obvious placeholder.
_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "change_me",
    "change-me",
    "changeme",
    "dummy",
    "example",
    "placeholder",
    "redacted",
    "replace",
    "todo",
    "your",
)
_PLACEHOLDER_SHAPES = (
    re.compile(r"^<[^<>]*>$"),  # <api-token>
    re.compile(r"^\$\{[^{}]*\}$"),  # ${API_TOKEN}
    re.compile(r"^(.)\1*$"),  # xxxx, ****, ...
)


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] in "'\"" and raw[-1] == raw[0]:
        return raw[1:-1]
    return _INLINE_COMMENT.sub("", raw)


def _lines(text: str) -> Iterator[tuple[int, str, str] | None]:
    """Yield ``(line_number, key, value)`` per assignment and ``None`` per group separator."""
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            yield None
            continue
        match = _ASSIGNMENT.match(line)
        if match:
            yield number, match.group(1), _unquote(match.group(2).strip())


def parse_env_keys(text: str) -> dict[str, str]:
    """Return the ``KEY -> value`` assignments of a dotenv text in file order."""
    keys: dict[str, str] = {}
    for entry in _lines(text):
        if entry is not None:
            _, key, value = entry
            keys[key] = value
    return keys


def _is_secret_name(key: str) -> bool:
    return any(part in SECRET_NAME_PARTS for part in key.upper().split("_"))


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return any(shape.match(lowered) for shape in _PLACEHOLDER_SHAPES)


def _groups(text: str) -> list[list[tuple[int, str]]]:
    groups: list[list[tuple[int, str]]] = [[]]
    for entry in _lines(text):
        if entry is None:
            if groups[-1]:
                groups.append([])
        else:
            groups[-1].append((entry[0], entry[1]))
    return [group for group in groups if group]


def audit_env_example(root: str | Path, *, referenced_vars: Iterable[str] = ()) -> dict:
    """Audit ``root/.env.example`` against ``referenced_vars``.

    Returns a dict with:

    - ``env_example_present``: whether ``.env.example`` exists at the root
    - ``keys``: documented keys in file order (duplicates collapsed)
    - ``referenced``: sorted, de-duplicated referenced variable names
    - ``undocumented``: sorted referenced names missing from ``.env.example``
    - ``secret_values``: sorted secret-looking keys with a non-placeholder value
    - ``unsorted_groups``: per out-of-order group, ``{"line", "keys", "expected"}``
      where ``line`` is the 1-based line of the group's first key
    - ``ok``: true when none of the three checks found a problem
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    path = root / ENV_EXAMPLE
    present = path.is_file()
    text = path.read_text(encoding="utf-8", errors="replace") if present else ""
    entries = parse_env_keys(text)

    referenced = sorted(set(referenced_vars))
    undocumented = [name for name in referenced if name not in entries]
    secret_values = sorted(
        key for key, value in entries.items() if _is_secret_name(key) and not _is_placeholder(value)
    )

    unsorted_groups = []
    for group in _groups(text):
        keys = [key for _, key in group]
        if keys != sorted(keys):
            unsorted_groups.append({"line": group[0][0], "keys": keys, "expected": sorted(keys)})

    return {
        "env_example_present": present,
        "keys": list(entries),
        "referenced": referenced,
        "undocumented": undocumented,
        "secret_values": secret_values,
        "unsorted_groups": unsorted_groups,
        "ok": not (undocumented or secret_values or unsorted_groups),
    }
