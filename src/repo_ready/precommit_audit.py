"""Audit a repository's ``.pre-commit-config.yaml`` file.

Three checks are made against ``root/.pre-commit-config.yaml``:

- remote repos pinned to a mutable branch (``main``, ``master`` or ``HEAD``);
- remote repos with no ``rev`` pin at all (``local`` and ``meta`` repos are
  exempt because they never take one);
- hook ``id`` values that appear more than once in the whole config.

The file is read with a small line-based reader instead of a YAML library. It
understands the block style pre-commit configs are written in: the top-level
``repos:`` sequence, each repo's ``repo``/``rev``/``hooks`` keys in any order,
and each hook's ``id`` key. Comments, quoted scalars, ``---``/``...`` markers
and bare ``-`` item lines are handled; anything nested deeper (``args``,
``files``, block scalars, ...) is skipped, and flow-style ``hooks: [...]`` is
not inspected.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

__all__ = [
    "MUTABLE_REVS",
    "PRECOMMIT_CONFIG",
    "UNPINNED_REPOS",
    "audit_precommit_config",
    "parse_precommit_repos",
]

PRECOMMIT_CONFIG = ".pre-commit-config.yaml"

# Revisions that name a moving branch rather than an immutable tag or commit.
MUTABLE_REVS: frozenset[str] = frozenset({"HEAD", "main", "master"})

# Special ``repo`` values that pre-commit runs without a ``rev``.
UNPINNED_REPOS: frozenset[str] = frozenset({"local", "meta"})

_KEY_VALUE = re.compile(r"^([A-Za-z_][\w-]*)\s*:(?:\s+(.*))?$")


def _strip_comment(line: str) -> str:
    """Drop a ``# comment`` that starts outside of quotes."""
    quote = ""
    previous = " "
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "#" and previous.isspace():
            return line[:index]
        previous = char
    return line


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] in "'\"" and raw[-1] == raw[0]:
        return raw[1:-1]
    return raw


def _split_key(content: str) -> tuple[str, str] | None:
    """Return ``(key, scalar)`` for a ``key: value`` line, else ``None``."""
    match = _KEY_VALUE.match(content)
    if not match:
        return None
    return match.group(1), _unquote((match.group(2) or "").strip())


def _lines(text: str) -> Iterator[tuple[int, int, bool, int | None, str]]:
    """Yield ``(line_number, indent, is_item, content_column, content)`` per meaningful line.

    For ``- ...`` sequence items ``content`` is the text after the dash and
    ``content_column`` its column, or ``None`` for a bare ``-`` line.
    """
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw).rstrip()
        stripped = line.lstrip(" ")
        if not stripped or stripped in ("---", "..."):
            continue
        indent = len(line) - len(stripped)
        if stripped == "-" or stripped.startswith("- "):
            rest = stripped[1:].lstrip(" ")
            yield number, indent, True, (len(line) - len(rest) if rest else None), rest
        else:
            yield number, indent, False, indent, stripped


class _Reader:
    """Collect repos and hook ids from the ``repos:`` section, one line at a time."""

    def __init__(self) -> None:
        self.repos: list[dict] = []
        self.in_repos = False
        self.repo_dash: int | None = None
        self.repo_column: int | None = None
        self.in_hooks = False
        self.hook_dash: int | None = None
        self.hook_column: int | None = None

    def feed(self, number: int, indent: int, is_item: bool, column: int | None, content: str) -> None:
        if indent == 0 and not is_item:
            entry = _split_key(content)
            self.in_repos = entry is not None and entry[0] == "repos"
            self.repo_dash = None
            return
        if not self.in_repos:
            return
        if is_item and self.repo_dash in (None, indent):
            self._start_repo(number, indent, column, content)
            return
        if self.repo_dash is None or indent <= self.repo_dash:
            return
        if self.repo_column is None:
            self.repo_column = indent
        if not is_item and indent == self.repo_column:
            self._repo_key(number, content)
        elif self.in_hooks and indent >= self.repo_column:
            self._hook_line(number, indent, is_item, column, content)

    def _start_repo(self, number: int, indent: int, column: int | None, content: str) -> None:
        self.repo_dash = indent
        self.repo_column = column
        self.in_hooks = False
        self.repos.append({"repo": None, "rev": None, "line": number, "rev_line": None, "hooks": []})
        if content:
            self._repo_key(number, content)

    def _repo_key(self, number: int, content: str) -> None:
        entry = _split_key(content)
        key, value = entry if entry else ("", "")
        repo = self.repos[-1]
        if key == "repo":
            repo["repo"] = value
        elif key == "rev":
            repo["rev"] = value or None
            repo["rev_line"] = number
        self.in_hooks = key == "hooks"
        self.hook_dash = None
        self.hook_column = None

    def _hook_line(self, number: int, indent: int, is_item: bool, column: int | None, content: str) -> None:
        if is_item and self.hook_dash in (None, indent):
            self.hook_dash = indent
            self.hook_column = column
            if content:
                self._hook_key(number, content)
            return
        if self.hook_dash is None or indent <= self.hook_dash:
            return
        if self.hook_column is None:
            self.hook_column = indent
        if not is_item and indent == self.hook_column:
            self._hook_key(number, content)

    def _hook_key(self, number: int, content: str) -> None:
        entry = _split_key(content)
        if entry and entry[0] == "id" and entry[1]:
            self.repos[-1]["hooks"].append({"id": entry[1], "line": number})


def parse_precommit_repos(text: str) -> list[dict]:
    """Return the repos of a pre-commit config text in file order.

    Each repo is ``{"repo", "rev", "line", "rev_line", "hooks"}`` where ``line``
    is the 1-based line of the repo's ``-`` item, ``rev`` is ``None`` when
    absent or empty, and ``hooks`` lists ``{"id", "line"}`` in file order.
    """
    reader = _Reader()
    for entry in _lines(text):
        reader.feed(*entry)
    return reader.repos


def audit_precommit_config(root: str | Path) -> dict:
    """Audit ``root/.pre-commit-config.yaml``.

    Returns a dict with:

    - ``config_present``: whether ``.pre-commit-config.yaml`` exists at the root
    - ``repos``: per repo in file order, ``{"repo", "rev", "line", "hook_ids"}``
    - ``mutable_revs``: ``{"repo", "rev", "line"}`` per repo pinned to a branch
      in ``MUTABLE_REVS``, where ``line`` is the line of its ``rev`` key
    - ``missing_revs``: ``{"repo", "line"}`` per non-``local``/``meta`` repo
      without a ``rev``, where ``line`` is the line of its ``-`` item
    - ``duplicate_hook_ids``: ``{"id", "lines"}`` per hook id used more than
      once, sorted by id
    - ``ok``: true when none of the three checks found a problem
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    path = root / PRECOMMIT_CONFIG
    present = path.is_file()
    text = path.read_text(encoding="utf-8", errors="replace") if present else ""
    repos = parse_precommit_repos(text)

    mutable_revs = [
        {"repo": repo["repo"], "rev": repo["rev"], "line": repo["rev_line"]}
        for repo in repos
        if repo["rev"] in MUTABLE_REVS
    ]
    missing_revs = [
        {"repo": repo["repo"], "line": repo["line"]}
        for repo in repos
        if repo["rev"] is None and repo["repo"] not in UNPINNED_REPOS
    ]

    hook_lines: dict[str, list[int]] = {}
    for repo in repos:
        for hook in repo["hooks"]:
            hook_lines.setdefault(hook["id"], []).append(hook["line"])
    duplicate_hook_ids = [
        {"id": hook_id, "lines": lines} for hook_id, lines in sorted(hook_lines.items()) if len(lines) > 1
    ]

    return {
        "config_present": present,
        "repos": [
            {
                "repo": repo["repo"],
                "rev": repo["rev"],
                "line": repo["line"],
                "hook_ids": [hook["id"] for hook in repo["hooks"]],
            }
            for repo in repos
        ],
        "mutable_revs": mutable_revs,
        "missing_revs": missing_revs,
        "duplicate_hook_ids": duplicate_hook_ids,
        "ok": not (mutable_revs or missing_revs or duplicate_hook_ids),
    }
