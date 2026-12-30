"""Canonical SHA-256 file indexes: build, serialise and diff (variant d30a-240).

An index is a path-sorted set of regular files, each with its SHA-256 digest,
permission bits and size.  Paths are relative, ``/``-separated and
case-sensitive.  Every input is validated fail-closed: anything that is not
recognised raises :class:`DigestIndexError`.

Ignore globs:

* ``*``, ``?`` and ``[...]`` match within one path component;
* ``**``, as a whole component, matches any number of components (at least one
  when it ends the pattern);
* a pattern without ``/`` matches a component at any depth, otherwise it is
  anchored at the root; a trailing ``/`` matches directories only;
* matching a directory ignores everything below it.

Negation (``!``), leading ``/`` and backslashes are not supported and raise.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase

FORMAT_VERSION = 1
MAX_MODE = 0o7777
DEFAULT_ALLOWED_MODES = (0o644, 0o755)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_RECORD_KEYS = frozenset({"path", "sha256", "mode", "size"})
_CHUNK_SIZE = 65536


class DigestIndexError(ValueError):
    """Raised for invalid input or a file tree that cannot be indexed."""


@dataclass(frozen=True)
class IndexEntry:
    """One indexed file.  ``mode`` holds permission bits, e.g. ``0o644``."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        _check_mode(self.mode)
        if type(self.size) is not int or self.size < 0:
            raise DigestIndexError(f"size must be a non-negative integer: {self.size!r}")
        if (self.size == 0) != (self.sha256 == _EMPTY_SHA256):
            raise DigestIndexError(f"size and sha256 disagree about emptiness: {self.path!r}")


@dataclass(frozen=True)
class FileIndex:
    """An immutable index whose entries are always sorted by path."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(_check_iterable(self.entries, "entries"))
        if not all(isinstance(entry, IndexEntry) for entry in entries):
            raise DigestIndexError("entries must be IndexEntry instances")
        paths: set[str] = set()
        for entry in entries:
            if entry.path in paths:
                raise DigestIndexError(f"duplicate path: {entry.path!r}")
            paths.add(entry.path)
        for path in sorted(paths):
            parts = path.split("/")
            if any("/".join(parts[:end]) in paths for end in range(1, len(parts))):
                raise DigestIndexError(f"path is below another file: {path!r}")
        object.__setattr__(self, "entries", tuple(sorted(entries, key=lambda e: e.path)))

    def to_json(self) -> str:
        """Return the canonical JSON form (stable bytes for equal indexes)."""
        document = {"version": FORMAT_VERSION, "entries": [asdict(e) for e in self.entries]}
        return json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON form."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Change:
    """A path present on both sides whose content or mode differs."""

    old: IndexEntry
    new: IndexEntry

    @property
    def content_changed(self) -> bool:
        return self.old.sha256 != self.new.sha256

    @property
    def mode_changed(self) -> bool:
        return self.old.mode != self.new.mode


@dataclass(frozen=True)
class Rename(Change):
    """A removed and an added path with identical content."""


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each tuple sorted by (old) path."""

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[Change, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.renamed)


def is_ignored(path: str, ignore: Iterable[str], *, is_dir: bool = False) -> bool:
    """Return whether ``path`` (or a parent directory of it) matches ``ignore``."""
    _check_path(path)
    return _matches(path.split("/"), _compile(ignore), is_dir)


def index_from_records(
    records: Iterable[Mapping[str, object]], *, ignore: Iterable[str] = ()
) -> FileIndex:
    """Build an index from mappings with exactly path, sha256, mode and size.

    All records are validated, including ignored ones.
    """
    patterns = _compile(ignore)
    entries = []
    for record in _check_iterable(records, "records"):
        if not isinstance(record, Mapping) or set(record) != _RECORD_KEYS:
            raise DigestIndexError(f"record must have exactly {sorted(_RECORD_KEYS)}: {record!r}")
        entries.append(IndexEntry(**record))
    index = FileIndex(tuple(entries))
    return FileIndex(
        tuple(e for e in index.entries if not _matches(e.path.split("/"), patterns, False))
    )


def index_from_json(text: str) -> FileIndex:
    """Parse the JSON form written by :meth:`FileIndex.to_json`."""
    if not isinstance(text, str):
        raise DigestIndexError("index JSON must be a string")
    try:
        document = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise DigestIndexError(f"invalid index JSON: {exc}") from exc
    if not isinstance(document, dict) or set(document) != {"version", "entries"}:
        raise DigestIndexError("index JSON must have exactly 'version' and 'entries'")
    version = document["version"]
    if type(version) is not int or version != FORMAT_VERSION:
        raise DigestIndexError(f"unsupported index version: {version!r}")
    if not isinstance(document["entries"], list):
        raise DigestIndexError("'entries' must be a list")
    return index_from_records(document["entries"])


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> FileIndex:
    """Index the regular files under the directory ``root``.

    Symlinks and special files raise unless ignored; ignored directories are
    not entered.  Empty directories are not recorded.
    """
    patterns = _compile(ignore)
    entries: list[IndexEntry] = []
    pending = [("", os.fspath(root))]
    try:
        while pending:
            prefix, directory = pending.pop()
            with os.scandir(directory) as children:
                for child in sorted(children, key=lambda c: c.name):
                    path = prefix + child.name
                    is_dir = child.is_dir(follow_symlinks=False)
                    if _matches(path.split("/"), patterns, is_dir):
                        continue
                    if is_dir:
                        pending.append((path + "/", child.path))
                    elif child.is_file(follow_symlinks=False):
                        entries.append(_read_entry(path, child.path))
                    else:
                        raise DigestIndexError(f"not a regular file: {path!r}")
    except OSError as exc:
        raise DigestIndexError(f"cannot index tree: {exc}") from exc
    return FileIndex(tuple(entries))


def diff_indexes(old: FileIndex, new: FileIndex) -> IndexDiff:
    """Diff two indexes, pairing removed and added files of identical content.

    When several files share content, pairs with the same file name and mode
    are preferred, then the same name, then the same mode, then path order.
    Only paths missing from the other side can be renames.
    """
    if not isinstance(old, FileIndex) or not isinstance(new, FileIndex):
        raise DigestIndexError("diff_indexes expects two FileIndex instances")
    before = {e.path: e for e in old.entries}
    after = {e.path: e for e in new.entries}
    removed = [e for e in old.entries if e.path not in after]
    added = [e for e in new.entries if e.path not in before]
    modified = tuple(
        Change(e, after[e.path]) for e in old.entries if e.path in after and e != after[e.path]
    )

    renamed: list[Rename] = []
    tiers: tuple[Callable[[IndexEntry], Hashable], ...] = (
        lambda e: (e.sha256, e.size, _name(e), e.mode),
        lambda e: (e.sha256, e.size, _name(e)),
        lambda e: (e.sha256, e.size, e.mode),
        lambda e: (e.sha256, e.size),
    )
    for key in tiers:
        candidates: dict[Hashable, deque[IndexEntry]] = {}
        for entry in added:
            candidates.setdefault(key(entry), deque()).append(entry)
        unpaired = []
        for entry in removed:
            matches = candidates.get(key(entry))
            if matches:
                renamed.append(Rename(entry, matches.popleft()))
            else:
                unpaired.append(entry)
        removed = unpaired
        paired = {r.new.path for r in renamed}
        added = [e for e in added if e.path not in paired]

    renamed.sort(key=lambda r: r.old.path)
    return IndexDiff(tuple(added), tuple(removed), modified, tuple(renamed))


def check_modes(
    index: FileIndex, allowed: Iterable[int] = DEFAULT_ALLOWED_MODES
) -> tuple[IndexEntry, ...]:
    """Return the entries whose mode is not in ``allowed``, sorted by path."""
    if not isinstance(index, FileIndex):
        raise DigestIndexError("check_modes expects a FileIndex")
    modes = tuple(_check_iterable(allowed, "allowed"))
    if not modes:
        raise DigestIndexError("allowed modes must not be empty")
    for mode in modes:
        _check_mode(mode)
    return tuple(e for e in index.entries if e.mode not in modes)


def _name(entry: IndexEntry) -> str:
    return entry.path.rsplit("/", 1)[-1]


def _check_iterable(value: object, label: str) -> Iterable:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise DigestIndexError(f"{label} must be a collection, not {type(value).__name__}")
    return value


def _check_mode(mode: object) -> None:
    if type(mode) is not int or not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"mode must be an integer from 0 to 0o7777: {mode!r}")


def _check_path(path: object) -> None:
    if (
        not isinstance(path, str)
        or "\\" in path
        or any(ch < " " or ch == "\x7f" or "\ud800" <= ch <= "\udfff" for ch in path)
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise DigestIndexError(f"invalid relative path: {path!r}")


def _compile(ignore: Iterable[str]) -> list[tuple[tuple[str, ...], bool]]:
    """Validate globs into ``(components, directories_only)`` pairs."""
    compiled = []
    for pattern in _check_iterable(ignore, "ignore"):
        if not isinstance(pattern, str) or pattern.startswith("!"):
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        dir_only = pattern.endswith("/")
        body = pattern[:-1] if dir_only else pattern
        _check_path(body)
        parts = tuple(body.split("/"))
        for part in parts:
            if part != "**" and ("**" in part or not _valid_classes(part)):
                raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        compiled.append((parts if len(parts) > 1 else ("**", *parts), dir_only))
    return compiled


def _valid_classes(part: str) -> bool:
    """Reject unterminated ``[`` classes and reversed ranges such as ``[z-a]``."""
    start = part.find("[")
    while start != -1:
        first = start + 2 if part.startswith("!", start + 1) else start + 1
        end = part.find("]", first + 1)
        if end == -1:
            return False
        members = part[first:end]
        i = 0
        while i < len(members):
            if i + 2 < len(members) and members[i + 1] == "-":
                if members[i] > members[i + 2]:
                    return False
                i += 3
            else:
                i += 1
        start = part.find("[", end + 1)
    return True


def _matches(
    parts: list[str], patterns: list[tuple[tuple[str, ...], bool]], is_dir: bool
) -> bool:
    for pattern, dir_only in patterns:
        # reachable[n]: the pattern consumed so far matches exactly parts[:n].
        reachable = [True] + [False] * len(parts)
        for position, component in enumerate(pattern):
            if component == "**":
                least = 1 if position == len(pattern) - 1 else 0
                reachable = [any(reachable[: max(n - least + 1, 0)]) for n in range(len(parts) + 1)]
            else:
                reachable = [False] + [
                    reachable[n] and fnmatchcase(parts[n], component) for n in range(len(parts))
                ]
        last = len(parts) if is_dir or not dir_only else len(parts) - 1
        if any(reachable[1 : last + 1]):
            return True
    return False


def _read_entry(path: str, filename: str) -> IndexEntry:
    digest = hashlib.sha256()
    size = 0
    with open(filename, "rb") as handle:
        mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return IndexEntry(path, digest.hexdigest(), mode, size)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DigestIndexError("duplicate key in index JSON")
    return result
