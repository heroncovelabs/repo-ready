"""Build and diff canonical SHA-256 file indexes (digest_index, variant d30a-190).

``build_index`` hashes every regular file under a directory, ``DigestIndex``
serialises to one canonical JSON form, ``diff_indexes`` compares two indexes
and ``check_modes`` lists files with unexpected permission bits.

Paths are relative, ``/``-separated and sorted by code point.  Anything invalid
raises ``DigestIndexError``, including symlinks and special files that are not
ignored: nothing is skipped silently.  Empty directories are not recorded.

Ignore globs are case-sensitive and support ``*``, ``?``, ``[...]`` and ``**``:

- ``*``, ``?`` and ``[...]`` never cross a ``/``;
- a pattern without ``/`` matches a name at any depth, any other pattern is
  relative to the root;
- ``**`` must be a whole segment; it matches any number of directories, and at
  the end of a pattern it matches everything below;
- a trailing ``/`` matches directories only;
- an ignored directory is not entered.

Negation (``!``), backslash escapes and leading ``/`` are rejected.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
from pathlib import Path

FORMAT_VERSION = 1
MAX_MODE = 0o7777

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_ENTRY_KEYS = frozenset({"path", "sha256", "size", "mode"})
_INDEX_KEYS = frozenset({"version", "entries"})


class DigestIndexError(ValueError):
    """Raised for invalid input or a tree that cannot be indexed exactly."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative path, content digest, size and mode bits."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError("sha256 must be 64 lowercase hex digits")
        if type(self.size) is not int or self.size < 0:
            raise DigestIndexError("size must be a non-negative integer")
        if (self.size == 0) != (self.sha256 == _EMPTY_SHA256):
            raise DigestIndexError("size and sha256 disagree about empty content")
        _check_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of file entries, kept sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (tuple, list)) or not all(
            isinstance(entry, FileEntry) for entry in self.entries
        ):
            raise DigestIndexError("entries must be a tuple or list of FileEntry")
        ordered = tuple(sorted(self.entries, key=lambda entry: entry.path))
        paths = {entry.path for entry in ordered}
        if len(paths) != len(ordered):
            raise DigestIndexError("duplicate path in index")
        for path in paths:
            parts = path.split("/")
            if any("/".join(parts[:end]) in paths for end in range(1, len(parts))):
                raise DigestIndexError(f"path is below another file: {path!r}")
        object.__setattr__(self, "entries", ordered)

    def to_json(self) -> str:
        """Return the canonical JSON text of this index."""
        document = {
            "version": FORMAT_VERSION,
            "entries": [asdict(entry) for entry in self.entries],
        }
        return (
            json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical JSON, encoded as UTF-8."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EntryChange:
    """The old and new entry for a changed or renamed file."""

    before: FileEntry
    after: FileEntry


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes, each tuple in path order.

    A path whose content and mode both changed appears in ``modified`` and in
    ``mode_changed``.  ``renamed`` is ordered by old path; a rename that also
    changed mode is reported there only.
    """

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    modified: tuple[EntryChange, ...] = ()
    mode_changed: tuple[EntryChange, ...] = ()
    renamed: tuple[EntryChange, ...] = ()

    @property
    def identical(self) -> bool:
        """True when nothing differs."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def parse_index(text: str) -> DigestIndex:
    """Parse JSON in the ``DigestIndex.to_json`` layout, rejecting anything extra."""
    if not isinstance(text, str):
        raise DigestIndexError("index text must be a string")
    try:
        document = json.loads(text, object_pairs_hook=_unique_object)
    except DigestIndexError:
        raise
    except (ValueError, RecursionError) as exc:  # includes oversized integers
        raise DigestIndexError("index is not valid JSON") from exc
    if not isinstance(document, dict) or document.keys() != _INDEX_KEYS:
        raise DigestIndexError("index must have exactly the keys: entries, version")
    version = document["version"]
    if type(version) is not int or version != FORMAT_VERSION:
        raise DigestIndexError("unsupported index version")
    records = document["entries"]
    if not isinstance(records, list):
        raise DigestIndexError("entries must be a list")
    entries: list[FileEntry] = []
    for record in records:
        if not isinstance(record, dict) or record.keys() != _ENTRY_KEYS:
            raise DigestIndexError("entry must have exactly the keys: mode, path, sha256, size")
        entries.append(FileEntry(**record))
    return DigestIndex(tuple(entries))


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ignore glob matches."""
    patterns = _compile_globs(ignore)
    if not isinstance(root, (str, os.PathLike)) or not os.fspath(root):
        raise DigestIndexError("root must be a non-empty path")
    top = Path(root)
    if not top.is_dir():
        raise DigestIndexError("root is not a directory")
    entries: list[FileEntry] = []
    pending: list[tuple[Path, tuple[str, ...]]] = [(top, ())]
    try:
        while pending:
            directory, parents = pending.pop()
            with os.scandir(directory) as children:
                for child in sorted(children, key=lambda item: item.name):
                    parts = (*parents, child.name)
                    is_dir = child.is_dir(follow_symlinks=False)
                    if _is_ignored(parts, is_dir, patterns):
                        continue
                    if is_dir:
                        pending.append((Path(child.path), parts))
                    elif child.is_file(follow_symlinks=False):
                        entries.append(_hash_file(child.path, "/".join(parts)))
                    else:
                        raise DigestIndexError(
                            f"not a regular file or directory: {'/'.join(parts)!r}"
                        )
    except OSError as exc:
        raise DigestIndexError("tree could not be read") from exc
    return DigestIndex(tuple(entries))


def diff_indexes(before: DigestIndex, after: DigestIndex) -> IndexDiff:
    """Compare two indexes, pairing removed and added files with equal content.

    Files with identical content are paired one to one: first those whose mode
    also matches, then the rest, each in path order.  This includes empty files.
    Unpaired files stay in ``added`` or ``removed``.
    """
    if not isinstance(before, DigestIndex) or not isinstance(after, DigestIndex):
        raise DigestIndexError("diff_indexes needs two DigestIndex values")
    old = {entry.path: entry for entry in before.entries}
    new = {entry.path: entry for entry in after.entries}
    common = [EntryChange(old[path], new[path]) for path in sorted(old.keys() & new.keys())]
    removed = {path: old[path] for path in sorted(old.keys() - new.keys())}
    added = {path: new[path] for path in sorted(new.keys() - old.keys())}

    renamed: list[EntryChange] = []
    for match_mode in (True, False):
        candidates: dict[tuple[str, int, int | None], list[FileEntry]] = {}
        for entry in reversed(added.values()):
            key = (entry.sha256, entry.size, entry.mode if match_mode else None)
            candidates.setdefault(key, []).append(entry)
        for entry in list(removed.values()):
            key = (entry.sha256, entry.size, entry.mode if match_mode else None)
            if candidates.get(key):
                target = candidates[key].pop()
                renamed.append(EntryChange(entry, target))
                del removed[entry.path], added[target.path]

    return IndexDiff(
        added=tuple(added.values()),
        removed=tuple(removed.values()),
        modified=tuple(
            c for c in common
            if (c.before.sha256, c.before.size) != (c.after.sha256, c.after.size)
        ),
        mode_changed=tuple(c for c in common if c.before.mode != c.after.mode),
        renamed=tuple(sorted(renamed, key=lambda c: c.before.path)),
    )


def check_modes(
    index: DigestIndex, allowed: Iterable[int] = (0o644, 0o755)
) -> tuple[FileEntry, ...]:
    """Return the entries whose mode is not one of ``allowed``, in path order."""
    if not isinstance(index, DigestIndex):
        raise DigestIndexError("check_modes needs a DigestIndex")
    if not isinstance(allowed, Iterable):
        raise DigestIndexError("allowed must be an iterable of modes")
    modes = tuple(allowed)
    for mode in modes:
        _check_mode(mode)
    return tuple(entry for entry in index.entries if entry.mode not in modes)


def _check_mode(mode: object) -> None:
    if type(mode) is not int or not 0 <= mode <= MAX_MODE:
        raise DigestIndexError("mode must be an integer from 0 to 0o7777")


def _check_path(path: object) -> None:
    if not isinstance(path, str) or "\0" in path or "\\" in path:
        raise DigestIndexError(f"invalid path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path must be relative and normalised: {path!r}")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path is not valid UTF-8: {path!r}") from exc


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DigestIndexError("duplicate key in index JSON")
    return result


def _compile_globs(ignore: Iterable[str]) -> list[tuple[tuple[str, ...], bool]]:
    """Validate globs and return ``(segments, directories_only)`` pairs."""
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be a collection of glob strings")
    compiled: list[tuple[tuple[str, ...], bool]] = []
    for pattern in ignore:
        if (
            not isinstance(pattern, str)
            or pattern.startswith("!")
            or "\0" in pattern
            or "\\" in pattern
        ):
            raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        directories_only = pattern.endswith("/")
        segments = tuple(pattern.removesuffix("/").split("/"))
        for segment in segments:
            if (
                segment in ("", ".", "..")
                or ("**" in segment and segment != "**")
                or not _brackets_valid(segment)
            ):
                raise DigestIndexError(f"invalid ignore glob: {pattern!r}")
        if len(segments) == 1:
            segments = ("**", *segments)
        compiled.append((segments, directories_only))
    return compiled


def _brackets_valid(segment: str) -> bool:
    """True when every ``[`` opens a closed class without reversed ranges."""
    start = segment.find("[")
    while start != -1:
        first = start + 1
        if segment[first : first + 1] == "!":
            first += 1
        end = segment.find("]", first + 1)
        if end == -1:
            return False
        body = segment[first:end]
        index = 0
        while index < len(body):
            if index + 2 < len(body) and body[index + 1] == "-":
                if body[index] > body[index + 2]:
                    return False
                index += 3
            else:
                index += 1
        start = segment.find("[", end + 1)
    return True


def _is_ignored(
    parts: tuple[str, ...], is_dir: bool, patterns: list[tuple[tuple[str, ...], bool]]
) -> bool:
    return any(
        (is_dir or not directories_only) and _matches(segments, parts)
        for segments, directories_only in patterns
    )


def _matches(segments: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    # reachable holds each count of path parts the segments so far can consume.
    reachable = {0}
    for position, segment in enumerate(segments):
        if not reachable:
            return False
        if segment == "**":
            lowest = min(reachable) + (position == len(segments) - 1)
            reachable = set(range(lowest, len(parts) + 1))
        else:
            reachable = {
                used + 1
                for used in reachable
                if used < len(parts) and fnmatchcase(parts[used], segment)
            }
    return len(parts) in reachable


def _hash_file(location: str, path: str) -> FileEntry:
    """Hash one file without following a symlink swapped in after listing."""
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, name, 0)
    digest = hashlib.sha256()
    size = 0
    with os.fdopen(os.open(location, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise DigestIndexError(f"not a regular file or directory: {path!r}")
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return FileEntry(path, digest.hexdigest(), size, stat.S_IMODE(info.st_mode))
