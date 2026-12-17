"""Pinpoint nondeterminism between two builds of the same tar artifact.

``compare_reproducible_tars`` reads both archives (plain or gzip/bzip2/xz
compressed) without extracting anything to disk and reports:

- members present in only one archive;
- whether the ordered member name lists differ (ordering or duplicates);
- per-member differences in entry type, ``mode``, ``uid``, ``gid``,
  ``mtime``, link target, and the SHA-256 digest of regular file contents.

When a name occurs more than once in an archive, its last occurrence is
compared, matching what extraction would leave on disk.  Results are sorted so
the same inputs always produce an identical ``TarDiff``.  Unreadable or
malformed archives raise ``TarVerifyError`` whose message names only which
argument failed, never archive contents.
"""

from __future__ import annotations

import hashlib
import lzma
import tarfile
import zlib
from dataclasses import dataclass
from pathlib import Path

FIELDS = ("type", "mode", "uid", "gid", "mtime", "linkname", "sha256")

_CHUNK_SIZE = 1 << 16
_READ_ERRORS = (OSError, EOFError, tarfile.TarError, zlib.error, lzma.LZMAError)

FieldValue = int | float | str | None


class TarVerifyError(ValueError):
    """Raised when an input path is missing or is not a readable tar archive."""


@dataclass(frozen=True)
class EntryDifference:
    """One attribute of one member that differs between the two archives."""

    name: str
    field: str
    a: FieldValue
    b: FieldValue


@dataclass(frozen=True)
class TarDiff:
    """Every difference found between two tar archives.

    ``only_in_a``/``only_in_b`` are sorted member names; ``order_differs`` is
    true when the ordered name lists differ even though contents may match;
    ``differences`` is sorted by member name, then by position in ``FIELDS``.
    """

    only_in_a: tuple[str, ...]
    only_in_b: tuple[str, ...]
    order_differs: bool
    differences: tuple[EntryDifference, ...]

    @property
    def identical(self) -> bool:
        """True when the archives are reproducible copies of each other."""
        return not (
            self.only_in_a or self.only_in_b or self.order_differs or self.differences
        )

    @property
    def sources(self) -> tuple[str, ...]:
        """Distinct nondeterminism sources, in a stable order."""
        found = {d.field for d in self.differences}
        if self.only_in_a or self.only_in_b:
            found.add("members")
        if self.order_differs:
            found.add("order")
        order = ("members", "order", *FIELDS)
        return tuple(source for source in order if source in found)


def compare_reproducible_tars(path_a: Path, path_b: Path) -> TarDiff:
    """Compare two tar archives member by member and return a ``TarDiff``."""
    names_a, entries_a = _read_archive(Path(path_a), "path_a")
    names_b, entries_b = _read_archive(Path(path_b), "path_b")

    differences: list[EntryDifference] = []
    for name in sorted(entries_a.keys() & entries_b.keys()):
        attrs_a = entries_a[name]
        attrs_b = entries_b[name]
        for field in FIELDS:
            if attrs_a[field] != attrs_b[field]:
                differences.append(
                    EntryDifference(name, field, attrs_a[field], attrs_b[field])
                )

    return TarDiff(
        only_in_a=tuple(sorted(entries_a.keys() - entries_b.keys())),
        only_in_b=tuple(sorted(entries_b.keys() - entries_a.keys())),
        order_differs=names_a != names_b,
        differences=tuple(differences),
    )


def _read_archive(
    path: Path, label: str
) -> tuple[list[str], dict[str, dict[str, FieldValue]]]:
    """Return the ordered member names and per-name attributes of ``path``."""
    names: list[str] = []
    entries: dict[str, dict[str, FieldValue]] = {}
    try:
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                names.append(member.name)
                entries[member.name] = {
                    "type": _type_name(member),
                    "mode": member.mode,
                    "uid": member.uid,
                    "gid": member.gid,
                    "mtime": member.mtime,
                    "linkname": member.linkname
                    if member.issym() or member.islnk()
                    else None,
                    "sha256": _digest(archive, member),
                }
    except _READ_ERRORS as exc:
        raise TarVerifyError(f"{label} is not a readable tar archive") from exc
    return names, entries


def _type_name(member: tarfile.TarInfo) -> str:
    if member.isreg():
        return "file"
    if member.isdir():
        return "dir"
    if member.issym():
        return "symlink"
    if member.islnk():
        return "hardlink"
    if member.isfifo():
        return "fifo"
    if member.ischr():
        return "chardev"
    if member.isblk():
        return "blockdev"
    return "other"


def _digest(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str | None:
    """SHA-256 of a regular member's contents, or ``None`` for other types."""
    if not member.isreg():
        return None
    stream = archive.extractfile(member)
    if stream is None:
        return None
    digest = hashlib.sha256()
    with stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
