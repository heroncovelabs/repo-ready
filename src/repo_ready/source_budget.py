"""Deterministic source-tree size budget analysis.

``analyze_source_budget`` walks a repository without following symlinks,
skipping the ``.git`` directory, and sums the sizes of regular files.  The
resulting :class:`BudgetReport` states how far the tree is under or over a byte
limit and lists the largest files, the largest top-level directories, and
non-code archive/dump files that are usually accidental additions.

Only ``lstat`` metadata is consulted: file contents are never read, symlinks
are counted but never traversed or sized, and unreadable entries are skipped.
All listings are sorted by size descending, then by POSIX relative path.
"""

from __future__ import annotations

import os
import stat
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LIMIT_BYTES = 134_217_728  # 128 MiB
DEFAULT_TOP_N = 15

SKIPPED_DIRS = frozenset({".git"})

#: Lower-case filename suffixes treated as archives, binary packages or dumps.
OFFENDER_SUFFIXES = (
    ".7z",
    ".bak",
    ".bz2",
    ".db",
    ".dmp",
    ".dump",
    ".egg",
    ".gz",
    ".hprof",
    ".heapsnapshot",
    ".iso",
    ".jar",
    ".mdmp",
    ".pcap",
    ".rar",
    ".sql",
    ".sqlite",
    ".sqlite3",
    ".tar",
    ".tgz",
    ".war",
    ".whl",
    ".xz",
    ".zip",
    ".zst",
)


@dataclass(frozen=True)
class BudgetReport:
    """Size budget summary for a repository tree.

    Every listing is a tuple of ``(relpath, size_bytes)`` pairs using POSIX
    paths relative to the repository root, sorted by size descending and then
    by path.  ``largest_files`` and ``largest_dirs`` hold at most ``top_n``
    entries; ``offenders`` lists every archive/dump file found.
    """

    total_bytes: int
    limit_bytes: int
    headroom_bytes: int
    overage_bytes: int
    file_count: int
    symlink_count: int
    largest_files: tuple[tuple[str, int], ...]
    largest_dirs: tuple[tuple[str, int], ...]
    offenders: tuple[tuple[str, int], ...]

    @property
    def within_budget(self) -> bool:
        """Return ``True`` when ``total_bytes`` does not exceed the limit."""
        return self.overage_bytes == 0


def analyze_source_budget(
    repo_root: Path,
    *,
    limit_bytes: int = DEFAULT_LIMIT_BYTES,
    top_n: int = DEFAULT_TOP_N,
) -> BudgetReport:
    """Measure the regular files under ``repo_root`` against ``limit_bytes``.

    Raises ``TypeError`` if ``limit_bytes`` or ``top_n`` is not an ``int`` and
    ``ValueError`` if either is negative or ``repo_root`` is not a directory.
    """
    _require_non_negative_int("limit_bytes", limit_bytes)
    _require_non_negative_int("top_n", top_n)
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise ValueError("repo_root must be an existing directory")

    files: list[tuple[str, int]] = []
    dir_totals: defaultdict[str, int] = defaultdict(int)
    symlink_count = 0

    # os.walk does not descend into symlinked directories; errors are skipped.
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        kept_dirs: list[str] = []
        for name in dirnames:
            if name in SKIPPED_DIRS:
                continue
            if (base / name).is_symlink():
                symlink_count += 1
                continue
            kept_dirs.append(name)
        dirnames[:] = sorted(kept_dirs)
        if base == root:
            for name in dirnames:
                dir_totals[name] = 0

        for name in filenames:
            path = base / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                symlink_count += 1
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            rel = path.relative_to(root).as_posix()
            files.append((rel, info.st_size))
            top, sep, _ = rel.partition("/")
            if sep:
                dir_totals[top] += info.st_size

    total = sum(size for _, size in files)
    offenders = [(rel, size) for rel, size in files if _is_offender(rel)]
    return BudgetReport(
        total_bytes=total,
        limit_bytes=limit_bytes,
        headroom_bytes=max(limit_bytes - total, 0),
        overage_bytes=max(total - limit_bytes, 0),
        file_count=len(files),
        symlink_count=symlink_count,
        largest_files=_largest(files, top_n),
        largest_dirs=_largest(dir_totals.items(), top_n),
        offenders=_largest(offenders, len(offenders)),
    )


def _require_non_negative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _is_offender(relpath: str) -> bool:
    return relpath.rsplit("/", 1)[-1].lower().endswith(OFFENDER_SUFFIXES)


def _largest(entries: Iterable[tuple[str, int]], limit: int) -> tuple[tuple[str, int], ...]:
    ordered = sorted(entries, key=lambda entry: (-entry[1], entry[0]))
    return tuple(ordered[:limit])
