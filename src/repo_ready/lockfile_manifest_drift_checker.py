"""Compare the dependency pins declared by two lockfile snapshots.

Pure standard library.  :func:`checkLockfileDrift` takes a ``before`` and an
``after`` snapshot and returns a :class:`LockfileDrift` listing:

``added``
    Dependencies that only ``after`` declares.
``removed``
    Dependencies that only ``before`` declares.
``changed``
    Dependencies both snapshots declare with a different specifier.
``unpinned``
    Dependencies of ``after`` that are not pinned to one exact version
    (``==1.2.3`` or ``===1.2.3``), e.g. ``>=1.0``, ``==1.*``, a URL or no
    specifier at all.

Each snapshot is either the text of a requirements-style lockfile or a
mapping of dependency name to specifier:

* In text, every requirement line is ``name[extras] specifier`` optionally
  followed by ``; markers``, pip options such as ``--hash=...`` and a
  ``# comment``.  Backslash continuations are joined, and blank lines,
  comments and option lines (``-r``, ``--index-url`` ...) are skipped.
* In a mapping, values are specifiers (``"==1.2"``, ``">=1"``), bare versions
  (``"1.2"``, read as ``"==1.2"``), or ``None``/``""`` for no specifier.

Names are matched after PEP 503 normalisation (``Foo_Bar`` is ``foo-bar``) and
reported with the spelling of the snapshot they come from: ``after`` for
added, changed and unpinned entries and ``before`` for removed ones.
Whitespace inside specifiers is ignored.  Every list is sorted by normalised
name, so the result depends only on the snapshots' contents.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["LockEntry", "LockfileDrift", "PinChange", "checkLockfileDrift"]

_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_REQUIREMENT_RE = re.compile(
    rf"(?P<name>{_NAME_RE.pattern})\s*(?:\[[^\]]*\])?\s*(?P<spec>[^;]*?)\s*(?:;.*)?"
)
_OPTION_RE = re.compile(r"\s+--?[A-Za-z].*")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*")
_EXACT_PIN_RE = re.compile(r"===?(?P<version>[^,*@=<>!~]+)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


@dataclass(frozen=True)
class LockEntry:
    """One declared dependency: its name and whitespace-free specifier."""

    name: str
    spec: str

    @property
    def pinned(self) -> bool:
        """Whether ``spec`` pins exactly one version."""
        return _EXACT_PIN_RE.fullmatch(self.spec) is not None

    @property
    def version(self) -> str | None:
        """The pinned version, or ``None`` when the entry is not pinned."""
        match = _EXACT_PIN_RE.fullmatch(self.spec)
        return match.group("version") if match else None


@dataclass(frozen=True)
class PinChange:
    """A dependency whose specifier differs between the two snapshots."""

    name: str
    before: str
    after: str


@dataclass(frozen=True)
class LockfileDrift:
    """Differences between two lockfile snapshots, each sorted by name."""

    added: tuple[LockEntry, ...] = ()
    removed: tuple[LockEntry, ...] = ()
    changed: tuple[PinChange, ...] = ()
    unpinned: tuple[LockEntry, ...] = ()

    @property
    def has_drift(self) -> bool:
        return bool(self.added or self.removed or self.changed)

    def to_dict(self) -> dict[str, list[dict[str, str]]]:
        return {
            "added": [asdict(entry) for entry in self.added],
            "removed": [asdict(entry) for entry in self.removed],
            "changed": [asdict(change) for change in self.changed],
            "unpinned": [asdict(entry) for entry in self.unpinned],
        }


def checkLockfileDrift(before: object, after: object) -> LockfileDrift:
    """Compare the pins declared by ``before`` and ``after``.

    Raises :class:`TypeError` for a snapshot that is neither text nor a
    mapping, and :class:`ValueError` for an unparseable requirement or a name
    declared twice with different specifiers.
    """
    old = _load(before, "before")
    new = _load(after, "after")
    changed = [
        PinChange(new[key].name, old[key].spec, new[key].spec)
        for key in sorted(old.keys() & new.keys())
        if old[key].spec != new[key].spec
    ]
    return LockfileDrift(
        added=tuple(new[key] for key in sorted(new.keys() - old.keys())),
        removed=tuple(old[key] for key in sorted(old.keys() - new.keys())),
        changed=tuple(changed),
        unpinned=tuple(new[key] for key in sorted(new) if not new[key].pinned),
    )


def _normalize_name(name: str) -> str:
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


def _normalize_spec(spec: str) -> str:
    return "".join(spec.split())


def _load(snapshot: object, label: str) -> dict[str, LockEntry]:
    if isinstance(snapshot, str):
        entries = _parse_text(snapshot, label)
    elif isinstance(snapshot, Mapping):
        entries = _parse_mapping(snapshot, label)
    else:
        raise TypeError(f"{label} must be lockfile text or a mapping, got {type(snapshot).__name__}")
    loaded: dict[str, LockEntry] = {}
    for where, entry in entries:
        key = _normalize_name(entry.name)
        previous = loaded.setdefault(key, entry)
        if previous.spec != entry.spec:
            raise ValueError(
                f"{label} {where}: {entry.name!r} is declared as both "
                f"{previous.spec!r} and {entry.spec!r}"
            )
    return loaded


def _parse_text(text: str, label: str) -> list[tuple[str, LockEntry]]:
    entries: list[tuple[str, LockEntry]] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        number = index + 1
        line = _COMMENT_RE.sub("", lines[index])
        while line.endswith("\\") and index + 1 < len(lines):
            index += 1
            line = line[:-1] + " " + _COMMENT_RE.sub("", lines[index])
        index += 1
        line = _OPTION_RE.sub("", line.rstrip("\\")).strip()
        if not line or line.startswith("-"):
            continue
        match = _REQUIREMENT_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"{label} line {number}: cannot parse requirement {line!r}")
        entry = LockEntry(match.group("name"), _normalize_spec(match.group("spec")))
        entries.append((f"line {number}", entry))
    return entries


def _parse_mapping(snapshot: Mapping, label: str) -> list[tuple[str, LockEntry]]:
    entries: list[tuple[str, LockEntry]] = []
    for name, spec in snapshot.items():
        if not isinstance(name, str) or _NAME_RE.fullmatch(name.strip()) is None:
            raise ValueError(f"{label}: invalid dependency name {name!r}")
        if spec is None:
            spec = ""
        if not isinstance(spec, str):
            raise TypeError(f"{label}: specifier for {name!r} must be a string or None")
        spec = _normalize_spec(spec)
        if spec[:1].isdigit():
            spec = "==" + spec
        entries.append((f"entry {name!r}", LockEntry(name.strip(), spec)))
    return entries
