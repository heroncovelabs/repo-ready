"""Audit git tag names against the vMAJOR.MINOR.PATCH release convention.

Pure standard library. ``audit_semver_tags`` takes an iterable of tag names
(in the order they were created or listed) and reports:

- ``valid``: well-formed version tags, sorted ascending, de-duplicated.
- ``malformed``: names that do not match ``vMAJOR.MINOR.PATCH`` exactly
  (wrong prefix, missing/extra components, non-numeric parts, leading zeros,
  surrounding whitespace, empty names, non-strings).
- ``duplicates``: versions that appear more than once in the input.
- ``non_monotonic``: well-formed tags that are not strictly greater than the
  highest release seen before them (broken release sequence). Includes
  repeated versions.
- ``orphans``: alias of ``non_monotonic`` -- tags that sit off the single
  increasing release line.
- ``monotonic``: True when ``non_monotonic`` is empty.
- ``ok``: True when there are no malformed tags and the sequence is monotonic.
"""

from __future__ import annotations

import re
from typing import Iterable

__all__ = ["audit_semver_tags", "parse_semver_tag"]

_SEMVER_RE = re.compile(r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


def parse_semver_tag(name: object) -> tuple[int, int, int] | None:
    """Return ``(major, minor, patch)`` for a strict vX.Y.Z tag, else ``None``."""
    if not isinstance(name, str):
        return None
    match = _SEMVER_RE.match(name)
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _format(version: tuple[int, int, int]) -> str:
    return "v{}.{}.{}".format(*version)


def audit_semver_tags(tag_names: Iterable[str]) -> dict:
    """Audit tag names for semver syntax, duplicates and release ordering."""
    malformed: list[str] = []
    non_monotonic: list[str] = []
    duplicates: list[str] = []
    seen: set[tuple[int, int, int]] = set()
    dup_seen: set[tuple[int, int, int]] = set()
    highest: tuple[int, int, int] | None = None

    for raw in tag_names:
        version = parse_semver_tag(raw)
        if version is None:
            malformed.append(str(raw))
            continue
        if version in seen:
            if version not in dup_seen:
                dup_seen.add(version)
                duplicates.append(_format(version))
            non_monotonic.append(raw)
            continue
        seen.add(version)
        if highest is not None and version < highest:
            non_monotonic.append(raw)
        if highest is None or version > highest:
            highest = version

    valid = [_format(v) for v in sorted(seen)]
    monotonic = not non_monotonic
    return {
        "valid": valid,
        "malformed": malformed,
        "duplicates": duplicates,
        "non_monotonic": non_monotonic,
        "orphans": list(non_monotonic),
        "monotonic": monotonic,
        "ok": not malformed and monotonic,
    }
