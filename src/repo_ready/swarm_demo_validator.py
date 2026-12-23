"""Validate that steps within a swarm wave own disjoint file paths."""

from __future__ import annotations


def _normalize(path: str) -> str:
    text = path.strip().replace("\\", "/")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    return "/".join(parts)


def validate_wave_paths(wave_paths: dict[str, list[str]]) -> list[str]:
    """Return sorted conflict strings for a wave; ``[]`` means clean.

    ``wave_paths`` maps step id to the paths it edits. Reports paths that
    escape the repository (``..`` segment or leading ``/``), empty paths, and
    normalized paths claimed by more than one step.
    """
    if not isinstance(wave_paths, dict):
        raise TypeError("wave_paths must be a dict")
    conflicts: set[str] = set()
    owners: dict[str, set[str]] = {}
    for step, paths in wave_paths.items():
        if isinstance(paths, str) or not hasattr(paths, "__iter__"):
            raise TypeError(f"paths for step {step!r} must be a list of strings")
        for path in paths:
            if not isinstance(path, str):
                raise TypeError(f"path for step {step!r} must be a string")
            text = path.strip().replace("\\", "/")
            if text.startswith("/"):
                conflicts.add(f"path traversal: {step}: {path} (absolute path)")
                continue
            if ".." in text.split("/"):
                conflicts.add(f"path traversal: {step}: {path} ('..' segment)")
                continue
            norm = _normalize(path)
            if not norm:
                conflicts.add(f"empty path: {step}: {path!r}")
                continue
            owners.setdefault(norm, set()).add(str(step))
    for norm, steps in owners.items():
        if len(steps) > 1:
            conflicts.add(f"overlap: {norm} claimed by {', '.join(sorted(steps))}")
    return sorted(conflicts)
