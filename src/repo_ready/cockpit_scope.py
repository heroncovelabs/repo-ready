"""Audit that cockpit steps claim disjoint sets of files.

:func:`audit_step_scopes` takes a mapping of step name to the POSIX paths that
step may touch.  It normalizes every path, then reports:

* ``collisions`` - normalized paths claimed by two or more different steps.
* ``invalid_paths`` - paths that escape the repository: any ``..`` segment or a
  leading ``/``.  Each entry is ``"<step>:<raw path>"`` so the offender is named.

Only exact normalized file paths are compared.  Repeating a path inside one
step is not a collision.  Standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

_ROOT = "."


def normalize_posix_path(path: str) -> str:
    """Return ``path`` as a normalized POSIX path without leading ``/``.

    Empty and ``.`` segments and repeated slashes are dropped, and a trailing
    slash is removed.  A path that reduces to nothing becomes ``"."``.
    Raises :class:`ValueError` for non-strings and blank strings.  Traversal
    is not rejected here; :func:`audit_step_scopes` reports it instead.
    """
    if not isinstance(path, str):
        raise ValueError(f"path must be a string, got {type(path).__name__}")
    if not path.strip():
        raise ValueError("path must be a non-empty string")
    parts = [part for part in path.split("/") if part not in ("", ".")]
    return "/".join(parts) or _ROOT


def _is_invalid(path: str) -> bool:
    """Return whether a raw path escapes the repository root."""
    if path.startswith("/"):
        return True
    return any(part == ".." for part in path.split("/"))


def audit_step_scopes(step_paths: dict[str, list[str]]) -> dict:
    """Check that the steps in ``step_paths`` own disjoint file sets.

    ``step_paths`` maps a non-empty step name to a list of POSIX paths.
    Returns ``{"ok": bool, "collisions": [...], "invalid_paths": [...]}``
    where ``collisions`` is the sorted list of normalized paths claimed by more
    than one step, and ``invalid_paths`` is the sorted list of
    ``"<step>:<raw path>"`` strings for paths with a ``..`` segment or a leading
    ``/``.  Invalid paths are excluded from the collision check.  ``ok`` is
    ``True`` only when both lists are empty.  An empty mapping is ``ok``.

    Raises :class:`ValueError` for a non-mapping, a blank or non-string step
    name, a step value that is not a list of strings, or a blank path.
    """
    if not isinstance(step_paths, Mapping):
        raise ValueError(
            f"step_paths must be a mapping, got {type(step_paths).__name__}"
        )

    owners: dict[str, set[str]] = {}
    invalid: set[str] = set()
    for step, paths in step_paths.items():
        if not isinstance(step, str) or not step.strip():
            raise ValueError("step name must be a non-empty string")
        if isinstance(paths, str) or not isinstance(paths, Sequence):
            raise ValueError(f"step {step!r}: paths must be a list of strings")
        for raw in paths:
            if not isinstance(raw, str):
                raise ValueError(f"step {step!r}: path must be a string")
            if not raw.strip():
                raise ValueError(f"step {step!r}: path must be a non-empty string")
            if _is_invalid(raw.strip()):
                invalid.add(f"{step}:{raw}")
                continue
            normalized = normalize_posix_path(raw)
            owners.setdefault(normalized, set()).add(step)

    collisions = sorted(path for path, claimed in owners.items() if len(claimed) > 1)
    invalid_paths = sorted(invalid)
    return {
        "ok": not collisions and not invalid_paths,
        "collisions": collisions,
        "invalid_paths": invalid_paths,
    }
