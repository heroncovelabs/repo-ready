"""Compute added, removed and changed dotted keys between two parsed TOML mappings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class TomlDiffError(ValueError):
    """Raised when an input is not a valid parsed TOML mapping."""


@dataclass(frozen=True)
class TomlKeyDiff:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


def flatten_toml(data: Mapping[str, Any], *, name: str = "mapping") -> dict[str, Any]:
    """Flatten nested mappings into dotted keys. Empty tables stay as leaves."""
    if not isinstance(data, Mapping):
        raise TomlDiffError(f"{name} must be a mapping, got {type(data).__name__}")
    out: dict[str, Any] = {}
    _walk(data, "", out, name)
    return out


def _walk(data: Mapping[Any, Any], prefix: str, out: dict[str, Any], name: str) -> None:
    for key, value in data.items():
        if not isinstance(key, str):
            raise TomlDiffError(f"{name}: key {key!r} must be a string")
        if key == "":
            raise TomlDiffError(f"{name}: empty key under {prefix.rstrip('.') or '<root>'!r}")
        if "." in key:
            raise TomlDiffError(f"{name}: key {key!r} contains '.' which is ambiguous")
        path = prefix + key
        if isinstance(value, Mapping) and value:
            _walk(value, path + ".", out, name)
        else:
            out[path] = value


def _same(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        return a == b  # only empty tables reach here
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def diff_toml_keys(old: Mapping[str, Any], new: Mapping[str, Any]) -> TomlKeyDiff:
    """Return sorted added, removed and changed dotted keys."""
    flat_old = flatten_toml(old, name="old")
    flat_new = flatten_toml(new, name="new")
    added = sorted(k for k in flat_new if k not in flat_old)
    removed = sorted(k for k in flat_old if k not in flat_new)
    changed = sorted(
        k for k in flat_old if k in flat_new and not _same(flat_old[k], flat_new[k])
    )
    return TomlKeyDiff(tuple(added), tuple(removed), tuple(changed))
