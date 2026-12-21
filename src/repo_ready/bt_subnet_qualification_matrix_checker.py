"""Compare a miner's declared toolchain capabilities against Graded cells.

Pure standard library.  :func:`check_qualification_matrix` takes

* ``declared`` -- the miner's declared toolchain capabilities, a mapping of
  toolchain name to one version or an iterable of versions
  (``{"python": ["3.11", "3.12"], "node": "20"}``), and
* ``cells`` -- the Graded qualification cells, either mappings or
  :class:`QualificationCell` instances.  A cell has a ``cell_id``, a
  ``repo_visibility`` (``"public repo"`` or ``"private repo"``), an
  ``active`` flag (default true) and ``requirements`` (the same shape as
  ``declared``).

Only active cells are checked.  Toolchain names compare case-insensitively
and versions compare after stripping a leading ``v``; a declared version
satisfies a requirement when it equals it or is more specific
(``3.12.1`` satisfies ``3.12``).  A requirement of ``*`` accepts any declared
version of that toolchain.

A cell is ``qualified`` when every required toolchain has an accepted version
declared; otherwise its missing toolchains are listed.  The report is
deterministic: cells keep input order and missing entries are sorted.
Invalid input raises :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CellResult",
    "QualificationCell",
    "QualificationReport",
    "VISIBILITIES",
    "check_qualification_matrix",
]

VISIBILITIES = ("public repo", "private repo")


@dataclass(frozen=True)
class QualificationCell:
    """One Graded qualification cell."""

    cell_id: str
    requirements: Mapping[str, Any]
    repo_visibility: str = "public repo"
    active: bool = True


@dataclass(frozen=True)
class CellResult:
    """Outcome of checking one active Graded cell."""

    cell_id: str
    repo_visibility: str
    qualified: bool
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class QualificationReport:
    """Outcome of comparing declared capabilities with Graded cells."""

    results: tuple[CellResult, ...] = field(default_factory=tuple)
    skipped: tuple[str, ...] = ()

    @property
    def qualified(self) -> tuple[str, ...]:
        return tuple(r.cell_id for r in self.results if r.qualified)

    @property
    def unqualified(self) -> tuple[str, ...]:
        return tuple(r.cell_id for r in self.results if not r.qualified)

    @property
    def ok(self) -> bool:
        return all(r.qualified for r in self.results)


def _version(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"invalid version: {value!r}")
    text = str(value).strip().lower()
    if text.startswith("v"):
        text = text[1:]
    if not text:
        raise ValueError("empty version")
    return text


def _normalise(spec: Any, what: str) -> dict[str, tuple[str, ...]]:
    if not isinstance(spec, Mapping):
        raise ValueError(f"{what} must be a mapping")
    out: dict[str, tuple[str, ...]] = {}
    for name, versions in spec.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{what}: invalid toolchain name {name!r}")
        key = name.strip().lower()
        if isinstance(versions, (str, int, float)) and not isinstance(versions, bool):
            items: Iterable[Any] = [versions]
        elif isinstance(versions, Iterable) and not isinstance(versions, Mapping):
            items = versions
        else:
            raise ValueError(f"{what}: invalid versions for {name!r}")
        merged = set(out.get(key, ())) | {_version(v) for v in items}
        out[key] = tuple(sorted(merged))
    return out


def _accepts(required: str, declared: str) -> bool:
    return required == "*" or declared == required or declared.startswith(required + ".")


def _as_cell(raw: Any) -> QualificationCell:
    if isinstance(raw, QualificationCell):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("cell must be a mapping or QualificationCell")
    return QualificationCell(
        cell_id=raw.get("cell_id"),  # type: ignore[arg-type]
        requirements=raw.get("requirements"),  # type: ignore[arg-type]
        repo_visibility=raw.get("repo_visibility", "public repo"),
        active=raw.get("active", True),
    )


def check_qualification_matrix(
    declared: Mapping[str, Any], cells: Iterable[Any]
) -> QualificationReport:
    """Check declared toolchain capabilities against active Graded cells."""
    caps = _normalise(declared, "declared")
    results: list[CellResult] = []
    skipped: list[str] = []
    seen: set[str] = set()
    for raw in cells:
        cell = _as_cell(raw)
        if not isinstance(cell.cell_id, str) or not cell.cell_id.strip():
            raise ValueError("cell_id must be a non-empty string")
        if cell.cell_id in seen:
            raise ValueError(f"duplicate cell_id: {cell.cell_id!r}")
        seen.add(cell.cell_id)
        if cell.repo_visibility not in VISIBILITIES:
            raise ValueError(f"invalid repo_visibility: {cell.repo_visibility!r}")
        if not isinstance(cell.active, bool):
            raise ValueError("active must be a bool")
        reqs = _normalise(cell.requirements, f"cell {cell.cell_id!r} requirements")
        if not cell.active:
            skipped.append(cell.cell_id)
            continue
        missing = sorted(
            name
            for name, versions in reqs.items()
            if not any(_accepts(r, d) for r in versions for d in caps.get(name, ()))
        )
        results.append(
            CellResult(cell.cell_id, cell.repo_visibility, not missing, tuple(missing))
        )
    return QualificationReport(tuple(results), tuple(skipped))
