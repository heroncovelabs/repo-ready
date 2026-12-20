"""Find exported names in a module inventory that no other module references.

``detectDeadExports(modules, references)`` is a pure, standard-library
analysis over data the caller already collected; nothing is imported, parsed
or executed.

Inputs
------
``modules`` maps a module name to the names it exports, for example
``{"pkg.util": ["helper", "Parser"]}``.  ``references`` maps the name of a
referencing module to the targets it uses, for example
``{"app.main": ["pkg.util:helper", "pkg.util.Parser.parse"]}``.  Referencing
modules do not have to appear in ``modules``.

Normalization
-------------
Module names are stripped of surrounding whitespace, path separators
(``/`` and ``\\``) become dots, a trailing ``.py`` is dropped and a trailing
``__init__`` segment names its package, so ``"src/pkg/__init__.py"`` is read
as ``src.pkg`` and ``"pkg/util.py"`` as ``pkg.util``.  Export names are
stripped of whitespace.  Names must be valid dotted identifiers (export names
a single identifier); anything else raises ``ValueError``.

A target is resolved against the inventory as follows:

* ``"module:Name"`` or ``"module:Name.attr"`` splits at the colon; the first
  attribute segment is the referenced export.
* ``"module.Name.attr"`` uses the longest dotted prefix naming an inventory
  module as the module and the next segment as the export.
* ``"module:*"`` or ``"module.*"`` (a star import) references every export of
  the module.

Targets naming no inventory module (third-party or standard-library names),
bare module references such as ``"pkg.util"`` and names a module does not
export are ignored.  A module never keeps its own exports alive: references
from the defining module are not counted.

Output
------
One :class:`DeadExport` per unreferenced export, de-duplicated and ordered by
``(module, name)``.

Errors
------
``TypeError`` when ``modules`` or ``references`` is not a mapping, when a
name list is a bare string or not iterable, or when a name is not a string.
``ValueError`` for a blank or malformed module, export or target name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["DeadExport", "detectDeadExports"]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_WILDCARD = "*"


@dataclass(frozen=True)
class DeadExport:
    """An exported ``name`` of ``module`` that no other module references."""

    module: str
    name: str

    @property
    def qualified_name(self) -> str:
        """The export spelled as ``module:name``."""
        return f"{self.module}:{self.name}"

    def to_dict(self) -> dict[str, Any]:
        return {"module": self.module, "name": self.name}


def detectDeadExports(
    modules: Mapping[str, Iterable[str]],
    references: Mapping[str, Iterable[str]],
) -> list[DeadExport]:
    """Return the exports in ``modules`` that no other module references.

    See the module docstring for the accepted inputs, how names and targets
    are normalized and which references count.

    Raises:
        TypeError: an argument or name has the wrong type.
        ValueError: a module, export or target name is malformed.
    """
    exports = _normalize_inventory(modules)
    used: set[tuple[str, str]] = set()
    for source, targets in _normalize_references(references):
        for target in targets:
            resolved = _resolve_target(target, exports)
            if resolved is None:
                continue
            module, name = resolved
            if module == source:
                continue
            if name == _WILDCARD:
                used.update((module, export) for export in exports[module])
            elif name in exports[module]:
                used.add((module, name))
    return [
        DeadExport(module=module, name=name)
        for module in sorted(exports)
        for name in sorted(exports[module])
        if (module, name) not in used
    ]


def _normalize_inventory(
    modules: Mapping[str, Iterable[str]],
) -> dict[str, set[str]]:
    """Return normalized module names mapped to their export name sets."""
    if not isinstance(modules, Mapping):
        raise TypeError(f"modules must be a mapping, got {type(modules).__name__}")
    exports: dict[str, set[str]] = {}
    for raw_module, raw_names in modules.items():
        module = _normalize_module(raw_module)
        names = exports.setdefault(module, set())
        for raw_name in _string_items(raw_names, f"exports of {raw_module!r}"):
            name = raw_name.strip()
            if not _IDENTIFIER.fullmatch(name):
                raise ValueError(
                    f"export name of {raw_module!r} is not an identifier: {raw_name!r}"
                )
            names.add(name)
    return exports


def _normalize_references(
    references: Mapping[str, Iterable[str]],
) -> list[tuple[str, list[str]]]:
    """Return ``(source module, stripped targets)`` pairs for ``references``."""
    if not isinstance(references, Mapping):
        raise TypeError(
            f"references must be a mapping, got {type(references).__name__}"
        )
    return [
        (
            _normalize_module(raw_source),
            [
                target.strip()
                for target in _string_items(
                    raw_targets, f"references of {raw_source!r}"
                )
            ],
        )
        for raw_source, raw_targets in references.items()
    ]


def _normalize_module(raw: object) -> str:
    """Return ``raw`` as a dotted module name (see the module docstring)."""
    if not isinstance(raw, str):
        raise TypeError(f"module names must be strings, got {type(raw).__name__}")
    module = raw.strip().replace("\\", ".").replace("/", ".")
    if module.endswith(".py"):
        module = module[: -len(".py")]
    if module.endswith(".__init__"):
        module = module[: -len(".__init__")]
    if not _DOTTED.fullmatch(module):
        raise ValueError(f"module name is not a valid dotted name: {raw!r}")
    return module


def _string_items(values: Iterable[str], what: str) -> list[str]:
    """Return ``values`` as a list of strings, rejecting a bare string."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(
        values, Iterable
    ):
        raise TypeError(f"{what} must be an iterable of strings")
    items = list(values)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{what} must be strings, got {type(item).__name__}")
    return items


def _resolve_target(
    target: str, exports: Mapping[str, set[str]]
) -> tuple[str, str] | None:
    """Return ``(module, export or "*")`` for ``target``, or ``None``.

    ``None`` means the target names no inventory module or no export of it.
    """
    if ":" in target:
        module, _, attribute = target.partition(":")
        module, attribute = module.strip(), attribute.strip()
        if not _DOTTED.fullmatch(module) or not (
            attribute == _WILDCARD or _DOTTED.fullmatch(attribute)
        ):
            raise ValueError(f"reference target is malformed: {target!r}")
        if module not in exports:
            return None
        return module, attribute.split(".", 1)[0]
    wildcard = target.endswith("." + _WILDCARD)
    dotted = target[: -len("." + _WILDCARD)] if wildcard else target
    if not _DOTTED.fullmatch(dotted):
        raise ValueError(f"reference target is malformed: {target!r}")
    if wildcard:
        return (dotted, _WILDCARD) if dotted in exports else None
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:cut])
        if module in exports:
            return module, parts[cut]
    return None
