"""Lint a Makefile target inventory for common rule mistakes.

``lintMakefileTargets(targets, options)`` inspects an injected inventory of
Makefile rules -- nothing is read from disk or executed -- and returns
:class:`MakefileLintFinding` records for:

- ``missing-phony`` (warning): a target whose name does not look like a file
  is not declared ``.PHONY``, so a stray file of that name silently disables it;
- ``duplicate-target`` (warning): a target defined more than once, one
  finding per repeated definition;
- ``recipe-not-tab-indented`` (error): a non-blank recipe line that does not
  start with a tab, which make rejects with "missing separator";
- ``undeclared-dependency`` (error): a dependency that is neither a target of
  the inventory, a known target, nor a file-like name.

Inventory shape
---------------
``targets`` is an iterable of mappings, one per rule definition:

- ``name`` (required): the target name, a non-blank string;
- ``dependencies``: iterable of dependency names (default empty);
- ``recipe``: iterable of raw recipe lines including their leading
  whitespace (default empty);
- ``phony``: ``True`` when the target is listed in ``.PHONY`` (default
  ``False``);
- ``line``: the 1-based line of the rule in the Makefile, or ``None``.

A name *looks like a file* when it contains ``/``, ``.``, ``%`` or ``$``:
paths, pattern rules and variable references.  Such targets need no phony
declaration and such dependencies are left for make to resolve on disk.
Special targets whose names start with ``.`` (``.PHONY``, ``.DEFAULT``, ...)
are only checked for recipe indentation.

Options
-------
``options`` is ``None`` or a mapping with any of:

- ``knownTargets``: names defined elsewhere (included Makefiles, real files
  without an extension) that dependencies may refer to;
- ``phonyExempt``: target names that intentionally lack a phony declaration.

Findings are reported in inventory order and, within one definition, in the
order of the list above, so the result depends only on the input.

Errors
------
``TypeError`` for wrongly typed inputs (including bare strings where an
iterable of names or lines is expected) and ``ValueError`` for a missing or
blank name, a non-positive line number or an unknown key.  Error messages name the
kind of value at fault, never the value itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "MakefileLintFinding",
    "lintMakefileTargets",
    "lint_makefile_targets",
]

_OPTION_KEYS = frozenset({"knownTargets", "phonyExempt"})
_TARGET_KEYS = frozenset({"name", "dependencies", "recipe", "phony", "line"})
_FILE_MARKERS = ("/", ".", "%", "$")


@dataclass(frozen=True)
class MakefileLintFinding:
    """One lint problem found for a target definition.

    ``line`` is the rule's line from the inventory, or ``None`` when the
    inventory did not provide one.
    """

    code: str
    severity: str
    target: str
    message: str
    line: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "code": self.code,
            "severity": self.severity,
            "target": self.target,
            "message": self.message,
            "line": self.line,
        }


@dataclass(frozen=True)
class _Target:
    """A validated target definition."""

    name: str
    dependencies: tuple[str, ...]
    recipe: tuple[str, ...]
    phony: bool
    line: int | None


def lintMakefileTargets(
    targets: Iterable[Mapping[str, object]],
    options: Mapping[str, object] | None = None,
) -> list[MakefileLintFinding]:
    """Return the lint findings for the Makefile target inventory ``targets``.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    missing or blank names, non-positive line numbers or unknown keys.
    """
    definitions = _normalize_targets(targets)
    known_targets, phony_exempt = _normalize_options(options)
    declared = {target.name for target in definitions} | known_targets

    findings: list[MakefileLintFinding] = []
    first_line: dict[str, int | None] = {}
    for target in definitions:
        if not _is_special(target.name):
            if (
                not target.phony
                and not _looks_like_file(target.name)
                and target.name not in phony_exempt
            ):
                findings.append(
                    _finding(
                        "missing-phony",
                        "warning",
                        target,
                        "target does not name a file but is not declared .PHONY",
                    )
                )
            if target.name in first_line:
                findings.append(
                    _finding(
                        "duplicate-target",
                        "warning",
                        target,
                        f"target is already defined{_at_line(first_line[target.name])}",
                    )
                )
            else:
                first_line[target.name] = target.line

        for number, recipe_line in enumerate(target.recipe, start=1):
            if recipe_line.strip() and not recipe_line.startswith("\t"):
                findings.append(
                    _finding(
                        "recipe-not-tab-indented",
                        "error",
                        target,
                        f"recipe line {number} is not indented with a tab",
                    )
                )

        if not _is_special(target.name):
            for dependency in target.dependencies:
                if dependency not in declared and not _looks_like_file(dependency):
                    findings.append(
                        _finding(
                            "undeclared-dependency",
                            "error",
                            target,
                            f"dependency '{dependency}' is not a declared target",
                        )
                    )
    return findings


#: Snake-case spelling of :func:`lintMakefileTargets`.
lint_makefile_targets = lintMakefileTargets


def _finding(
    code: str, severity: str, target: _Target, message: str
) -> MakefileLintFinding:
    return MakefileLintFinding(
        code=code,
        severity=severity,
        target=target.name,
        message=message,
        line=target.line,
    )


def _at_line(line: int | None) -> str:
    return f" at line {line}" if line is not None else ""


def _is_special(name: str) -> bool:
    """``True`` for make's special built-in targets such as ``.PHONY``."""
    return name.startswith(".")


def _looks_like_file(name: str) -> bool:
    """``True`` for paths, pattern rules and variable references."""
    return any(marker in name for marker in _FILE_MARKERS)


def _normalize_targets(targets: object) -> list[_Target]:
    """Validate the inventory and return its definitions in order."""
    entries = _iterable(targets, "targets")
    return [_normalize_target(entry) for entry in entries]


def _normalize_target(entry: object) -> _Target:
    if not isinstance(entry, Mapping):
        raise TypeError("target entry must be a mapping")
    unknown = set(entry) - _TARGET_KEYS
    if unknown:
        raise ValueError("target entry has unknown keys")
    if "name" not in entry:
        raise ValueError("target entry must have a name")
    name = _check_name(entry["name"], "target name")
    dependencies = tuple(
        _check_name(dependency, "dependency name")
        for dependency in _iterable(entry.get("dependencies", ()), "dependencies")
    )
    recipe = tuple(_recipe_lines(entry.get("recipe", ())))
    phony = entry.get("phony", False)
    if not isinstance(phony, bool):
        raise TypeError("phony must be a bool")
    line = entry.get("line")
    if line is not None:
        if isinstance(line, bool) or not isinstance(line, int):
            raise TypeError("line must be an int or None")
        if line < 1:
            raise ValueError("line must be positive")
    return _Target(name, dependencies, recipe, phony, line)


def _recipe_lines(recipe: object) -> list[str]:
    lines: list[str] = []
    for line in _iterable(recipe, "recipe"):
        if not isinstance(line, str):
            raise TypeError(f"recipe line must be a string, got {type(line).__name__}")
        lines.append(line)
    return lines


def _normalize_options(options: object) -> tuple[frozenset[str], frozenset[str]]:
    """Return the known target names and the phony-exempt target names."""
    if options is None:
        return frozenset(), frozenset()
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    if set(options) - _OPTION_KEYS:
        raise ValueError("options has unknown keys")
    known = _iterable(options.get("knownTargets", ()), "knownTargets")
    exempt = _iterable(options.get("phonyExempt", ()), "phonyExempt")
    return (
        frozenset(_check_name(name, "known target name") for name in known),
        frozenset(_check_name(name, "phony-exempt name") for name in exempt),
    )


def _iterable(value: object, what: str) -> list[object]:
    """Return the entries of ``value``, rejecting bare strings."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{what} must be an iterable, not a string")
    if not isinstance(value, Iterable):
        raise TypeError(f"{what} must be an iterable")
    return list(value)


def _check_name(name: object, what: str) -> str:
    """Return ``name`` unless it is not a non-blank string."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{what} must not be blank")
    return name
