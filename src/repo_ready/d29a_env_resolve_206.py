"""Resolve layered environment variable templates (variant d29a-206).

``resolve_env`` takes an ordered sequence of layers (mappings of variable name
to template string).  Later layers override earlier ones.  Each template may
reference other variables with the POSIX-style forms:

- ``${NAME}``           the value of NAME; NAME must be defined;
- ``${NAME:-DEFAULT}``  the value of NAME, or DEFAULT when NAME is undefined
                        or empty.  DEFAULT is itself a template and may contain
                        references.

Anything else, including a bare ``$`` or a stray ``}``, is literal text.

Behaviour:

- The reference graph is built from every reference in a template, including
  references inside defaults that are not currently used, so a cycle is
  reported whether or not its branch is taken.  Cycles raise ``CycleError``
  naming the variables on the cycle.
- A plain reference to an undefined variable is a *missing key*.  With
  ``strict=True`` (the default) it raises ``MissingKeyError`` listing every
  missing reference as ``(variable, missing_name)`` pairs, sorted.  With
  ``strict=False`` the reference expands to ``""`` and the pairs are returned
  in ``ResolvedEnv.missing``.
- Malformed templates raise ``EnvTemplateError``.  Error messages name
  variables and offsets, never template or environment values.
- Results are sorted by variable name, so equal inputs give equal results.

Invalid argument types raise ``TypeError``; invalid variable names and
malformed templates raise subclasses of ``EnvResolveError`` (a ``ValueError``).
"""

from __future__ import annotations

import heapq
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "CycleError",
    "EnvResolveError",
    "EnvTemplateError",
    "MissingKeyError",
    "MissingReference",
    "Part",
    "Ref",
    "ResolvedEnv",
    "resolve_env",
]

MAX_NESTING_DEPTH = 32

_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for all errors raised while resolving environment templates."""


class EnvTemplateError(EnvResolveError):
    """A template is malformed (unterminated reference, bad name, too deep)."""


class CycleError(EnvResolveError):
    """Variables reference each other in a cycle.

    ``cycle`` lists the variable names around the cycle, first name repeated at
    the end, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class MissingReference:
    """A plain ``${NAME}`` reference to an undefined variable.

    ``variable`` is the variable whose template holds the reference and
    ``name`` is the undefined variable it refers to.
    """

    variable: str
    name: str


class MissingKeyError(EnvResolveError):
    """One or more references point at undefined variables without defaults."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        described = ", ".join(f"{m.variable} -> {m.name}" for m in missing)
        super().__init__(f"undefined variables referenced without default: {described}")


@dataclass(frozen=True)
class Ref:
    """A parsed ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no default was given (``${name}``); otherwise it
    is a tuple of parts, which may be empty for ``${name:-}``.
    """

    name: str
    default: tuple[Part, ...] | None = None


Part = Union[str, Ref]


@dataclass(frozen=True)
class ResolvedEnv:
    """Outcome of ``resolve_env``.

    ``values`` holds ``(variable, value)`` pairs sorted by variable name.
    ``missing`` holds the unresolved plain references, sorted, and is empty
    unless ``strict=False`` was used.
    """

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingReference, ...] = ()

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = True) -> ResolvedEnv:
    """Resolve the templates in ``layers`` into concrete values.

    ``layers`` is a list or tuple of mappings from variable name to template;
    later layers override earlier ones.  See the module docstring for the
    template syntax and error behaviour.
    """
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be a bool, not {type(strict).__name__}")
    merged = _merge_layers(layers)

    parsed = {name: parse_template(template, name) for name, template in merged.items()}
    deps = {
        name: tuple(sorted({ref for ref in _names(parts) if ref in merged}))
        for name, parts in parsed.items()
    }
    order = _evaluation_order(deps)

    values: dict[str, str] = {}
    missing: list[MissingReference] = []
    for name in order:
        values[name] = _render(parsed[name], name, values, missing)

    found = tuple(sorted(missing, key=lambda m: (m.variable, m.name)))
    if found and strict:
        raise MissingKeyError(found)
    return ResolvedEnv(
        values=tuple((name, values[name]) for name in sorted(values)),
        missing=found,
    )


def parse_template(template: str, variable: str = "<template>") -> tuple[Part, ...]:
    """Parse one template into literal strings and ``Ref`` parts.

    ``variable`` only labels error messages.
    """
    if not isinstance(template, str):
        raise TypeError(f"template for {variable!r} must be a str, not {type(template).__name__}")
    parts, _ = _parse(template, variable, 0, in_default=False, depth=0)
    return parts


def _merge_layers(layers: object) -> dict[str, str]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a list or tuple of mappings, not {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        for name in sorted(layer, key=_sort_key):
            if not isinstance(name, str):
                raise TypeError(f"layers[{index}] has a variable name that is not a str")
            if _NAME_PATTERN.fullmatch(name) is None:
                raise EnvResolveError(f"layers[{index}] has an invalid variable name {name!r}")
            template = layer[name]
            if not isinstance(template, str):
                raise TypeError(f"template for {name!r} must be a str, not {type(template).__name__}")
            merged[name] = template
    return merged


def _sort_key(value: object) -> tuple[int, object]:
    # Non-str keys sort after str keys so the type check can report them.
    return (0, value) if isinstance(value, str) else (1, type(value).__name__)


def _parse(
    template: str, variable: str, pos: int, *, in_default: bool, depth: int
) -> tuple[tuple[Part, ...], int]:
    """Parse from ``pos``; inside a default, stop at the closing brace."""
    parts: list[Part] = []
    literal: list[str] = []
    size = len(template)

    def flush() -> None:
        if literal:
            parts.append("".join(literal))
            literal.clear()

    while pos < size:
        if template.startswith("${", pos):
            flush()
            if depth >= MAX_NESTING_DEPTH:
                raise EnvTemplateError(
                    f"malformed template for {variable!r} at offset {pos}: "
                    f"nesting deeper than {MAX_NESTING_DEPTH}"
                )
            match = _NAME_PATTERN.match(template, pos + 2)
            if match is None:
                raise EnvTemplateError(
                    f"malformed template for {variable!r} at offset {pos}: "
                    "expected a variable name after '${'"
                )
            name = match.group()
            after = match.end()
            if template.startswith("}", after):
                parts.append(Ref(name))
                pos = after + 1
            elif template.startswith(":-", after):
                default, close = _parse(
                    template, variable, after + 2, in_default=True, depth=depth + 1
                )
                parts.append(Ref(name, default))
                pos = close + 1
            else:
                raise EnvTemplateError(
                    f"malformed template for {variable!r} at offset {after}: "
                    f"expected '}}' or ':-' after variable name {name!r}"
                )
        elif in_default and template[pos] == "}":
            flush()
            return tuple(parts), pos
        else:
            literal.append(template[pos])
            pos += 1

    if in_default:
        raise EnvTemplateError(
            f"malformed template for {variable!r} at offset {pos}: unterminated default, missing '}}'"
        )
    flush()
    return tuple(parts), pos


def _names(parts: tuple[Part, ...]) -> list[str]:
    """Every variable name referenced anywhere in ``parts``, defaults included."""
    found: list[str] = []
    for part in parts:
        if isinstance(part, Ref):
            found.append(part.name)
            if part.default is not None:
                found.extend(_names(part.default))
    return found


def _evaluation_order(deps: dict[str, tuple[str, ...]]) -> list[str]:
    """Dependencies-first order (Kahn's algorithm, smallest name first).

    Raises ``CycleError`` when some variables can never be placed.
    """
    pending = {name: len(refs) for name, refs in deps.items()}
    dependents: dict[str, list[str]] = {name: [] for name in deps}
    for name, refs in deps.items():
        for ref in refs:
            dependents[ref].append(name)

    ready = [name for name, count in pending.items() if count == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for dependent in dependents[name]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(deps):
        raise CycleError(_find_cycle(deps, {name for name in deps if pending[name] > 0}))
    return order


def _find_cycle(deps: dict[str, tuple[str, ...]], stuck: set[str]) -> tuple[str, ...]:
    """Walk unresolved dependencies from the smallest stuck name until one repeats."""
    current = min(stuck)
    path = [current]
    index = {current: 0}
    while True:
        nxt = min(ref for ref in deps[current] if ref in stuck)
        if nxt in index:
            return tuple(path[index[nxt]:] + [nxt])
        index[nxt] = len(path)
        path.append(nxt)
        current = nxt


def _render(
    parts: tuple[Part, ...],
    variable: str,
    values: Mapping[str, str],
    missing: list[MissingReference],
) -> str:
    out: list[str] = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
            continue
        value = values.get(part.name)
        if part.default is not None:
            if value:
                out.append(value)
            else:
                out.append(_render(part.default, variable, values, missing))
        elif value is not None:
            out.append(value)
        else:
            missing.append(MissingReference(variable, part.name))
    return "".join(out)
