"""Static enforcement of architecture layers for Python imports.

A :class:`LayerPolicy` assigns dotted module prefixes to named layers and
states which other layers each layer may import.  The enforcer parses source
with :mod:`ast` (nothing is imported or executed) and reports every import
that crosses into a layer the importing layer is not allowed to depend on.

The typical use is keeping thin, MIT-licensed connectors shipped in the
public repo from importing server-only internals that live in the private
repo::

    policy = LayerPolicy((
        Layer("connector", ("connectors",), may_import=("sdk",)),
        Layer("sdk", ("sdk",)),
        Layer("server", ("server",), may_import=("sdk",)),
    ))
    check_source("from server.billing import x\\n", "connectors.git", policy)

Modules are classified by their longest matching prefix, so a narrower layer
(``server.internal``) may be carved out of a wider one (``server``).  A layer
may always import itself; modules outside every layer (the standard library,
third-party packages) are never reported.  Relative imports are resolved
against the importing module, ``from pkg import name`` is checked as
``pkg.name`` so a submodule in a narrower layer is caught, and imports nested
in functions or ``TYPE_CHECKING`` blocks are checked like any other.
Results are sorted, so output is independent of file-system order.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPORT_SIGNATURE = "The Ormas team"


class ImportLayerError(ValueError):
    """Raised for malformed policies, module names or unparsable source."""


@dataclass(frozen=True)
class Layer:
    """A named architecture layer.

    ``modules`` are the dotted module prefixes the layer owns; ``may_import``
    names the other layers it is allowed to depend on.  Both are normalized
    to sorted, de-duplicated tuples.
    """

    name: str
    modules: tuple[str, ...]
    may_import: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ImportLayerError("layer name must be a non-empty string")
        modules = _string_tuple(self.modules, f"layer {self.name!r}: modules")
        if not modules:
            raise ImportLayerError(f"layer {self.name!r}: modules must not be empty")
        for module in modules:
            validate_module_name(module)
        may_import = _string_tuple(self.may_import, f"layer {self.name!r}: may_import")
        object.__setattr__(self, "modules", tuple(sorted(set(modules))))
        object.__setattr__(self, "may_import", tuple(sorted(set(may_import))))


@dataclass(frozen=True)
class LayerPolicy:
    """A set of layers with unique names and unique module prefixes."""

    layers: tuple[Layer, ...]

    def __post_init__(self) -> None:
        layers = tuple(self.layers)
        names: set[str] = set()
        owners: dict[str, str] = {}
        for layer in layers:
            if not isinstance(layer, Layer):
                raise ImportLayerError(f"expected Layer, got {type(layer).__name__}")
            if layer.name in names:
                raise ImportLayerError(f"duplicate layer name: {layer.name!r}")
            names.add(layer.name)
            for module in layer.modules:
                if module in owners:
                    raise ImportLayerError(
                        f"module prefix {module!r} is claimed by layers "
                        f"{owners[module]!r} and {layer.name!r}"
                    )
                owners[module] = layer.name
        for layer in layers:
            unknown = [name for name in layer.may_import if name not in names]
            if unknown:
                raise ImportLayerError(
                    f"layer {layer.name!r} may_import unknown layer(s): "
                    + ", ".join(repr(name) for name in unknown)
                )
        object.__setattr__(self, "layers", tuple(sorted(layers, key=lambda layer: layer.name)))

    def layer_of(self, module: str) -> Layer | None:
        """Return the layer owning ``module`` by longest prefix, or ``None``."""
        best: Layer | None = None
        best_length = -1
        for layer in self.layers:
            for prefix in layer.modules:
                if _has_prefix(module, prefix) and len(prefix) > best_length:
                    best, best_length = layer, len(prefix)
        return best

    def allows(self, importer: Layer, imported: Layer) -> bool:
        """Return whether ``importer`` may depend on ``imported``."""
        return importer.name == imported.name or imported.name in importer.may_import


@dataclass(frozen=True, order=True)
class ImportRef:
    """One statically imported module and where it appears."""

    lineno: int
    col: int
    module: str


@dataclass(frozen=True, order=True)
class LayerViolation:
    """An import from ``importer_layer`` into a forbidden ``imported_layer``."""

    path: str
    lineno: int
    col: int
    importer: str
    imported: str
    importer_layer: str
    imported_layer: str

    def describe(self) -> str:
        return (
            f"{self.path}:{self.lineno}:{self.col}: {self.importer} "
            f"({self.importer_layer}) imports {self.imported} "
            f"({self.imported_layer}), which layer {self.importer_layer!r} "
            "may not import"
        )


def validate_module_name(module: str) -> str:
    """Return ``module`` if it is a dotted Python module name, else raise."""
    if not isinstance(module, str):
        raise ImportLayerError(f"module name must be a string, got {type(module).__name__}")
    if not module or not all(part.isidentifier() for part in module.split(".")):
        raise ImportLayerError(f"invalid module name: {module!r}")
    return module


def module_name_for_path(path: str | Path) -> tuple[str, bool]:
    """Return ``(module_name, is_package)`` for a relative ``.py`` path.

    ``connectors/git/__init__.py`` maps to ``("connectors.git", True)``.
    Raises :class:`ImportLayerError` for absolute or non-``.py`` paths and
    for paths that do not form a valid module name.
    """
    pure = Path(path)
    if pure.is_absolute():
        raise ImportLayerError(f"path must be relative to the source root: {str(path)!r}")
    if pure.suffix != ".py":
        raise ImportLayerError(f"not a Python source file: {str(path)!r}")
    parts = pure.with_suffix("").parts
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts:
        raise ImportLayerError(f"path has no module name: {str(path)!r}")
    return validate_module_name(".".join(parts)), is_package


def extract_imports(
    source: str, module: str, *, is_package: bool = False, path: str = "<source>"
) -> tuple[ImportRef, ...]:
    """Return every module imported by ``source``, resolved and sorted.

    ``module`` is the dotted name of the importing module and anchors
    relative imports.  Raises :class:`ImportLayerError` for syntax errors and
    relative imports that climb above the top-level package.
    """
    validate_module_name(module)
    if not isinstance(source, str):
        raise ImportLayerError(f"source must be a string, got {type(source).__name__}")
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        raise ImportLayerError(f"{path}: cannot parse: {exc.msg} (line {exc.lineno})") from None

    package = module.split(".") if is_package else module.split(".")[:-1]
    refs: set[ImportRef] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                refs.add(ImportRef(node.lineno, node.col_offset, alias.name))
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(node, package, module, path)
            for alias in node.names:
                target = base if alias.name == "*" else f"{base}.{alias.name}"
                refs.add(ImportRef(node.lineno, node.col_offset, target))
    return tuple(sorted(refs))


def check_source(
    source: str,
    module: str,
    policy: LayerPolicy,
    *,
    is_package: bool = False,
    path: str | None = None,
) -> tuple[LayerViolation, ...]:
    """Return the forbidden cross-layer imports in one module's source.

    Modules outside every layer are not checked and yield ``()``.
    """
    if not isinstance(policy, LayerPolicy):
        raise ImportLayerError(f"expected LayerPolicy, got {type(policy).__name__}")
    display = path if path is not None else module
    refs = extract_imports(source, module, is_package=is_package, path=display)
    importer_layer = policy.layer_of(module)
    if importer_layer is None:
        return ()
    violations = set()
    for ref in refs:
        imported_layer = policy.layer_of(ref.module)
        if imported_layer is not None and not policy.allows(importer_layer, imported_layer):
            violations.add(
                LayerViolation(
                    display,
                    ref.lineno,
                    ref.col,
                    module,
                    ref.module,
                    importer_layer.name,
                    imported_layer.name,
                )
            )
    return tuple(sorted(violations))


def check_tree(root: str | Path, policy: LayerPolicy) -> tuple[LayerViolation, ...]:
    """Check every ``.py`` file under the source root ``root``.

    Module names are derived from paths relative to ``root``; files whose
    path is not a valid module name (``setup-old.py``) are skipped.
    Reported paths are POSIX and relative to ``root``.
    """
    base = Path(root)
    if not base.is_dir():
        raise ImportLayerError(f"source root is not a directory: {str(root)!r}")
    violations: list[LayerViolation] = []
    for file in sorted(base.rglob("*.py")):
        relative = file.relative_to(base)
        try:
            module, is_package = module_name_for_path(relative)
        except ImportLayerError:
            continue
        source = file.read_text(encoding="utf-8")
        violations.extend(
            check_source(
                source, module, policy, is_package=is_package, path=relative.as_posix()
            )
        )
    return tuple(sorted(violations))


def format_report(violations: Iterable[LayerViolation]) -> str:
    """Render violations as a plain-text report signed by the Ormas team."""
    ordered = sorted(violations)
    if not ordered:
        lines = ["Import layers: no forbidden cross-layer imports found."]
    else:
        lines = [f"Import layers: {len(ordered)} forbidden cross-layer import(s):"]
        lines.extend(f"  {violation.describe()}" for violation in ordered)
    lines.extend(["", f"-- {REPORT_SIGNATURE}"])
    return "\n".join(lines) + "\n"


def _resolve_from(node: ast.ImportFrom, package: list[str], module: str, path: str) -> str:
    if node.level == 0:
        return node.module or ""
    climb = node.level - 1
    if climb >= len(package):
        raise ImportLayerError(
            f"{path}:{node.lineno}: relative import climbs above the top-level "
            f"package of {module!r}"
        )
    anchor = package[: len(package) - climb]
    return ".".join([*anchor, node.module] if node.module else anchor)


def _has_prefix(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _string_tuple(values: Iterable[str], label: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ImportLayerError(f"{label} must be a sequence of strings, not a string")
    try:
        items = tuple(values)
    except TypeError:
        raise ImportLayerError(f"{label} must be a sequence of strings") from None
    for item in items:
        if not isinstance(item, str) or not item:
            raise ImportLayerError(f"{label} must contain non-empty strings")
    return items
