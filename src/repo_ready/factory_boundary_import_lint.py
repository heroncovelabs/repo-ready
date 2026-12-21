"""Static import-boundary lint between public repo connectors and private repo modules.

Thin MIT partner connectors live in the public repo; proprietary server-side
modules live in the private repo.  A :class:`BoundaryPolicy` names the
top-level dotted packages owned by each side, and :func:`check_source` /
:func:`check_files` parse public repo modules with :mod:`ast` (nothing is
imported or executed) and report every place where one reaches into the
private repo.

Rules reported as :class:`BoundaryViolation` ``rule`` values:

``private-import``
    A public repo module imports a private repo module, via ``import``,
    ``from ... import`` (absolute or relative, including names that may be
    submodules) or a literal ``importlib.import_module`` / ``__import__``
    call.  Imports guarded by ``TYPE_CHECKING`` are reported too.
``dynamic-import``
    A public repo module calls ``importlib.import_module`` or ``__import__``
    with an argument that is not a plain absolute string literal, so the
    boundary cannot be verified statically.
``invalid-relative-import``
    A relative import climbs above the top-level package.
``syntax-error``
    The module cannot be parsed, so it cannot be verified.

Private repo modules may import public repo modules freely and are not
checked.  Results are sorted, so output is deterministic.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

PRIVATE_IMPORT = "private-import"
DYNAMIC_IMPORT = "dynamic-import"
INVALID_RELATIVE_IMPORT = "invalid-relative-import"
SYNTAX_ERROR = "syntax-error"

_SIGNATURE = "The Ormas team"
_SOURCE_ROOTS = ("src",)


class BoundaryLintError(ValueError):
    """Raised for malformed policies, module names or paths."""


def validate_module_name(name: str) -> str:
    """Return ``name`` stripped if it is a valid absolute dotted module name.

    Raises :class:`BoundaryLintError` for non-strings, empty names, relative
    names and components that are not Python identifiers.
    """
    if not isinstance(name, str):
        raise BoundaryLintError(
            f"module name must be a string, got {type(name).__name__}"
        )
    text = name.strip()
    if not text:
        raise BoundaryLintError("module name must be a non-empty string")
    if not all(part.isidentifier() for part in text.split(".")):
        raise BoundaryLintError(f"invalid module name: {name!r}")
    return text


def is_within(module: str, package: str) -> bool:
    """Return whether ``module`` is ``package`` or one of its submodules."""
    return module == package or module.startswith(package + ".")


@dataclass(frozen=True)
class BoundaryPolicy:
    """Packages owned by the public repo and by the private repo.

    Both tuples are normalized to sorted, de-duplicated dotted names at
    construction time.  A package may not belong to both sides, and neither
    side may nest inside the other, because ownership would be ambiguous.
    """

    public_packages: tuple[str, ...]
    private_packages: tuple[str, ...]

    def __post_init__(self) -> None:
        public = _normalize_packages("public_packages", self.public_packages)
        private = _normalize_packages("private_packages", self.private_packages)
        for public_package in public:
            for private_package in private:
                if is_within(public_package, private_package) or is_within(
                    private_package, public_package
                ):
                    raise BoundaryLintError(
                        f"public repo package {public_package!r} overlaps "
                        f"private repo package {private_package!r}"
                    )
        object.__setattr__(self, "public_packages", public)
        object.__setattr__(self, "private_packages", private)

    def is_public(self, module: str) -> bool:
        """Return whether ``module`` belongs to the public repo."""
        return any(is_within(module, package) for package in self.public_packages)

    def private_owner(self, module: str) -> str | None:
        """Return the private repo package containing ``module``, if any."""
        for package in self.private_packages:
            if is_within(module, package):
                return package
        return None


@dataclass(frozen=True, order=True)
class BoundaryViolation:
    """One boundary finding in a public repo module."""

    path: str
    line: int
    column: int
    rule: str
    importer: str
    imported: str
    message: str

    def describe(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: {self.rule}: {self.message}"


def module_name_for_path(path: str) -> str:
    """Map a repository-relative ``.py`` path to its dotted module name.

    A leading ``src/`` directory is dropped and ``__init__.py`` maps to its
    package, so ``src/acme/connector/__init__.py`` becomes
    ``acme.connector``.  Raises :class:`BoundaryLintError` for non-strings,
    absolute paths, ``..`` components, non-``.py`` files and components that
    are not identifiers.
    """
    if not isinstance(path, str):
        raise BoundaryLintError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise BoundaryLintError("path must be a non-empty string")
    if PurePosixPath(text).is_absolute():
        raise BoundaryLintError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise BoundaryLintError(f"path must not escape the repository: {path!r}")
    if not parts or not parts[-1].endswith(".py"):
        raise BoundaryLintError(f"path must name a .py file: {path!r}")
    if len(parts) > 1 and parts[0] in _SOURCE_ROOTS:
        parts = parts[1:]
    parts[-1] = parts[-1][: -len(".py")]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        raise BoundaryLintError(f"path does not name a module: {path!r}")
    return validate_module_name(".".join(parts))


def check_source(
    module: str,
    source: str,
    policy: BoundaryPolicy,
    *,
    path: str | None = None,
    is_package: bool = False,
) -> tuple[BoundaryViolation, ...]:
    """Return sorted boundary violations for one module's ``source``.

    ``module`` is the importing module's dotted name and ``is_package`` says
    whether it is a package ``__init__`` (which changes how relative imports
    resolve).  ``path`` defaults to ``module`` and is only used for
    reporting.  Modules outside the public repo yield ``()``.
    """
    module = validate_module_name(module)
    if not isinstance(policy, BoundaryPolicy):
        raise BoundaryLintError(
            f"policy must be a BoundaryPolicy, got {type(policy).__name__}"
        )
    if not isinstance(source, str):
        raise BoundaryLintError(
            f"source must be a string, got {type(source).__name__}"
        )
    report_path = module if path is None else path
    if not policy.is_public(module):
        return ()

    try:
        tree = ast.parse(source, filename=report_path)
    except (SyntaxError, ValueError) as exc:
        line = getattr(exc, "lineno", None) or 0
        column = getattr(exc, "offset", None) or 0
        return (
            BoundaryViolation(
                report_path,
                line,
                column,
                SYNTAX_ERROR,
                module,
                "",
                "public repo module cannot be parsed, boundary is unverified",
            ),
        )

    visitor = _ImportVisitor(module, report_path, policy, is_package)
    visitor.visit(tree)
    return tuple(sorted(set(visitor.violations)))


def check_files(
    files: Mapping[str, str], policy: BoundaryPolicy
) -> tuple[BoundaryViolation, ...]:
    """Check every public repo module in ``files`` (path -> source).

    Paths are mapped with :func:`module_name_for_path`; non-``.py`` paths are
    skipped.  Raises :class:`BoundaryLintError` if two paths map to the same
    module.  The result is sorted and independent of mapping order.
    """
    if not isinstance(files, Mapping):
        raise BoundaryLintError(
            f"files must be a mapping of path to source, got {type(files).__name__}"
        )
    seen: dict[str, str] = {}
    violations: list[BoundaryViolation] = []
    for path in sorted(files):
        if not isinstance(path, str):
            raise BoundaryLintError(
                f"path must be a string, got {type(path).__name__}"
            )
        if not path.strip().endswith(".py"):
            continue
        module = module_name_for_path(path)
        if module in seen:
            raise BoundaryLintError(
                f"paths {seen[module]!r} and {path!r} both map to module {module!r}"
            )
        seen[module] = path
        is_package = PurePosixPath(path.strip().replace("\\", "/")).name == "__init__.py"
        violations.extend(
            check_source(module, files[path], policy, path=path, is_package=is_package)
        )
    return tuple(sorted(violations))


def format_report(violations: Iterable[BoundaryViolation]) -> str:
    """Render ``violations`` as a plain-text report signed by the team."""
    items = sorted(violations)
    if items:
        lines = [
            f"{len(items)} import boundary violation(s) "
            "between the public repo and the private repo:"
        ]
        lines.extend(f"  {violation.describe()}" for violation in items)
    else:
        lines = ["No import boundary violations: the public repo is clean."]
    lines.append(f"-- {_SIGNATURE}")
    return "\n".join(lines)


class _ImportVisitor(ast.NodeVisitor):
    def __init__(
        self, module: str, path: str, policy: BoundaryPolicy, is_package: bool
    ) -> None:
        self.module = module
        self.path = path
        self.policy = policy
        parts = module.split(".")
        self.package_parts = parts if is_package else parts[:-1]
        self.violations: list[BoundaryViolation] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_target(node, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = self._resolve_from(node)
        if base is None:
            return
        if self._check_target(node, base):
            return
        for alias in node.names:
            if alias.name != "*":
                self._check_target(node, f"{base}.{alias.name}")

    def visit_Call(self, node: ast.Call) -> None:
        if _is_dynamic_import(node.func):
            argument = node.args[0] if node.args else None
            if (
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and _is_absolute_name(argument.value)
            ):
                self._check_target(node, argument.value)
            else:
                self._add(
                    node,
                    DYNAMIC_IMPORT,
                    "",
                    "public repo module uses a dynamic import that cannot be "
                    "verified against the private repo boundary",
                )
        self.generic_visit(node)

    def _resolve_from(self, node: ast.ImportFrom) -> str | None:
        if node.level == 0:
            return node.module
        climb = node.level - 1
        if climb > len(self.package_parts) or (
            climb == len(self.package_parts) and not node.module
        ):
            self._add(
                node,
                INVALID_RELATIVE_IMPORT,
                "." * node.level + (node.module or ""),
                "relative import climbs above the top-level package",
            )
            return None
        base = self.package_parts[: len(self.package_parts) - climb]
        if node.module:
            base = [*base, node.module]
        return ".".join(base)

    def _check_target(self, node: ast.stmt | ast.expr, target: str) -> bool:
        owner = self.policy.private_owner(target)
        if owner is None:
            return False
        self._add(
            node,
            PRIVATE_IMPORT,
            target,
            f"public repo module {self.module!r} imports {target!r} "
            f"from private repo package {owner!r}",
        )
        return True

    def _add(
        self, node: ast.stmt | ast.expr, rule: str, imported: str, message: str
    ) -> None:
        self.violations.append(
            BoundaryViolation(
                self.path,
                node.lineno,
                node.col_offset + 1,
                rule,
                self.module,
                imported,
                message,
            )
        )


def _is_dynamic_import(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id in ("__import__", "import_module")
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id == "importlib"
    )


def _is_absolute_name(text: str) -> bool:
    return bool(text) and all(part.isidentifier() for part in text.split("."))


def _normalize_packages(field: str, packages: Iterable[str]) -> tuple[str, ...]:
    if isinstance(packages, str):
        raise BoundaryLintError(f"{field} must be a sequence of module names")
    try:
        items = tuple(packages)
    except TypeError:
        raise BoundaryLintError(
            f"{field} must be a sequence of module names"
        ) from None
    if not items:
        raise BoundaryLintError(f"{field} must not be empty")
    return tuple(sorted({validate_module_name(item) for item in items}))
