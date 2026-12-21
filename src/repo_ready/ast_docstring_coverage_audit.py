"""Audit docstring and type-annotation coverage of public Python functions.

``auditDocstringCoverage(sources)`` parses an injected mapping of
repository-relative paths to Python source text with :mod:`ast` and ranks
the modules whose public functions need documentation hardening.  Nothing
is imported, executed, or read from disk: the result depends only on the
supplied mapping, so the audit works the same for a public repo and a
private repo and can run inside a Graded check without network access.

Scope
-----
``sources`` maps a repository-relative path to its text, given as ``str`` or
UTF-8 ``bytes``; every entry is type-checked, and entries that are not
audited Python modules are otherwise ignored without being decoded or
parsed.  Paths are normalized: backslashes become slashes, a
leading ``/`` and empty or ``.`` segments are dropped, so
``.\\src\\pkg\\mod.py``, ``./src/pkg/mod.py`` and ``/src/pkg/mod.py`` all name
``src/pkg/mod.py``.  A path that is empty or contains a ``..`` segment is
rejected.  A leading byte-order mark is ignored.  Files that are not
``*.py`` are ignored, and so is any file under a directory named ``tests``,
``test`` or ``__pycache__`` (for example ``tests/test_util.py`` or
``pkg/tests/helper.py``): test fixtures are never part of the hardening
ranking.  A file whose text cannot be decoded or parsed is listed in
``parse_errors`` by normalized path only; its contents and the parser's
message are never echoed.

Only *public functions* are counted:

* a module-level ``def`` or ``async def`` whose name does not start with an
  underscore;
* a method -- a ``def``/``async def`` directly inside the body of a
  module-level class, including a class nested in that class body -- reported
  under its dotted qualname such as ``Parser.parse`` or ``Outer.Inner.run``;
* a dunder override of a *public* class (one whose name does not start with
  an underscore) that is either a *protocol method* (see
  :data:`PROTOCOL_METHODS`), a dunder hook a class body uses to set up its
  own members (see :data:`_IMPLEMENTATION_HOOKS`), or a dunder method that
  takes no positional parameter beyond its receiver.  Such an override is
  counted even though its name is private, listed in ``missing_docstrings``
  or ``missing_annotations`` like any other function, and excused from
  triggering a finding: it is boilerplate the class carries.  A dunder
  method with parameters that is neither a protocol method nor an
  implementation hook (``def __render__(self, engine):``) stays private and
  is not counted at all.

A class whose only gaps are excused overrides reports lower coverage but no
finding, so ``ok`` stays ``True``.  Never counted: functions nested inside a
function body or a lambda, methods of a class defined inside a function
body, dunder overrides of a private class, dunder methods that are not in
the three excused groups above, and module-level dunder functions such as
``def __getattr__(name):``.

What is measured
----------------
Every counted function has two independent flags:

* ``has_docstring`` -- the first statement of its body is a string
  expression (a literal, or implicitly concatenated literals) whose value
  contains non-whitespace text;
* ``is_annotated`` -- every parameter (positional-only, positional-or-
  keyword, keyword-only and ``*args``/``**kwargs`` alike) carries an
  annotation and the return annotation is present.  A receiver is never
  exempt: an unannotated ``self`` or ``cls`` counts as missing.  ``-> None``
  is an annotation, while type comments are ignored.

Pep 695 type parameters (``def f[T](x: T) -> T``) do not change the result.
Parameters with a default are still counted, and stub files (``*.pyi``) are
not Python modules and are ignored.

Report
------
The result has exactly these keys:

``modules``
    One entry per audited module, ordered by ``rank``.  Each entry has
    ``path``, ``module`` (the dotted name derived from the path: a leading
    ``src`` or ``lib`` segment is dropped, ``pkg/__init__.py`` is ``pkg`` and
    ``pkg/util.py`` is ``pkg.util``), ``rank`` (1-based), ``public_functions``,
    ``documented_functions``, ``annotated_functions``,
    ``fully_documented_functions`` (both a docstring and complete
    annotations), ``missing_docstrings`` (names, in source order),
    ``missing_annotations`` (names, in source order), ``docstring_coverage``,
    ``annotation_coverage``, ``combined_coverage``, ``hardening_score`` and
    ``hardening_priority`` (one of :data:`PRIORITIES`).
``parse_errors``
    Sorted normalized paths of audited files that could not be decoded or
    parsed; they are not ranked.
``totals``
    ``modules``, ``public_functions``, ``documented_functions``,
    ``annotated_functions``, ``fully_documented_functions``,
    ``missing_docstrings``, ``missing_annotations``, ``docstring_coverage``,
    ``annotation_coverage`` and ``combined_coverage`` across all modules.
``ok``
    ``True`` when there are no parse errors and no module has a non-excused
    function missing a docstring or annotation.

Coverage ratios are ``documented_functions`` (or ``annotated_functions``,
or the mean of the two) divided by ``public_functions``, rounded to four
decimals; a module without public functions has coverage ``1.0`` and score
``0.0``.  ``totals`` ratios are pooled over all functions rather than
averaged per module.

Ranking
-------
The hardening need of a module is a weighted gap: ``3`` per function
missing a docstring plus ``2`` per function missing an annotation, relative
to the maximum of ``5`` per public function.  ``hardening_score`` is that
ratio times 100, rounded to one decimal -- ``round(100 * (3 * D + 2 * A) /
(5 * N), 1)`` for ``N`` public functions, ``D`` missing docstrings and ``A``
missing annotations -- and only non-excused functions are counted.  Modules
are ordered by descending ``hardening_score``, then fewer
``public_functions`` (a small module with the same need is cheaper to
harden), then path, so the order is total and stable.  ``hardening_priority``
is ``"high"`` at a score of 50 or more, ``"medium"`` from 20, ``"low"`` when
the score is positive and ``"none"`` at zero.  A module with no public
functions has a score of ``0.0`` and is still listed, ranked after every
module with a positive score.

Errors
------
``TypeError`` when ``sources`` is not a mapping, a path is not a string, or
text is neither ``str`` nor ``bytes``.  ``ValueError`` when two inputs
normalize to the same path or when a path is empty or contains a ``..``
segment; the message names the kind of value at fault, never the path or its
text.

Approved terminology is used throughout: a repository is a *public repo* or
a *private repo*, and a review-backed job is *Graded*.  Maintained by
The Ormas team.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PRIORITIES",
    "PROTOCOL_METHODS",
    "FunctionCoverage",
    "ModuleCoverage",
    "auditDocstringCoverage",
    "audit_docstring_coverage",
]

#: Hardening priority labels, weakest need first.
PRIORITIES = ("none", "low", "medium", "high")

#: Dunder protocol overrides: counted, but never a finding on their own.
PROTOCOL_METHODS = frozenset(
    {
        "__init__",
        "__new__",
        "__del__",
        "__repr__",
        "__str__",
        "__bytes__",
        "__format__",
        "__bool__",
        "__len__",
        "__iter__",
        "__next__",
        "__contains__",
        "__getitem__",
        "__setitem__",
        "__delitem__",
        "__reversed__",
        "__missing__",
        "__hash__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__int__",
        "__float__",
        "__index__",
        "__enter__",
        "__exit__",
        "__aiter__",
        "__anext__",
        "__aenter__",
        "__aexit__",
        "__call__",
    }
)

#: Dunder hooks a class body uses to set up its members; never findings.
_IMPLEMENTATION_HOOKS = frozenset({"__set_name__", "__init_subclass__", "__class_getitem__"})

#: Directory names whose contents are tests and are never ranked.
_TEST_DIRS = frozenset({"tests", "test", "__pycache__"})
#: Leading path segments dropped when deriving a module name.
_MODULE_ROOTS = ("src", "lib")
_HIGH_SCORE = 50.0
_MEDIUM_SCORE = 20.0
_DOCSTRING_WEIGHT = 3
_ANNOTATION_WEIGHT = 2


@dataclass(frozen=True)
class FunctionCoverage:
    """Docstring and annotation status of one public function."""

    name: str
    has_docstring: bool
    is_annotated: bool
    line: int

    def to_dict(self: FunctionCoverage) -> dict[str, Any]:
        """Return a JSON-ready view of the function record."""
        return {
            "name": self.name,
            "has_docstring": self.has_docstring,
            "is_annotated": self.is_annotated,
            "line": self.line,
        }


@dataclass(frozen=True)
class ModuleCoverage:
    """Coverage and hardening ranking of one parsed Python module.

    ``functions`` lists the counted public functions in source order;
    ``rank`` is the 1-based position of the module in the hardening order.
    ``excused`` names the counted functions whose missing docstring or
    annotation never triggers a finding (see the module docstring).
    """

    path: str
    module: str
    rank: int
    functions: tuple[FunctionCoverage, ...]
    excused: frozenset[str] = frozenset()

    @property
    def public_functions(self: ModuleCoverage) -> int:
        """Number of counted public functions."""
        return len(self.functions)

    @property
    def documented_functions(self: ModuleCoverage) -> int:
        """Number of public functions with a docstring."""
        return sum(1 for function in self.functions if function.has_docstring)

    @property
    def annotated_functions(self: ModuleCoverage) -> int:
        """Number of public functions with complete annotations."""
        return sum(1 for function in self.functions if function.is_annotated)

    @property
    def fully_documented_functions(self: ModuleCoverage) -> int:
        """Number of public functions with both a docstring and annotations."""
        return sum(
            1
            for function in self.functions
            if function.has_docstring and function.is_annotated
        )

    @property
    def missing_docstrings(self: ModuleCoverage) -> tuple[str, ...]:
        """Names of functions lacking a docstring, in source order."""
        return tuple(
            function.name for function in self.functions if not function.has_docstring
        )

    @property
    def missing_annotations(self: ModuleCoverage) -> tuple[str, ...]:
        """Names of functions lacking annotations, in source order."""
        return tuple(
            function.name for function in self.functions if not function.is_annotated
        )

    @property
    def docstring_coverage(self: ModuleCoverage) -> float:
        """Documented functions divided by public functions (``1.0`` when none)."""
        if not self.functions:
            return 1.0
        return self.documented_functions / len(self.functions)

    @property
    def annotation_coverage(self: ModuleCoverage) -> float:
        """Annotated functions divided by public functions (``1.0`` when none)."""
        if not self.functions:
            return 1.0
        return self.annotated_functions / len(self.functions)

    @property
    def combined_coverage(self: ModuleCoverage) -> float:
        """Mean of docstring and annotation coverage."""
        return (self.docstring_coverage + self.annotation_coverage) / 2

    @property
    def _counted(self: ModuleCoverage) -> tuple[FunctionCoverage, ...]:
        """Functions that can trigger a finding at all."""
        return tuple(
            function for function in self.functions if function.name not in self.excused
        )

    @property
    def _missing_docstrings(self: ModuleCoverage) -> int:
        """Missing docstrings among non-excused functions."""
        return sum(1 for function in self._counted if not function.has_docstring)

    @property
    def _missing_annotations(self: ModuleCoverage) -> int:
        """Missing annotations among non-excused functions."""
        return sum(1 for function in self._counted if not function.is_annotated)

    @property
    def hardening_score(self: ModuleCoverage) -> float:
        """Weighted hardening gap from 0.0 to 100.0, rounded to one decimal.

        The gap is ``3`` per missing docstring plus ``2`` per missing
        annotation, divided by ``5`` per public function.
        """
        counted = self._counted
        missing_docs = self._missing_docstrings
        missing_annotations = self._missing_annotations
        if not counted or not (missing_docs or missing_annotations):
            return 0.0
        gap = _DOCSTRING_WEIGHT * missing_docs + _ANNOTATION_WEIGHT * missing_annotations
        scale = (_DOCSTRING_WEIGHT + _ANNOTATION_WEIGHT) * len(self.functions)
        return round(100.0 * gap / scale, 1)

    @property
    def hardening_priority(self: ModuleCoverage) -> str:
        """One of :data:`PRIORITIES`, derived from :attr:`hardening_score`."""
        score = self.hardening_score
        if score >= _HIGH_SCORE:
            return "high"
        if score >= _MEDIUM_SCORE:
            return "medium"
        if score > 0:
            return "low"
        return "none"

    @property
    def needs_hardening(self: ModuleCoverage) -> bool:
        """``True`` when some counted, non-excused function misses a facet."""
        return bool(self._missing_docstrings or self._missing_annotations)

    def to_dict(self: ModuleCoverage) -> dict[str, Any]:
        """Return a JSON-ready view of the module's coverage and ranking."""
        return {
            "path": self.path,
            "module": self.module,
            "rank": self.rank,
            "public_functions": self.public_functions,
            "documented_functions": self.documented_functions,
            "annotated_functions": self.annotated_functions,
            "fully_documented_functions": self.fully_documented_functions,
            "missing_docstrings": list(self.missing_docstrings),
            "missing_annotations": list(self.missing_annotations),
            "docstring_coverage": round(self.docstring_coverage, 4),
            "annotation_coverage": round(self.annotation_coverage, 4),
            "combined_coverage": round(self.combined_coverage, 4),
            "hardening_score": self.hardening_score,
            "hardening_priority": self.hardening_priority,
        }



@dataclass(frozen=True)
class _SourceFile:
    """One normalized input path with its decoded text."""

    path: str
    text: str


def auditDocstringCoverage(
    sources: Mapping[str, str | bytes],
) -> dict[str, Any]:
    """Audit and rank public-function documentation coverage per module.

    See the module docstring for the accepted inputs, which functions are
    counted, how the report is shaped and how modules are ranked.

    Raises:
        TypeError: ``sources`` is not a mapping, a path is not a string, or
            a source text is neither ``str`` nor ``bytes``.
        ValueError: two inputs normalize to the same path, or a path is
            unusable.
    """
    if not isinstance(sources, Mapping):
        raise TypeError(
            f"sources must be a mapping of path to text, got {type(sources).__name__}"
        )

    audited: list[_SourceFile] = []
    parse_errors: list[str] = []
    seen: set[str] = set()
    for raw_path, content in sources.items():
        if not isinstance(raw_path, str):
            raise TypeError(
                f"source path must be a string, got {type(raw_path).__name__}"
            )
        path = _normalize_path(raw_path)
        if path in seen:
            raise ValueError("two inputs normalize to the same repository path")
        seen.add(path)
        if isinstance(content, str):
            text = content
        elif isinstance(content, bytes):
            if not _is_audited_path(path):
                continue
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                parse_errors.append(path)
                continue
        else:
            raise TypeError(
                f"source text must be str or bytes, got {type(content).__name__}"
            )
        if not _is_audited_path(path):
            continue
        if text.startswith("\ufeff"):
            text = text[1:]
        audited.append(_SourceFile(path, text))

    parsed: list[tuple[str, ast.Module]] = []
    for item in audited:
        tree = _parse(item)
        if tree is None:
            parse_errors.append(item.path)
        else:
            parsed.append((item.path, tree))
    parse_errors.sort()

    ranked = _rank([_module_coverage(path, tree) for path, tree in parsed])
    modules = [
        ModuleCoverage(
            path=module.path,
            module=module.module,
            rank=rank,
            functions=module.functions,
            excused=module.excused,
        )
        for rank, module in enumerate(ranked, start=1)
    ]
    return {
        "modules": [module.to_dict() for module in modules],
        "parse_errors": parse_errors,
        "totals": _totals(modules),
        "ok": not parse_errors and not any(module.needs_hardening for module in modules),
    }


#: Snake-case spelling of :func:`auditDocstringCoverage`.
audit_docstring_coverage = auditDocstringCoverage


def _normalize_path(raw: str) -> str:
    """Return ``raw`` as a clean repository-relative POSIX path.

    Backslashes become slashes; empty and ``.`` segments are dropped.  A
    path that is empty or still contains a ``..`` segment (it would escape
    the repository) is rejected.
    """
    text = raw.replace("\\", "/").strip()
    parts = [part for part in text.split("/") if part and part != "."]
    if not parts or ".." in parts:
        raise ValueError("source path must be a relative path inside the repository")
    return "/".join(parts)


def _is_audited_path(path: str) -> bool:
    """Return whether ``path`` is a Python module outside test directories."""
    if not path.endswith(".py"):
        return False
    return not any(part in _TEST_DIRS for part in path.split("/")[:-1])


def _module_name(path: str) -> str:
    """Derive a dotted module name from a normalized path."""
    parts = path.split("/")
    directories, filename = parts[:-1], parts[-1]
    stem = filename[:-3]
    if not stem:  # a bare ".py" file: name it after its directory instead
        stem = directories.pop() if directories else "module"
    if directories and directories[0] in _MODULE_ROOTS:
        directories = directories[1:]
    if stem == "__init__":
        dotted = directories
    else:
        dotted = [*directories, stem]
    return ".".join(dotted) or stem


def _parse(item: _SourceFile) -> ast.Module | None:
    """Parse and compile-check ``item`` without executing it.

    ``compile`` runs only after ``ast.parse`` succeeds, so constructs the
    parser tolerates but the compiler rejects (``await`` outside a function,
    ``nonlocal`` at module level) are reported as parse errors.
    """
    try:
        tree = ast.parse(item.text, filename=item.path)
        compile(tree, item.path, "exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return tree


def _module_coverage(path: str, tree: ast.Module) -> ModuleCoverage:
    """Collect the public functions of one parsed module."""
    functions: list[FunctionCoverage] = []
    excused: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_public(node.name):
                functions.append(_function_coverage(node, node.name))
        elif isinstance(node, ast.ClassDef):
            _collect_class(node, node.name, functions, excused)
    return ModuleCoverage(
        path=path,
        module=_module_name(path),
        rank=0,
        functions=tuple(functions),
        excused=frozenset(excused),
    )


def _collect_class(
    node: ast.ClassDef,
    qualname: str,
    functions: list[FunctionCoverage],
    excused: set[str],
) -> None:
    """Append the counted methods of ``node`` and of classes nested in its body.

    A method is counted when its name is public, or when it is an excused
    dunder override of a public class.  Excused overrides are listed in
    ``excused`` under their qualified name.
    """
    is_public_class = _is_public(node.name)
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            excused_override = is_public_class and _is_excused_override(child)
            if not (_is_public(child.name) or excused_override):
                continue
            name = f"{qualname}.{child.name}"
            functions.append(_function_coverage(child, name))
            if excused_override:
                excused.add(name)
        elif isinstance(child, ast.ClassDef):
            _collect_class(child, f"{qualname}.{child.name}", functions, excused)


def _is_excused_override(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether a dunder method is excused boilerplate on a public class."""
    if not (node.name.startswith("__") and node.name.endswith("__")):
        return False
    if node.name in _IMPLEMENTATION_HOOKS:
        return True
    arguments = node.args
    positional = len(arguments.posonlyargs) + len(arguments.args)
    return positional <= 1 or node.name in PROTOCOL_METHODS


def _function_coverage(
    node: ast.FunctionDef | ast.AsyncFunctionDef, name: str
) -> FunctionCoverage:
    """Measure one public function's docstring and annotation coverage."""
    return FunctionCoverage(
        name=name,
        has_docstring=_has_docstring(node),
        is_annotated=_is_annotated(node),
        line=node.lineno,
    )


def _is_public(name: str) -> bool:
    """A name is private when it starts with an underscore, dunders included.

    Excused dunder overrides of a public class are counted by
    ``_collect_class`` even though ``_is_public`` rejects them.
    """
    return not name.startswith("_")


def _has_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """``True`` when the function body starts with a non-blank string literal."""
    body = node.body
    if not body:
        return False
    first = body[0]
    if not isinstance(first, ast.Expr):
        return False
    value = first.value
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return bool(value.value.strip())
    if isinstance(value, ast.JoinedStr):
        return _docstring_text(value).strip() != ""
    return False


def _docstring_text(node: ast.JoinedStr) -> str:
    """Best-effort text of an implicitly concatenated docstring."""
    pieces: list[str] = []
    for part in node.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            pieces.append(part.value)
        elif isinstance(part, ast.FormattedValue):
            pieces.append(_formatted_text(part))
    return "".join(pieces)


def _formatted_text(part: ast.FormattedValue) -> str:
    """Text a formatted value contributes; its expression is always present."""
    if isinstance(part.value, ast.Constant) and part.value.value is None:
        return ""
    return "x"


def _is_annotated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """``True`` when every parameter and the return carry an annotation."""
    arguments = node.args
    for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
        if arg.annotation is None:
            return False
    if arguments.vararg is not None and arguments.vararg.annotation is None:
        return False
    if arguments.kwarg is not None and arguments.kwarg.annotation is None:
        return False
    return node.returns is not None


def _rank(modules: list[ModuleCoverage]) -> list[ModuleCoverage]:
    """Sort modules from the highest hardening need to the lowest."""
    return sorted(
        modules,
        key=lambda module: (
            -module.hardening_score,
            module.public_functions,
            module.path,
        ),
    )


def _totals(modules: list[ModuleCoverage]) -> dict[str, Any]:
    """Pool the per-module counts and ratios over every counted function."""
    total_functions = sum(module.public_functions for module in modules)
    documented = sum(module.documented_functions for module in modules)
    annotated = sum(module.annotated_functions for module in modules)
    fully = sum(module.fully_documented_functions for module in modules)
    if total_functions:
        doc_ratio = documented / total_functions
        ann_ratio = annotated / total_functions
    else:
        doc_ratio = 1.0
        ann_ratio = 1.0
    return {
        "modules": len(modules),
        "public_functions": total_functions,
        "documented_functions": documented,
        "annotated_functions": annotated,
        "fully_documented_functions": fully,
        "missing_docstrings": sum(len(module.missing_docstrings) for module in modules),
        "missing_annotations": sum(
            len(module.missing_annotations) for module in modules
        ),
        "docstring_coverage": round(doc_ratio, 4),
        "annotation_coverage": round(ann_ratio, 4),
        "combined_coverage": round((doc_ratio + ann_ratio) / 2, 4),
    }
