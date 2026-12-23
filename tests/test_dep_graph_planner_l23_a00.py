"""Tests for the import graph analyzer and execution wave planner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from repo_ready.dep_graph_ast_l23_a00 import (
    ImportGraphError,
    build_graph,
    build_module_index,
    module_name_for_path,
    modules_for_paths,
    resolve_imports,
)
from repo_ready.dep_graph_planner_l23_a00 import (
    analyze_repository,
    build_summary,
    find_cycles,
    impacted_modules,
    normalize_graph,
    strongly_connected_components,
    summary_to_json,
    topological_waves,
)


def write_files(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


# ---------- module naming ----------


def test_module_name_for_path_plain_and_package(tmp_path: Path) -> None:
    assert module_name_for_path(tmp_path / "pkg" / "mod.py", tmp_path) == "pkg.mod"
    assert module_name_for_path(tmp_path / "pkg" / "__init__.py", tmp_path) == "pkg"
    assert module_name_for_path("pkg/sub/leaf.py", tmp_path) == "pkg.sub.leaf"


def test_module_name_rejects_non_python_and_outside_paths(tmp_path: Path) -> None:
    with pytest.raises(ImportGraphError):
        module_name_for_path("pkg/data.txt", tmp_path)
    with pytest.raises(ImportGraphError):
        module_name_for_path(tmp_path.parent / "elsewhere.py", tmp_path)


def test_module_name_rejects_invalid_segment(tmp_path: Path) -> None:
    with pytest.raises(ImportGraphError):
        module_name_for_path("my-pkg/mod.py", tmp_path)


# ---------- import resolution ----------


def test_resolve_absolute_imports_expands_prefixes() -> None:
    source = "import os\nimport a.b.c\nfrom x.y import z\n"
    assert resolve_imports(source, "m", False) == [
        "a",
        "a.b",
        "a.b.c",
        "os",
        "x.y",
        "x.y.z",
    ]


def test_resolve_relative_imports_from_module() -> None:
    source = "from . import sib\nfrom .. import up\nfrom ..other import thing\n"
    assert resolve_imports(source, "pkg.sub.mod", False) == [
        "pkg",
        "pkg.other",
        "pkg.other.thing",
        "pkg.sub",
        "pkg.sub.sib",
        "pkg.up",
    ]


def test_resolve_relative_imports_from_package_init() -> None:
    assert resolve_imports("from . import x\n", "pkg.sub", True) == [
        "pkg.sub",
        "pkg.sub.x",
    ]


def test_relative_import_beyond_top_level_raises() -> None:
    with pytest.raises(ImportGraphError):
        resolve_imports("from ... import x\n", "pkg.mod", False)


def test_syntax_error_raises() -> None:
    with pytest.raises(ImportGraphError):
        resolve_imports("def broken(:\n", "m", False)


def test_star_import_adds_only_source_module() -> None:
    assert resolve_imports("from a.b import *\n", "m", False) == ["a.b"]


# ---------- graph building ----------


def test_build_graph_diamond_waves(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "a/__init__.py": "",
            "a/base.py": "",
            "a/left.py": "from a.base import b\n",
            "a/right.py": "from a.base import b\n",
            "a/top.py": "from a.left import l\nfrom a.right import r\n",
        },
    )
    graph = build_graph(tmp_path)
    assert graph == {
        "a": [],
        "a.base": [],
        "a.left": ["a.base"],
        "a.right": ["a.base"],
        "a.top": ["a.left", "a.right"],
    }
    assert topological_waves(graph) == [
        ["a", "a.base"],
        ["a.left", "a.right"],
        ["a.top"],
    ]
    assert find_cycles(graph) == []


def test_build_graph_relative_import_resolves_to_sibling(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "",
            "pkg/util.py": "from .core import helper\n",
        },
    )
    graph = build_graph(tmp_path)
    assert graph["pkg.util"] == ["pkg.core"]
    assert graph["pkg.core"] == []


def test_build_graph_ignores_external_imports(tmp_path: Path) -> None:
    write_files(tmp_path, {"pkg/__init__.py": "", "pkg/m.py": "import json\nimport requests\n"})
    assert build_graph(tmp_path) == {"pkg": [], "pkg.m": []}


def test_build_graph_syntax_error_raises(tmp_path: Path) -> None:
    write_files(tmp_path, {"pkg/__init__.py": "", "pkg/bad.py": "class (\n"})
    with pytest.raises(ImportGraphError):
        build_graph(tmp_path)


def test_build_module_index_rejects_duplicate_module(tmp_path: Path) -> None:
    write_files(tmp_path, {"foo.py": "", "foo/__init__.py": ""})
    with pytest.raises(ImportGraphError):
        build_module_index(tmp_path)


def test_build_module_index_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(ImportGraphError):
        build_module_index(tmp_path / "missing")


def test_build_module_index_skips_hidden_directories(tmp_path: Path) -> None:
    write_files(tmp_path, {"pkg/__init__.py": "", ".hidden/x.py": ""})
    assert sorted(build_module_index(tmp_path)) == ["pkg"]


def test_modules_for_paths_filters_and_sorts(tmp_path: Path) -> None:
    modules = ["pkg", "pkg.a", "pkg.b"]
    paths = ["pkg/b.py", tmp_path / "pkg" / "a.py", "README.md", "pkg/missing.py", "pkg/b.py"]
    assert modules_for_paths(paths, tmp_path, modules) == ["pkg.a", "pkg.b"]


# ---------- cycles and waves ----------

DIAMOND = {
    "a": [],
    "a.base": [],
    "a.left": ["a.base"],
    "a.right": ["a.base"],
    "a.top": ["a.left", "a.right"],
}


def test_scc_and_cycles_are_canonical() -> None:
    graph = {"c": ["a"], "b": ["a"], "a": ["b"], "d": ["d"]}
    assert strongly_connected_components(graph) == [["a", "b"], ["c"], ["d"]]
    assert find_cycles(graph) == [["a", "b"]]


def test_self_import_is_not_a_cycle() -> None:
    assert find_cycles({"x": ["x"]}) == []


def test_waves_with_cycle_group_members_together() -> None:
    graph = {"a": ["b"], "b": ["a"], "c": ["a"]}
    assert topological_waves(graph) == [["a", "b"], ["c"]]


def test_waves_for_diamond_and_empty_graph() -> None:
    assert topological_waves(DIAMOND) == [
        ["a", "a.base"],
        ["a.left", "a.right"],
        ["a.top"],
    ]
    assert topological_waves({}) == []


def test_undeclared_dependency_becomes_node() -> None:
    graph = normalize_graph({"a": ["ext"]})
    assert graph == {"a": ["ext"], "ext": []}


def test_normalize_graph_rejects_malformed_input() -> None:
    with pytest.raises(TypeError):
        normalize_graph(["a"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_graph({"a": "b"})
    with pytest.raises(ValueError):
        normalize_graph({"": []})
    with pytest.raises(ValueError):
        normalize_graph({"a": [""]})


# ---------- impact analysis ----------


def test_impact_is_transitive_over_dependents() -> None:
    assert impacted_modules(DIAMOND, ["a.base"]) == [
        "a.base",
        "a.left",
        "a.right",
        "a.top",
    ]
    assert impacted_modules(DIAMOND, ["a.left"]) == ["a.left", "a.top"]
    assert impacted_modules(DIAMOND, ["a.top"]) == ["a.top"]


def test_impact_empty_and_invalid_inputs() -> None:
    assert impacted_modules(DIAMOND, []) == []
    with pytest.raises(ValueError):
        impacted_modules(DIAMOND, ["missing"])
    with pytest.raises(TypeError):
        impacted_modules(DIAMOND, [3])  # type: ignore[list-item]


# ---------- summary and serialisation ----------


def test_build_summary_fields_for_diamond() -> None:
    summary = build_summary(DIAMOND, ["a.left"])
    assert summary == {
        "node_count": 5,
        "edge_count": 4,
        "cycles": [],
        "waves": [["a", "a.base"], ["a.left", "a.right"], ["a.top"]],
        "impacted_modules": ["a.left", "a.top"],
    }


def test_build_summary_with_cycle_reports_cycle() -> None:
    summary = build_summary({"x": ["y"], "y": ["x"]})
    assert summary["cycles"] == [["x", "y"]]
    assert summary["impacted_modules"] == []
    assert summary["edge_count"] == 2


def test_summary_to_json_round_trips_deterministically() -> None:
    summary = build_summary(DIAMOND, ["a.base"])
    text = summary_to_json(summary)
    assert json.loads(text) == summary
    assert text == summary_to_json(summary)
    assert list(json.loads(text)) == sorted(summary)


def test_analyze_repository_end_to_end(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/models.py": "",
            "app/service.py": "from .models import User\n",
            "app/api.py": "from app.service import run\n",
        },
    )
    result = analyze_repository(tmp_path, ["app/models.py"])
    assert result["node_count"] == 4
    assert result["edge_count"] == 2
    assert result["cycles"] == []
    assert result["impacted_modules"] == ["app.api", "app.models", "app.service"]
    assert result["waves"][0] == ["app", "app.models"]
