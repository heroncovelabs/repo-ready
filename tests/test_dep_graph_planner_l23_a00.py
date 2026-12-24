import json

import pytest

from repo_ready.dep_graph_ast_l23_a00 import (
    DependencyParseError,
    build_dependency_graph,
    extract_import_refs,
    module_name_from_path,
)
from repo_ready.dep_graph_planner_l23_a00 import (
    find_cycles,
    impacted_modules,
    summarize,
    to_json,
    topological_waves,
)


def test_module_name_from_path_handles_packages_and_backslashes():
    assert module_name_from_path("pkg/sub/mod.py") == ("pkg.sub.mod", False)
    assert module_name_from_path("pkg\\__init__.py") == ("pkg", True)


def test_module_name_from_path_rejects_bad_paths():
    with pytest.raises(ValueError):
        module_name_from_path("")
    with pytest.raises(ValueError):
        module_name_from_path("/abs/mod.py")
    with pytest.raises(ValueError):
        module_name_from_path("readme.txt")
    with pytest.raises(ValueError):
        module_name_from_path("pkg/bad-name.py")
    with pytest.raises(ValueError):
        module_name_from_path("__init__.py")


def test_extract_absolute_and_from_imports():
    src = "import os\nimport a.b\nfrom c import d\nfrom e import *\n"
    assert extract_import_refs(src, "m") == ["a.b", "c", "c.d", "e", "os"]


def test_extract_relative_imports_resolve_against_package():
    src = "from . import sib\nfrom ..up import x\n"
    assert extract_import_refs(src, "pkg.sub.mod") == ["pkg.sub", "pkg.sub.sib", "pkg.up", "pkg.up.x"]
    assert extract_import_refs("from . import z\n", "pkg", True) == ["pkg", "pkg.z"]


def test_relative_import_beyond_top_level_raises():
    with pytest.raises(DependencyParseError):
        extract_import_refs("from ...x import y\n", "pkg.sub.mod")


def test_syntax_error_raises_parse_error():
    with pytest.raises(DependencyParseError):
        extract_import_refs("def broken(:\n", "m")


def test_build_graph_filters_to_local_modules_and_skips_self():
    graph = build_dependency_graph(
        {
            "app/__init__.py": "",
            "app/core.py": "import os\nfrom app import util\nfrom app.core import helper\n",
            "app/util.py": "from . import core\n",
        }
    )
    assert graph == {
        "app": [],
        "app.core": ["app", "app.util"],
        "app.util": ["app", "app.core"],
    }


def test_build_graph_rejects_duplicate_modules():
    with pytest.raises(ValueError):
        build_dependency_graph({"a.py": "", "a/__init__.py": ""})


def test_diamond_waves():
    graph = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}
    assert topological_waves(graph) == [["base"], ["left", "right"], ["top"]]
    assert find_cycles(graph) == []


def test_empty_graph_has_no_waves_or_cycles():
    assert topological_waves({}) == []
    assert find_cycles({}) == []


def test_cycles_are_canonical_sccs():
    graph = {"c": ["b"], "b": ["a"], "a": ["b"], "z": ["z"], "m": []}
    assert find_cycles(graph) == [["a", "b"], ["z"]]


def test_cycle_members_scheduled_in_one_wave():
    graph = {"a": ["b"], "b": ["a"], "user": ["a"]}
    assert topological_waves(graph) == [["a", "b"], ["user"]]


def test_unknown_dependency_rejected():
    with pytest.raises(ValueError):
        topological_waves({"a": ["ghost"]})


def test_impact_is_transitive_over_importers():
    graph = {"base": [], "mid": ["base"], "top": ["mid"], "other": []}
    assert impacted_modules(graph, ["base.py"]) == ["base", "mid", "top"]
    assert impacted_modules(graph, ["mid.py"]) == ["mid", "top"]
    assert impacted_modules(graph, ["other.py"]) == ["other"]


def test_impact_ignores_non_python_and_unknown_paths():
    graph = {"base": [], "top": ["base"]}
    assert impacted_modules(graph, ["README.md", "gone.py"]) == []
    assert impacted_modules(graph, []) == []


def test_impact_rejects_malformed_python_path():
    with pytest.raises(ValueError):
        impacted_modules({"a": []}, ["bad-name.py"])


def test_summarize_fields_and_json_round_trip():
    sources = {
        "p/__init__.py": "",
        "p/a.py": "from p import b\n",
        "p/b.py": "from p import a\n",
        "p/c.py": "from p.a import x\n",
    }
    summary = summarize(sources, ["p/b.py"])
    assert summary["node_count"] == 4
    assert summary["edge_count"] == 6
    assert summary["cycles"] == [["p.a", "p.b"]]
    assert summary["waves"] == [["p"], ["p.a", "p.b"], ["p.c"]]
    assert summary["impacted_modules"] == ["p.a", "p.b", "p.c"]
    decoded = json.loads(to_json(summary))
    assert decoded["cycles"] == [["p.a", "p.b"]]
    assert decoded["impacted_modules"] == ["p.a", "p.b", "p.c"]


def test_summarize_without_changes_has_empty_impact():
    summary = summarize({"x.py": "import y\n", "y.py": ""})
    assert summary["impacted_modules"] == []
    assert summary["waves"] == [["y"], ["x"]]
