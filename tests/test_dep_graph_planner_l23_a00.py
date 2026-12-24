import json

import pytest

from repo_ready.dep_graph_ast_l23_a00 import (
    build_import_graph,
    module_name_for_path,
    resolve_module_imports,
)
from repo_ready.dep_graph_planner_l23_a00 import (
    find_cycles,
    impacted_from_paths,
    impacted_modules,
    plan_waves,
    summarize,
    to_json,
)


# ---------- AST extraction ----------

def test_module_name_for_path_handles_packages_and_modules():
    assert module_name_for_path("pkg/mod.py") == ("pkg.mod", False)
    assert module_name_for_path("pkg/__init__.py") == ("pkg", True)


@pytest.mark.parametrize(
    "bad",
    ["/abs/x.py", "pkg/mod.txt", "pkg//mod.py", "pkg/1bad.py", "__init__.py", ".py"],
)
def test_module_name_for_path_rejects_invalid_paths(bad):
    with pytest.raises(ValueError):
        module_name_for_path(bad)


def test_module_name_for_path_rejects_non_string():
    with pytest.raises(TypeError):
        module_name_for_path(3)


def test_resolve_absolute_and_nested_imports():
    src = "import pkg.a\nfrom pkg.b import thing\ndef f():\n    import pkg.c.d\n"
    known = {"pkg", "pkg.a", "pkg.b", "pkg.c", "pkg.c.d"}
    assert resolve_module_imports(src, "pkg.x", known_modules=known) == [
        "pkg.a",
        "pkg.b",
        "pkg.c.d",
    ]


def test_from_import_of_submodule_is_resolved():
    src = "from pkg import b\n"
    known = {"pkg", "pkg.b"}
    assert resolve_module_imports(src, "pkg.a", known_modules=known) == ["pkg", "pkg.b"]


def test_external_imports_and_self_imports_are_ignored():
    src = "import os\nimport json\nimport pkg.a\n"
    assert resolve_module_imports(src, "pkg.a", known_modules={"pkg.a"}) == []


def test_relative_import_from_module_resolves_to_sibling():
    src = "from . import util\nfrom .util import helper\n"
    known = {"pkg", "pkg.util", "pkg.main"}
    assert resolve_module_imports(src, "pkg.main", known_modules=known) == ["pkg", "pkg.util"]


def test_relative_import_from_package_init_stays_in_package():
    src = "from .core import run\n"
    known = {"pkg", "pkg.core"}
    assert resolve_module_imports(src, "pkg", is_package=True, known_modules=known) == [
        "pkg.core"
    ]


def test_relative_import_beyond_top_level_is_dropped():
    src = "from ... import nothing\n"
    known = {"pkg", "pkg.a"}
    assert resolve_module_imports(src, "pkg.a", known_modules=known) == []


def test_resolve_rejects_bad_inputs():
    with pytest.raises(TypeError):
        resolve_module_imports(b"import x", "m", known_modules=set())
    with pytest.raises(ValueError):
        resolve_module_imports("", "", known_modules=set())


def test_resolve_raises_syntax_error_on_bad_source():
    with pytest.raises(SyntaxError):
        resolve_module_imports("def broken(:\n", "m", known_modules={"m"})


# ---------- graph building ----------

def test_build_graph_reports_modules_imports_and_syntax_errors():
    sources = {
        "pkg/__init__.py": "",
        "pkg/a.py": "from pkg import b\n",
        "pkg/b.py": "import pkg.c\n",
        "pkg/c.py": "def oops(:\n",
    }
    graph = build_import_graph(sources)
    assert graph["modules"] == {
        "pkg": "pkg/__init__.py",
        "pkg.a": "pkg/a.py",
        "pkg.b": "pkg/b.py",
        "pkg.c": "pkg/c.py",
    }
    assert graph["imports"] == {
        "pkg": [],
        "pkg.a": ["pkg", "pkg.b"],
        "pkg.b": ["pkg.c"],
        "pkg.c": [],
    }
    assert graph["parse_errors"] == ["pkg/c.py"]


def test_build_graph_rejects_non_mapping():
    with pytest.raises(TypeError):
        build_import_graph(["pkg/a.py"])


def test_build_graph_rejects_invalid_path():
    with pytest.raises(ValueError):
        build_import_graph({"pkg/bad-name.py": ""})


def test_build_graph_rejects_non_string_source():
    with pytest.raises(TypeError):
        build_import_graph({"pkg/a.py": None})


def test_build_graph_empty_input_gives_empty_graph():
    graph = build_import_graph({})
    assert graph == {"modules": {}, "imports": {}, "parse_errors": []}


# ---------- planning ----------

DIAMOND = {
    "app": ["left", "right"],
    "left": ["base"],
    "right": ["base"],
    "base": [],
}


def test_diamond_waves_are_kahn_layers():
    assert plan_waves(DIAMOND) == [["base"], ["left", "right"], ["app"]]


def test_diamond_has_no_cycles():
    assert find_cycles(DIAMOND) == []


def test_empty_graph_has_no_waves_or_cycles():
    assert plan_waves({}) == []
    assert find_cycles({}) == []


def test_independent_modules_share_wave_zero_sorted():
    assert plan_waves({"zeta": [], "alpha": [], "mid": []}) == [["alpha", "mid", "zeta"]]


def test_cycle_is_reported_as_sorted_component():
    graph = {"b": ["c"], "c": ["a"], "a": ["b"], "d": ["a"], "e": []}
    assert find_cycles(graph) == [["a", "b", "c"]]


def test_two_cycles_are_sorted_and_cycle_members_share_wave():
    graph = {
        "x": ["y"],
        "y": ["x"],
        "a": ["b"],
        "b": ["a"],
        "top": ["x", "a"],
    }
    assert find_cycles(graph) == [["a", "b"], ["x", "y"]]
    assert plan_waves(graph) == [["a", "b", "x", "y"], ["top"]]


def test_self_loop_is_not_reported_as_cycle():
    assert find_cycles({"a": ["a"]}) == []


def test_plan_waves_rejects_unknown_dependency():
    with pytest.raises(ValueError):
        plan_waves({"a": ["ghost"]})


def test_plan_waves_rejects_string_dependencies():
    with pytest.raises(TypeError):
        plan_waves({"a": "b", "b": []})


def test_plan_waves_rejects_non_mapping():
    with pytest.raises(TypeError):
        plan_waves([("a", [])])


# ---------- impact ----------

def test_transitive_impact_follows_importers():
    # app -> left -> base, app -> right -> base
    assert impacted_modules(DIAMOND, ["base"]) == ["app", "base", "left", "right"]


def test_impact_of_leaf_importer_is_minimal():
    assert impacted_modules(DIAMOND, ["left"]) == ["app", "left"]


def test_impact_of_root_is_itself():
    assert impacted_modules(DIAMOND, ["app"]) == ["app"]


def test_impact_with_no_changes_is_empty():
    assert impacted_modules(DIAMOND, []) == []


def test_impact_rejects_unknown_module():
    with pytest.raises(ValueError):
        impacted_modules(DIAMOND, ["missing"])


def test_impact_rejects_plain_string_argument():
    with pytest.raises(TypeError):
        impacted_modules(DIAMOND, "base")


def test_impact_through_cycle_includes_whole_cycle():
    graph = {"a": ["b"], "b": ["a"], "c": ["a"]}
    assert impacted_modules(graph, ["b"]) == ["a", "b", "c"]


def test_impacted_from_paths_maps_files_and_ignores_others():
    sources = {
        "pkg/__init__.py": "",
        "pkg/base.py": "",
        "pkg/user.py": "from . import base\n",
        "pkg/top.py": "from pkg import user\n",
    }
    graph = build_import_graph(sources)
    result = impacted_from_paths(graph, ["pkg/base.py", "README.md"])
    assert result == ["pkg.base", "pkg.top", "pkg.user"]
    assert impacted_from_paths(graph, ["pkg/top.py"]) == ["pkg.top"]
    assert impacted_from_paths(graph, []) == []


def test_impacted_from_paths_rejects_plain_string():
    graph = build_import_graph({"pkg/a.py": ""})
    with pytest.raises(TypeError):
        impacted_from_paths(graph, "pkg/a.py")


# ---------- summary and JSON ----------

def test_summary_fields_for_diamond_graph():
    sources = {
        "app/__init__.py": "",
        "app/base.py": "",
        "app/left.py": "from .base import x\n",
        "app/right.py": "from .base import y\n",
        "app/main.py": "from .left import a\nfrom .right import b\n",
    }
    graph = build_import_graph(sources)
    result = summarize(graph, ["app/base.py"])
    assert result["node_count"] == 5
    assert result["edge_count"] == 4
    assert result["cycles"] == []
    assert result["waves"] == [
        ["app", "app.base"],
        ["app.left", "app.right"],
        ["app.main"],
    ]
    assert result["impacted_modules"] == [
        "app.base",
        "app.left",
        "app.main",
        "app.right",
    ]


def test_summary_without_changes_has_empty_impact_and_cycles_reported():
    graph = {"imports": {"a": ["b"], "b": ["a"]}, "modules": {}, "parse_errors": []}
    result = summarize(graph)
    assert result == {
        "node_count": 2,
        "edge_count": 2,
        "cycles": [["a", "b"]],
        "waves": [["a", "b"]],
        "impacted_modules": [],
    }


def test_summary_rejects_non_mapping_graph():
    with pytest.raises(TypeError):
        summarize(["not", "a", "graph"])


def test_to_json_is_sorted_and_round_trips():
    summary = summarize({"imports": {"b": [], "a": ["b"]}})
    text = to_json(summary)
    assert json.loads(text) == summary
    assert text.index('"cycles"') < text.index('"waves"')
    assert to_json(summary) == text


def test_to_json_rejects_non_mapping():
    with pytest.raises(TypeError):
        to_json([1, 2])
