import json

import pytest

from repo_ready.dep_graph_ast_l23_b00 import (
    ImportSyntaxError,
    build_import_graph,
    extract_imports,
    path_to_module,
    resolve_imports,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    analyze_sources,
    find_cycles,
    impacted_modules,
    plan_waves,
    summarize,
    to_json,
)


DIAMOND = {
    "a": ["b", "c"],
    "b": ["d"],
    "c": ["d"],
    "d": [],
}


# ---------- path_to_module ----------

def test_path_to_module_plain_and_package():
    assert path_to_module("pkg/a.py") == ("pkg.a", False)
    assert path_to_module("pkg/__init__.py") == ("pkg", True)
    assert path_to_module("./pkg/sub/b.py") == ("pkg.sub.b", False)


def test_path_to_module_rejects_bad_input():
    with pytest.raises(TypeError):
        path_to_module(None)
    with pytest.raises(ValueError):
        path_to_module("")
    with pytest.raises(ValueError):
        path_to_module("/abs/a.py")
    with pytest.raises(ValueError):
        path_to_module("a.txt")
    with pytest.raises(ValueError):
        path_to_module("__init__.py")
    with pytest.raises(ValueError):
        path_to_module("my-pkg/a.py")


# ---------- extraction ----------

def test_extract_absolute_imports():
    src = "import os\nimport pkg.a\nfrom pkg.b import c\n"
    assert extract_imports(src, "pkg.m") == ["os", "pkg.a", "pkg.b", "pkg.b.c"]


def test_extract_relative_import_from_module():
    src = "from . import x\nfrom .y import z\n"
    # pkg/sub/mod.py is a module inside package pkg.sub
    assert extract_imports(src, "pkg.sub.mod") == [
        "pkg.sub",
        "pkg.sub.x",
        "pkg.sub.y",
        "pkg.sub.y.z",
    ]


def test_extract_relative_import_from_package_init():
    src = "from . import x\n"
    assert extract_imports(src, "pkg.sub", is_package=True) == ["pkg.sub", "pkg.sub.x"]


def test_extract_double_dot_goes_up_one_package():
    src = "from .. import shared\n"
    assert extract_imports(src, "pkg.sub.mod") == ["pkg", "pkg.shared"]


def test_relative_import_beyond_top_level_raises():
    with pytest.raises(ValueError):
        extract_imports("from ... import x\n", "pkg.mod")


def test_star_import_and_nested_imports():
    src = "from pkg.a import *\ndef f():\n    import pkg.b\n"
    assert extract_imports(src, "m") == ["pkg.a", "pkg.b"]


def test_syntax_error_is_reported_with_name():
    with pytest.raises(ImportSyntaxError) as info:
        extract_imports("def f(:\n", "bad", source_name="pkg/bad.py")
    assert info.value.source_name == "pkg/bad.py"
    assert "pkg/bad.py" in str(info.value)
    assert isinstance(info.value, ValueError)


def test_extract_rejects_bad_types():
    with pytest.raises(TypeError):
        extract_imports(b"import x", "m")
    with pytest.raises(ValueError):
        extract_imports("import x", "")


def test_resolve_uses_longest_known_prefix():
    known = ["pkg", "pkg.a", "pkg.a.b"]
    candidates = ["pkg.a.b.c", "pkg.a", "os", "json.decoder", "pkg.zzz"]
    assert resolve_imports(candidates, known) == ["pkg", "pkg.a", "pkg.a.b"]


def test_resolve_rejects_empty_candidate():
    with pytest.raises(ValueError):
        resolve_imports([""], ["pkg"])


# ---------- graph building ----------

def test_build_graph_resolves_relative_imports():
    sources = {
        "pkg/__init__.py": "",
        "pkg/a.py": "from . import b\nimport os\n",
        "pkg/b.py": "from .c import thing\n",
        "pkg/c.py": "",
    }
    graph = build_import_graph(sources)
    assert graph == {
        "pkg": (),
        "pkg.a": ("pkg", "pkg.b"),
        "pkg.b": ("pkg.c",),
        "pkg.c": (),
    }


def test_build_graph_drops_self_imports_and_duplicates_path_modules():
    sources = {"pkg/a.py": "import pkg.a\n"}
    assert build_import_graph(sources) == {"pkg.a": ()}
    with pytest.raises(ValueError):
        build_import_graph({"pkg/a.py": "", "pkg/a/__init__.py": ""})


def test_build_graph_reports_syntax_error_path():
    with pytest.raises(ImportSyntaxError) as info:
        build_import_graph({"pkg/ok.py": "", "pkg/bad.py": "x = (\n"})
    assert info.value.source_name == "pkg/bad.py"


# ---------- cycles ----------

def test_no_cycles_in_diamond():
    assert find_cycles(DIAMOND) == []


def test_cycle_detection_returns_sorted_components():
    graph = {
        "z": ["y"],
        "y": ["z"],
        "a": ["b"],
        "b": ["c"],
        "c": ["a"],
        "solo": ["solo"],
        "free": [],
    }
    assert find_cycles(graph) == [["a", "b", "c"], ["solo"], ["y", "z"]]


def test_cycle_detection_rejects_unknown_dependency():
    with pytest.raises(ValueError):
        find_cycles({"a": ["ghost"]})


def test_cycle_detection_rejects_bad_graph_type():
    with pytest.raises(TypeError):
        find_cycles(["a", "b"])


# ---------- waves ----------

def test_diamond_waves():
    plan = plan_waves(DIAMOND)
    assert plan == {"waves": [["d"], ["b", "c"], ["a"]], "cyclic": []}


def test_independent_modules_share_wave_zero_sorted():
    plan = plan_waves({"m": [], "b": [], "a": []})
    assert plan["waves"] == [["a", "b", "m"]]


def test_empty_graph_has_no_waves():
    assert plan_waves({}) == {"waves": [], "cyclic": []}


def test_cycle_members_and_dependents_are_not_in_waves():
    graph = {"a": ["b"], "b": ["a"], "c": ["a"], "d": []}
    plan = plan_waves(graph)
    assert plan == {"waves": [["d"]], "cyclic": ["a", "b", "c"]}


# ---------- impact ----------

def test_transitive_impact_of_leaf_change():
    assert impacted_modules(DIAMOND, ["d"]) == ["a", "b", "c", "d"]


def test_impact_of_middle_change_is_minimal():
    assert impacted_modules(DIAMOND, ["b"]) == ["a", "b"]


def test_impact_of_root_change_is_only_root():
    assert impacted_modules(DIAMOND, ["a"]) == ["a"]


def test_impact_of_nothing_is_empty():
    assert impacted_modules(DIAMOND, []) == []


def test_impact_unknown_module_raises():
    with pytest.raises(ValueError):
        impacted_modules(DIAMOND, ["nope"])


def test_impact_with_cycle_terminates():
    graph = {"a": ["b"], "b": ["a"], "c": ["b"]}
    assert impacted_modules(graph, ["a"]) == ["a", "b", "c"]


# ---------- summary and JSON ----------

def test_summary_fields_for_diamond():
    summary = summarize(DIAMOND, ["d"])
    assert summary["node_count"] == 4
    assert summary["edge_count"] == 4
    assert summary["cycles"] == []
    assert summary["waves"] == [["d"], ["b", "c"], ["a"]]
    assert summary["cyclic"] == []
    assert summary["impacted_modules"] == ["a", "b", "c", "d"]


def test_summary_fields_for_cycle():
    summary = summarize({"a": ["b"], "b": ["a"], "c": []}, [])
    assert summary["node_count"] == 3
    assert summary["edge_count"] == 2
    assert summary["cycles"] == [["a", "b"]]
    assert summary["waves"] == [["c"]]
    assert summary["cyclic"] == ["a", "b"]
    assert summary["impacted_modules"] == []


def test_to_json_is_deterministic_and_round_trips():
    summary = summarize(DIAMOND, ["b"])
    text = to_json(summary)
    assert json.loads(text) == json.loads(json.dumps(summary))
    assert text == to_json(summary)
    assert '"node_count": 4' in text


def test_to_json_rejects_non_mapping():
    with pytest.raises(TypeError):
        to_json(["not", "a", "dict"])


def test_analyze_sources_end_to_end():
    sources = {
        "app/__init__.py": "",
        "app/core.py": "",
        "app/api.py": "from .core import run\n",
        "app/cli.py": "from app import api\n",
    }
    summary = analyze_sources(sources, ["app/core.py"])
    assert summary["node_count"] == 4
    assert summary["edge_count"] == 3
    assert summary["waves"] == [["app", "app.core"], ["app.api"], ["app.cli"]]
    assert summary["impacted_modules"] == ["app.api", "app.cli", "app.core"]


def test_analyze_sources_rejects_unknown_changed_path():
    with pytest.raises(ValueError):
        analyze_sources({"a.py": ""}, ["missing.py"])
