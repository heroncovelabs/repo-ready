import json

import pytest

from repo_ready.dep_graph_ast_l23_d00 import (
    DepGraphError,
    build_dependency_graph,
    extract_import_candidates,
    module_name_for_path,
    resolve_module_name,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    analyze_sources,
    find_cycles,
    impacted_modules,
    plan_waves,
    strongly_connected_components,
    summarize,
    to_json,
    validate_graph,
)

DIAMOND = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}


def _pkg_sources():
    return {
        "pkg/__init__.py": "",
        "pkg/a.py": "from . import b\n",
        "pkg/b.py": "from .c import thing\n",
        "pkg/c.py": "",
        "pkg/sub/__init__.py": "",
        "pkg/sub/d.py": "from ..a import z\n",
    }


# ---------- path mapping ----------

def test_module_name_for_path_plain_and_package():
    assert module_name_for_path("pkg/sub/mod.py") == "pkg.sub.mod"
    assert module_name_for_path("pkg/__init__.py") == "pkg"
    assert module_name_for_path("pkg\\sub\\mod.py") == "pkg.sub.mod"


@pytest.mark.parametrize(
    "bad",
    ["", "/abs/x.py", "a/../b.py", "a//b.py", "x.txt", "a-b.py", "1x.py", "__init__.py"],
)
def test_module_name_for_path_rejects_malformed(bad):
    with pytest.raises(DepGraphError):
        module_name_for_path(bad)


def test_module_name_for_path_rejects_non_string():
    with pytest.raises(DepGraphError):
        module_name_for_path(3)


# ---------- extraction and resolution ----------

def test_extract_absolute_and_from_imports_sorted_unique():
    src = "import os\nimport pkg.c\nfrom pkg.c import thing\nimport pkg.c\n"
    assert extract_import_candidates(src, "x") == ["os", "pkg.c", "pkg.c.thing"]


def test_extract_relative_import_from_module_and_package():
    # module pkg.b: "from .c import thing" -> pkg.c
    assert extract_import_candidates("from .c import thing\n", "pkg.b") == [
        "pkg.c",
        "pkg.c.thing",
    ]
    # package pkg.sub (__init__): "from . import x" -> base pkg.sub, and pkg.sub.x
    assert extract_import_candidates("from . import x\n", "pkg.sub", True) == [
        "pkg.sub",
        "pkg.sub.x",
    ]
    # module pkg.sub.d: "from ..a import z" -> pkg.a
    assert extract_import_candidates("from ..a import z\n", "pkg.sub.d") == [
        "pkg.a",
        "pkg.a.z",
    ]


def test_star_import_adds_only_module():
    assert extract_import_candidates("from os.path import *\n", "x") == ["os.path"]


def test_relative_import_escaping_top_level_raises():
    with pytest.raises(DepGraphError):
        extract_import_candidates("from ... import q\n", "pkg.b")


def test_syntax_error_raises_dep_graph_error():
    with pytest.raises(DepGraphError, match="syntax error"):
        build_dependency_graph({"bad.py": "def broken(:\n"})


def test_non_string_source_raises():
    with pytest.raises(DepGraphError):
        extract_import_candidates(None, "x")


def test_resolve_longest_prefix():
    known = frozenset({"pkg", "pkg.c"})
    assert resolve_module_name("pkg.c.thing", known) == "pkg.c"
    assert resolve_module_name("pkg.zz", known) == "pkg"
    assert resolve_module_name("other", known) is None


def test_build_graph_resolves_relative_and_package_imports():
    graph = build_dependency_graph(_pkg_sources())
    assert graph == {
        "pkg": [],
        "pkg.a": ["pkg", "pkg.b"],
        "pkg.b": ["pkg.c"],
        "pkg.c": [],
        "pkg.sub": [],
        "pkg.sub.d": ["pkg.a"],
    }


def test_build_graph_drops_third_party_and_self_imports():
    graph = build_dependency_graph({"m.py": "import os\nimport m\n", "n.py": "import m.sub\n"})
    assert graph == {"m": [], "n": ["m"]}


def test_build_graph_duplicate_module_raises():
    with pytest.raises(DepGraphError, match="duplicate"):
        build_dependency_graph({"pkg/x.py": "", "pkg/x/__init__.py": ""})


# ---------- validation ----------

@pytest.mark.parametrize(
    "graph",
    [
        {"a": ["zz"]},
        {"a": ["a"]},
        {"": []},
        {"a": "b"},
        {"a": [1]},
        ["a"],
    ],
)
def test_validate_graph_rejects_bad_input(graph):
    with pytest.raises(DepGraphError):
        validate_graph(graph)


def test_validate_graph_normalises_order_and_duplicates():
    assert validate_graph({"b": ["a", "a"], "a": []}) == {"a": [], "b": ["a"]}


# ---------- cycles ----------

def test_scc_and_cycles_canonical():
    graph = {"a": ["b"], "b": ["c"], "c": ["a", "d"], "d": []}
    assert strongly_connected_components(graph) == [["a", "b", "c"], ["d"]]
    assert find_cycles(graph) == [["a", "b", "c"]]


def test_no_cycles_in_dag():
    assert find_cycles(DIAMOND) == []


def test_two_disjoint_cycles_sorted():
    graph = {"q": ["r"], "r": ["q"], "a": ["b"], "b": ["a"]}
    assert find_cycles(graph) == [["a", "b"], ["q", "r"]]


def test_waves_put_cycle_members_together():
    graph = {"x": ["y"], "y": ["x"], "z": []}
    assert plan_waves(graph) == [["x", "y", "z"]]


def test_waves_with_cycle_then_dependent():
    graph = {"x": ["y"], "y": ["x"], "top": ["x"]}
    assert plan_waves(graph) == [["x", "y"], ["top"]]


# ---------- waves ----------

def test_diamond_waves():
    assert plan_waves(DIAMOND) == [["d"], ["b", "c"], ["a"]]


def test_empty_graph_has_no_waves():
    assert plan_waves({}) == []


def test_independent_modules_single_wave_sorted():
    assert plan_waves({"c": [], "a": [], "b": []}) == [["a", "b", "c"]]


def test_waves_are_dependency_first():
    graph = build_dependency_graph(_pkg_sources())
    waves = plan_waves(graph)
    assert waves == [["pkg", "pkg.c", "pkg.sub"], ["pkg.b"], ["pkg.a"], ["pkg.sub.d"]]


# ---------- impact ----------

def test_impact_transitive_diamond():
    assert impacted_modules(DIAMOND, ["d"]) == ["a", "b", "c", "d"]
    assert impacted_modules(DIAMOND, ["b"]) == ["a", "b"]
    assert impacted_modules(DIAMOND, ["a"]) == ["a"]


def test_impact_ignores_unknown_and_empty():
    assert impacted_modules(DIAMOND, []) == []
    assert impacted_modules(DIAMOND, ["nope"]) == []


def test_impact_rejects_plain_string():
    with pytest.raises(DepGraphError):
        impacted_modules(DIAMOND, "d")


def test_impact_on_package_graph():
    graph = build_dependency_graph(_pkg_sources())
    assert impacted_modules(graph, ["pkg.c"]) == ["pkg.a", "pkg.b", "pkg.c", "pkg.sub.d"]


# ---------- summary and serialisation ----------

def test_summary_diamond_exact():
    s = summarize(DIAMOND, ["d.py"])
    assert s == {
        "node_count": 4,
        "edge_count": 4,
        "cycles": [],
        "waves": [["d"], ["b", "c"], ["a"]],
        "impacted_modules": ["a", "b", "c", "d"],
    }


def test_summary_ignores_non_python_changes():
    s = summarize(DIAMOND, ["README.md"])
    assert s["impacted_modules"] == []


def test_summary_rejects_malformed_python_path():
    with pytest.raises(DepGraphError):
        summarize(DIAMOND, ["bad-name.py"])


def test_summary_rejects_string_changed_paths():
    with pytest.raises(DepGraphError):
        summarize(DIAMOND, "d.py")


def test_analyze_sources_package_exact():
    s = analyze_sources(_pkg_sources(), ["pkg/c.py"])
    assert s == {
        "node_count": 6,
        "edge_count": 4,
        "cycles": [],
        "waves": [["pkg", "pkg.c", "pkg.sub"], ["pkg.b"], ["pkg.a"], ["pkg.sub.d"]],
        "impacted_modules": ["pkg.a", "pkg.b", "pkg.c", "pkg.sub.d"],
    }


def test_analyze_sources_reports_cycle():
    s = analyze_sources({"p.py": "import q\n", "q.py": "import p\n", "r.py": ""})
    assert s["cycles"] == [["p", "q"]]
    assert s["waves"] == [["p", "q", "r"]]
    assert s["edge_count"] == 2


def test_empty_summary():
    s = summarize({})
    assert s == {
        "node_count": 0,
        "edge_count": 0,
        "cycles": [],
        "waves": [],
        "impacted_modules": [],
    }


def test_to_json_round_trip_and_sorted_keys():
    s = summarize(DIAMOND, ["d.py"])
    text = to_json(s)
    assert json.loads(text) == s
    assert text.index('"cycles"') < text.index('"edge_count"')
