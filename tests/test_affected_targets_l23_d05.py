"""Tests for the diff hunk parser and the affected-target engine."""

from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_d05 import (
    AffectedTargetsError,
    RootConfig,
    Target,
    TargetGraph,
    compute_affected,
    path_matches,
    plan_test_batches,
    touched_paths,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    DiffParseError,
    Hunk,
    PathTraversalError,
    parse_unified_diff,
    validate_repo_path,
)


def diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


MODIFIED = diff(
    "diff --git a/src/app/main.py b/src/app/main.py",
    "index 111..222 100644",
    "--- a/src/app/main.py",
    "+++ b/src/app/main.py",
    "@@ -1,3 +1,4 @@",
    " import os",
    "-import sys",
    "+import sys as system",
    "+import json",
    " ",
)

ADDED = diff(
    "diff --git a/new.txt b/new.txt",
    "new file mode 100644",
    "--- /dev/null",
    "+++ b/new.txt",
    "@@ -0,0 +1,2 @@",
    "+alpha",
    "+beta",
)

DELETED = diff(
    "diff --git a/old.txt b/old.txt",
    "deleted file mode 100644",
    "--- a/old.txt",
    "+++ /dev/null",
    "@@ -1,2 +0,0 @@",
    "-x",
    "-y",
)

RENAMED = diff(
    "diff --git a/a.py b/b.py",
    "similarity index 100%",
    "rename from a.py",
    "rename to b.py",
)

BINARY = diff(
    "diff --git a/img.png b/img.png",
    "Binary files a/img.png and b/img.png differ",
)


def test_modified_file_exact_ranges() -> None:
    (file,) = parse_unified_diff(MODIFIED)
    assert file.status == "modified"
    assert file.path == "src/app/main.py"
    assert file.old_path is None
    assert file.is_binary is False
    assert file.hunks == [Hunk(1, 3, 1, 4)]
    assert file.added_ranges == [(2, 3)]
    assert file.removed_ranges == [(2, 2)]


def test_added_file() -> None:
    (file,) = parse_unified_diff(ADDED)
    assert file.status == "added"
    assert file.path == "new.txt"
    assert file.old_path is None
    assert file.added_ranges == [(1, 2)]
    assert file.removed_ranges == []


def test_deleted_file_keeps_old_path() -> None:
    (file,) = parse_unified_diff(DELETED)
    assert file.status == "deleted"
    assert file.path == "old.txt"
    assert file.added_ranges == []
    assert file.removed_ranges == [(1, 2)]


def test_rename_without_content_change() -> None:
    (file,) = parse_unified_diff(RENAMED)
    assert file.status == "renamed"
    assert file.path == "b.py"
    assert file.old_path == "a.py"
    assert file.hunks == []
    assert file.touched_paths() == ("a.py", "b.py")


def test_binary_file_has_no_hunks() -> None:
    (file,) = parse_unified_diff(BINARY)
    assert file.is_binary is True
    assert file.status == "modified"
    assert file.hunks == []
    assert file.added_ranges == []


def test_non_contiguous_added_lines_form_separate_ranges() -> None:
    text = diff(
        "diff --git a/f.txt b/f.txt",
        "--- a/f.txt",
        "+++ b/f.txt",
        "@@ -1,2 +1,4 @@",
        " a",
        "+b",
        "+c",
        " d",
        "@@ -10,1 +12,2 @@",
        "-z",
        "+p",
        "+q",
    )
    (file,) = parse_unified_diff(text)
    assert file.added_ranges == [(2, 3), (12, 13)]
    assert file.removed_ranges == [(10, 10)]


def test_multiple_files_in_one_diff() -> None:
    files = parse_unified_diff(MODIFIED + ADDED + DELETED + RENAMED + BINARY)
    assert [f.status for f in files] == ["modified", "added", "deleted", "renamed", "modified"]


def test_empty_input_yields_no_files() -> None:
    assert parse_unified_diff("") == []
    assert parse_unified_diff("  \n\n") == []


def test_text_without_diff_header_is_rejected() -> None:
    with pytest.raises(DiffParseError):
        parse_unified_diff("hello world\n")


def test_hunk_count_mismatch_is_rejected() -> None:
    text = diff(
        "diff --git a/f.txt b/f.txt",
        "--- a/f.txt",
        "+++ b/f.txt",
        "@@ -1,1 +1,1 @@",
        "+a",
        "+b",
    )
    with pytest.raises(DiffParseError):
        parse_unified_diff(text)


def test_truncated_hunk_is_rejected() -> None:
    text = diff(
        "diff --git a/f.txt b/f.txt",
        "--- a/f.txt",
        "+++ b/f.txt",
        "@@ -1,2 +1,2 @@",
        " a",
    )
    with pytest.raises(DiffParseError):
        parse_unified_diff(text)


def test_path_traversal_in_diff_is_rejected() -> None:
    text = diff(
        "diff --git a/../etc/x b/../etc/x",
        "--- a/../etc/x",
        "+++ b/../etc/x",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    with pytest.raises(PathTraversalError):
        parse_unified_diff(text)


def test_absolute_path_in_diff_is_rejected() -> None:
    text = diff(
        "diff --git a/x b//etc/passwd",
        "--- a/x",
        "+++ b//etc/passwd",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    with pytest.raises(PathTraversalError):
        parse_unified_diff(text)


@pytest.mark.parametrize("bad", ["../x", "a/../b", "/abs", "C:/x", "\\win", "a\x00b"])
def test_validate_repo_path_rejects_unsafe(bad: str) -> None:
    with pytest.raises(PathTraversalError):
        validate_repo_path(bad)


def test_validate_repo_path_rejects_empty_and_non_string() -> None:
    with pytest.raises(DiffParseError):
        validate_repo_path("")
    with pytest.raises(DiffParseError):
        validate_repo_path(42)  # type: ignore[arg-type]


def test_validate_repo_path_accepts_safe_relative() -> None:
    assert validate_repo_path("src/a/b.py") == "src/a/b.py"
    assert validate_repo_path("a..b/c") == "a..b/c"


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=3),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("web", ("src/web/**",), "pytest tests/web", deps=("api",), weight=1),
            Target("docs", ("docs/*.md",), "pytest tests/docs", weight=1),
        ]
    )


def test_glob_matching() -> None:
    assert path_matches("src/core/x/y.py", "src/core/**")
    assert path_matches("src/core/x.py", "src/core/**/x.py")
    assert path_matches("src/core/q/x.py", "src/core/**/x.py")
    assert path_matches("docs/a.md", "docs/*.md")
    assert not path_matches("docs/sub/a.md", "docs/*.md")
    assert not path_matches("src/corex/a.py", "src/core/**")


def test_direct_change_propagates_to_dependents() -> None:
    (file,) = parse_unified_diff(diff(
        "diff --git a/src/core/a.py b/src/core/a.py",
        "--- a/src/core/a.py",
        "+++ b/src/core/a.py",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    result = compute_affected([file], make_graph())
    assert result.direct == ("core",)
    assert result.affected == ("api", "core", "web")
    assert result.root_invalidated is False
    assert result.unowned == ()


def test_leaf_change_has_no_dependents() -> None:
    (file,) = parse_unified_diff(diff(
        "diff --git a/src/web/x.ts b/src/web/x.ts",
        "--- a/src/web/x.ts",
        "+++ b/src/web/x.ts",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    result = compute_affected([file], make_graph())
    assert result.direct == ("web",)
    assert result.affected == ("web",)


def test_unowned_path_is_reported() -> None:
    (file,) = parse_unified_diff(diff(
        "diff --git a/README.md b/README.md",
        "--- a/README.md",
        "+++ b/README.md",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    result = compute_affected([file], make_graph())
    assert result.direct == ()
    assert result.affected == ()
    assert result.unowned == ("README.md",)


def test_rename_affects_both_sides() -> None:
    text = diff(
        "diff --git a/src/core/a.py b/src/api/a.py",
        "similarity index 100%",
        "rename from src/core/a.py",
        "rename to src/api/a.py",
    )
    files = parse_unified_diff(text)
    result = compute_affected(files, make_graph())
    assert result.direct == ("api", "core")
    assert result.affected == ("api", "core", "web")


def test_root_lockfile_invalidates_all_targets() -> None:
    (file,) = parse_unified_diff(diff(
        "diff --git a/requirements.lock b/requirements.lock",
        "--- a/requirements.lock",
        "+++ b/requirements.lock",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    result = compute_affected([file], make_graph())
    assert result.root_invalidated is True
    assert result.root_paths == ("requirements.lock",)
    assert result.affected == ("api", "core", "docs", "web")


def test_root_config_pattern_is_configurable() -> None:
    (file,) = parse_unified_diff(diff(
        "diff --git a/ci/tool.cfg b/ci/tool.cfg",
        "--- a/ci/tool.cfg",
        "+++ b/ci/tool.cfg",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    assert compute_affected([file], make_graph()).root_invalidated is False
    result = compute_affected([file], make_graph(), RootConfig(("ci/*.cfg",)))
    assert result.root_invalidated is True


def test_empty_diff_affects_nothing() -> None:
    result = compute_affected([], make_graph())
    assert result.affected == ()
    assert result.root_invalidated is False


def test_touched_paths_sorted_and_unique() -> None:
    files = parse_unified_diff(MODIFIED + ADDED + MODIFIED)
    assert touched_paths(files) == ("new.txt", "src/app/main.py")


def test_graph_rejects_bad_definitions() -> None:
    with pytest.raises(AffectedTargetsError):
        TargetGraph([Target("a", ("x/**",), "t"), Target("a", ("y/**",), "t")])
    with pytest.raises(AffectedTargetsError):
        TargetGraph([Target("a", ("x/**",), "t", deps=("zzz",))])
    with pytest.raises(AffectedTargetsError):
        TargetGraph([Target("a", ("x/**",), "t", deps=("b",)), Target("b", ("y/**",), "t", deps=("a",))])
    with pytest.raises(AffectedTargetsError):
        Target("a", ("x/**",), "t", deps=("a",))


def test_target_rejects_invalid_fields() -> None:
    with pytest.raises(AffectedTargetsError):
        Target("a", (), "t")
    with pytest.raises(AffectedTargetsError):
        Target("a", ("x/**",), "  ")
    with pytest.raises(AffectedTargetsError):
        Target("a", ("x/**",), "t", weight=0)
    with pytest.raises(PathTraversalError):
        Target("a", ("../x",), "t")


def test_glob_rejects_traversal_and_empty() -> None:
    with pytest.raises(PathTraversalError):
        Target("a", ("../x/**",), "t")
    with pytest.raises(AffectedTargetsError):
        Target("a", ("",), "t")


def test_batches_pack_by_weight_deterministically() -> None:
    graph = make_graph()
    batches = plan_test_batches(graph, ("core", "api", "docs", "web"), max_weight=3)
    assert [(b.targets, b.weight) for b in batches] == [
        (("core",), 3),
        (("api", "docs"), 3),
        (("web",), 1),
    ]
    assert batches[1].commands == ("pytest tests/api", "pytest tests/docs")


def test_batches_empty_and_oversized() -> None:
    graph = make_graph()
    assert plan_test_batches(graph, (), max_weight=5) == []
    with pytest.raises(AffectedTargetsError):
        plan_test_batches(graph, ("core",), max_weight=2)
    with pytest.raises(AffectedTargetsError):
        plan_test_batches(graph, ("web",), max_weight=0)


def test_batches_reject_unknown_target() -> None:
    with pytest.raises(AffectedTargetsError):
        plan_test_batches(make_graph(), ("nope",), max_weight=3)
