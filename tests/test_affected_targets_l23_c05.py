from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_c05 import (
    BuildTarget,
    TargetConfigError,
    compute_affected,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    DiffParseError,
    Hunk,
    LineRange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)

MODIFIED = """diff --git a/src/a.py b/src/a.py
index 111..222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,3 +1,4 @@
 line1
-old2
+new2
+extra
 line3
"""

RENAMED = """diff --git a/old/x.py b/new/x.py
similarity index 90%
rename from old/x.py
rename to new/x.py
--- a/old/x.py
+++ b/new/x.py
@@ -5 +5 @@
-a
+b
"""

DELETED = """diff --git a/gone.txt b/gone.txt
deleted file mode 100644
index e69de29..0000000
--- a/gone.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
"""

ADDED = """diff --git a/new.txt b/new.txt
new file mode 100644
index 0000000..e69de29
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+a
+b
"""

BINARY = """diff --git a/img.png b/img.png
index 1..2 100644
Binary files a/img.png and b/img.png differ
"""


def _one(text: str):
    records = parse_diff(text)
    assert len(records) == 1
    return records[0]


def _diff_for(*paths: str):
    """Build records that touch ``paths`` as modifications, via the parser."""
    chunks = []
    for path in paths:
        chunks.append(
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
    return parse_diff("".join(chunks))


def test_modified_file_has_exact_hunk_and_ranges():
    record = _one(MODIFIED)
    assert record.status == "modified"
    assert record.path == "src/a.py"
    assert record.old_path == "src/a.py"
    assert record.new_path == "src/a.py"
    assert record.is_binary is False
    assert record.hunks == (Hunk(1, 3, 1, 4),)
    assert record.added_lines == (LineRange(2, 3),)
    assert record.removed_lines == (LineRange(2, 2),)


def test_rename_reports_both_sides_and_new_path():
    record = _one(RENAMED)
    assert record.status == "renamed"
    assert record.old_path == "old/x.py"
    assert record.new_path == "new/x.py"
    assert record.path == "new/x.py"
    assert record.touched_paths == ("old/x.py", "new/x.py")
    assert record.added_lines == (LineRange(5, 5),)
    assert record.removed_lines == (LineRange(5, 5),)


def test_deleted_file_has_no_new_side():
    record = _one(DELETED)
    assert record.status == "deleted"
    assert record.old_path == "gone.txt"
    assert record.new_path is None
    assert record.path == "gone.txt"
    assert record.hunks == (Hunk(1, 2, 0, 0),)
    assert record.removed_lines == (LineRange(1, 2),)
    assert record.added_lines == ()


def test_added_file_has_no_old_side():
    record = _one(ADDED)
    assert record.status == "added"
    assert record.old_path is None
    assert record.new_path == "new.txt"
    assert record.added_lines == (LineRange(1, 2),)
    assert record.removed_lines == ()


def test_binary_file_is_flagged_without_hunks():
    record = _one(BINARY)
    assert record.is_binary is True
    assert record.status == "modified"
    assert record.hunks == ()
    assert record.added_lines == ()


def test_empty_diff_gives_no_records():
    assert parse_diff("") == ()


def test_records_are_sorted_by_path():
    records = parse_diff(ADDED + MODIFIED)
    assert [record.path for record in records] == ["new.txt", "src/a.py"]


def test_parent_segment_in_path_is_rejected():
    text = "diff --git a/../evil b/../evil\n--- a/../evil\n+++ b/../evil\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(UnsafePathError):
        parse_diff(text)


def test_absolute_path_is_rejected():
    text = "--- a/x.py\n+++ /abs/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(UnsafePathError):
        parse_diff(text)


def test_validate_repo_path_rejects_unsafe_inputs():
    for bad in ["", "/etc/passwd", "a/../b", "..", "C:/x", "a\\b"]:
        with pytest.raises(UnsafePathError):
            validate_repo_path(bad)


def test_validate_repo_path_normalises_dot_segments():
    assert validate_repo_path("./src//a.py") == "src/a.py"


def test_truncated_hunk_is_a_parse_error():
    with pytest.raises(DiffParseError):
        parse_diff("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n")


def test_hunk_before_any_file_header_is_a_parse_error():
    with pytest.raises(DiffParseError):
        parse_diff("@@ -1 +1 @@\n-a\n+b\n")


TARGETS = [
    BuildTarget("core", ("src/core/*.py",), (), 3, "pytest tests/core"),
    BuildTarget("api", ("src/api/**",), ("core",), 2, "pytest tests/api"),
    BuildTarget("web", ("web/**",), ("api",), 1, "pytest tests/web"),
    BuildTarget("docs", ("docs/*.md",), (), 1, ""),
]


def test_direct_and_transitive_propagation():
    report = compute_affected(TARGETS, _diff_for("src/core/util.py"))
    assert report.direct == ("core",)
    assert report.transitive == ("api", "web")
    assert report.affected == ("api", "core", "web")
    assert report.invalidated_all is False
    assert report.changed_paths == ("src/core/util.py",)


def test_nested_path_matches_double_star_pattern():
    report = compute_affected(TARGETS, _diff_for("src/api/x/y.py"))
    assert report.direct == ("api",)
    assert report.transitive == ("web",)


def test_rename_across_targets_marks_both_and_dependents_once():
    report = compute_affected(TARGETS, parse_diff(RENAMED.replace("old/x.py", "src/core/old.py").replace("new/x.py", "web/new.py")))
    assert report.direct == ("core", "web")
    assert report.transitive == ("api",)
    assert report.affected == ("api", "core", "web")


def test_deleted_file_still_affects_its_owner():
    report = compute_affected(TARGETS, parse_diff(DELETED.replace("gone.txt", "docs/guide.md")))
    assert report.direct == ("docs",)
    assert report.transitive == ()
    assert report.affected == ("docs",)


def test_root_config_change_invalidates_all_targets():
    report = compute_affected(
        TARGETS, _diff_for("requirements.lock"), global_patterns=("requirements.lock",)
    )
    assert report.invalidated_all is True
    assert report.affected == ("api", "core", "docs", "web")
    assert report.transitive == ()


def test_no_changes_affect_nothing():
    report = compute_affected(TARGETS, ())
    assert report.direct == ()
    assert report.affected == ()
    assert report.invalidated_all is False


def test_glob_matcher_segments_and_wildcards():
    assert glob_match("src/*.py", "src/a.py") is True
    assert glob_match("src/*.py", "src/x/a.py") is False
    assert glob_match("**/*.toml", "a/b/c.toml") is True
    assert glob_match("**/*.toml", "c.toml") is True
    assert glob_match("a/?.txt", "a/b.txt") is True
    assert glob_match("a/?.txt", "a/bb.txt") is False


def test_glob_matcher_rejects_unsafe_path():
    with pytest.raises(UnsafePathError):
        glob_match("src/*.py", "../x.py")


def test_batches_pack_largest_first_within_capacity():
    batches = plan_test_batches(TARGETS, ["core", "api", "web", "docs"], capacity=3)
    assert [batch.index for batch in batches] == [0, 1, 2]
    assert batches[0].targets == ("core",)
    assert batches[0].weight == 3
    assert batches[0].command == "pytest tests/core"
    assert batches[1].targets == ("api", "docs")
    assert batches[1].weight == 3
    assert batches[1].command == "pytest tests/api"
    assert batches[2].targets == ("web",)
    assert batches[2].weight == 1
    assert batches[2].command == "pytest tests/web"


def test_batches_fit_in_one_when_capacity_allows():
    batches = plan_test_batches(TARGETS, ["web", "docs", "api", "core"], capacity=10)
    assert len(batches) == 1
    assert batches[0].targets == ("api", "core", "docs", "web")
    assert batches[0].weight == 7
    assert batches[0].command == "pytest tests/api && pytest tests/core && pytest tests/web"


def test_empty_affected_set_gives_no_batches():
    assert plan_test_batches(TARGETS, [], capacity=3) == ()


def test_duplicate_affected_names_count_once():
    batches = plan_test_batches(TARGETS, ["web", "web"], capacity=1)
    assert len(batches) == 1
    assert batches[0].weight == 1
    assert batches[0].targets == ("web",)


def test_batching_rejects_bad_capacity_and_oversized_target():
    with pytest.raises(TargetConfigError):
        plan_test_batches(TARGETS, ["core"], capacity=0)
    with pytest.raises(TargetConfigError):
        plan_test_batches(TARGETS, ["core"], capacity=2)


def test_batching_rejects_unknown_affected_name():
    with pytest.raises(TargetConfigError):
        plan_test_batches(TARGETS, ["nope"], capacity=3)


def test_duplicate_target_names_are_rejected():
    dup = [BuildTarget("a", ("x/*",)), BuildTarget("a", ("y/*",))]
    with pytest.raises(TargetConfigError):
        compute_affected(dup, ())


def test_unknown_dependency_is_rejected():
    bad = [BuildTarget("a", ("x/*",), ("ghost",))]
    with pytest.raises(TargetConfigError):
        compute_affected(bad, ())


def test_non_positive_weight_is_rejected():
    with pytest.raises(TargetConfigError):
        compute_affected([BuildTarget("a", ("x/*",), (), 0)], ())
