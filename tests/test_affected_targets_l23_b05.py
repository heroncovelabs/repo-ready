"""Tests for the diff hunk parser and the affected-target engine."""

from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_b05 import (
    BuildTarget,
    PathTraversalError,
    compute_impact,
    glob_to_regex,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    DiffParseError,
    FileChange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)

MODIFIED = """diff --git a/src/app.py b/src/app.py
index 111..222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 a
-b
+c
+d
 e
"""

ADDED = """diff --git a/new.txt b/new.txt
new file mode 100644
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+x
+y
"""

DELETED = """diff --git a/old.txt b/old.txt
deleted file mode 100644
--- a/old.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
"""

RENAMED = """diff --git a/old/name.py b/new/name.py
similarity index 90%
rename from old/name.py
rename to new/name.py
--- a/old/name.py
+++ b/new/name.py
@@ -1 +1 @@
-x
+y
"""

BINARY = """diff --git a/logo.png b/logo.png
index 1..2 100644
Binary files a/logo.png and b/logo.png differ
"""


def _targets() -> list[BuildTarget]:
    return [
        BuildTarget("core", ("core/**",), weight=3, test_command="pytest core"),
        BuildTarget("app", ("app/**",), deps=("core",), weight=2, test_command="pytest app"),
        BuildTarget("docs", ("docs/*.md",), weight=1),
    ]


# ---------- parser ----------


def test_modified_file_hunk_ranges_are_exact() -> None:
    (change,) = parse_diff(MODIFIED)
    assert change.path == "src/app.py"
    assert change.status == "modified"
    assert change.old_path is None
    assert change.binary is False
    (hunk,) = change.hunks
    assert (hunk.old_start, hunk.old_count) == (1, 3)
    assert (hunk.new_start, hunk.new_count) == (1, 4)
    assert hunk.old_range() == (1, 3)
    assert hunk.new_range() == (1, 4)


def test_added_file_has_empty_old_range() -> None:
    (change,) = parse_diff(ADDED)
    assert change.status == "added"
    assert change.path == "new.txt"
    (hunk,) = change.hunks
    assert hunk.old_range() is None
    assert hunk.new_range() == (1, 2)


def test_deleted_file_reports_removed_path() -> None:
    (change,) = parse_diff(DELETED)
    assert change.status == "deleted"
    assert change.path == "old.txt"
    (hunk,) = change.hunks
    assert hunk.old_range() == (1, 2)
    assert hunk.new_range() is None


def test_rename_reports_destination_and_source() -> None:
    (change,) = parse_diff(RENAMED)
    assert change.status == "renamed"
    assert change.path == "new/name.py"
    assert change.old_path == "old/name.py"
    (hunk,) = change.hunks
    assert hunk.old_range() == (1, 1)
    assert hunk.new_range() == (1, 1)


def test_binary_file_has_no_hunks() -> None:
    (change,) = parse_diff(BINARY)
    assert change.binary is True
    assert change.status == "modified"
    assert change.path == "logo.png"
    assert change.hunks == ()


def test_multiple_files_sorted_by_path() -> None:
    changes = parse_diff(MODIFIED + ADDED)
    assert [c.path for c in changes] == ["new.txt", "src/app.py"]


def test_empty_diff_yields_nothing() -> None:
    assert parse_diff("") == ()


def test_non_string_diff_rejected() -> None:
    with pytest.raises(TypeError):
        parse_diff(None)  # type: ignore[arg-type]


def test_truncated_hunk_is_malformed() -> None:
    bad = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a\n"
    with pytest.raises(DiffParseError):
        parse_diff(bad)


def test_hunk_without_file_header_is_malformed() -> None:
    with pytest.raises(DiffParseError):
        parse_diff("@@ -1 +1 @@\n-a\n+b\n")


def test_path_traversal_in_git_header_rejected() -> None:
    bad = "diff --git a/../x.py b/../x.py\n--- a/../x.py\n+++ b/../x.py\n"
    with pytest.raises(UnsafePathError):
        parse_diff(bad)


def test_absolute_path_in_header_rejected() -> None:
    bad = "--- /etc/passwd\n+++ b//etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(UnsafePathError):
        parse_diff(bad)


def test_validate_repo_path_normalises_dot_segments() -> None:
    assert validate_repo_path("./a//b/./c.py") == "a/b/c.py"


@pytest.mark.parametrize("raw", ["", "/abs/x", "C:/x", "a/../b", "..", "\\\\server\\x"])
def test_validate_repo_path_rejects_unsafe(raw: str) -> None:
    with pytest.raises(UnsafePathError):
        validate_repo_path(raw)


def test_file_change_is_value_object() -> None:
    change = FileChange(path="a", status="added")
    assert change.hunks == ()
    assert change.binary is False


# ---------- glob matching ----------


def test_glob_double_star_matches_nested_paths() -> None:
    assert glob_to_regex("core/**").match("core/a/b.py")
    assert not glob_to_regex("core/**").match("corex/a.py")


def test_glob_single_star_does_not_cross_slash() -> None:
    assert glob_to_regex("docs/*.md").match("docs/readme.md")
    assert not glob_to_regex("docs/*.md").match("docs/sub/x.md")


def test_glob_leading_double_star_matches_zero_dirs() -> None:
    assert glob_to_regex("**/*.py").match("a.py")
    assert glob_to_regex("**/*.py").match("x/y/a.py")


def test_empty_glob_rejected() -> None:
    with pytest.raises(ValueError):
        glob_to_regex("")


def test_glob_with_traversal_rejected() -> None:
    with pytest.raises(PathTraversalError):
        glob_to_regex("../secret/**")


# ---------- impact ----------


def test_direct_and_transitive_propagation() -> None:
    report = compute_impact(_targets(), ["core/a.py"])
    assert report.direct == ("core",)
    assert report.affected == ("app", "core")
    assert report.invalidated_all is False


def test_leaf_change_affects_only_itself() -> None:
    report = compute_impact(_targets(), ["docs/readme.md"])
    assert report.direct == ("docs",)
    assert report.affected == ("docs",)


def test_no_matching_file_affects_nothing() -> None:
    report = compute_impact(_targets(), ["docs/sub/x.md", "misc/z.txt"])
    assert report.direct == ()
    assert report.affected == ()


def test_root_config_change_invalidates_all_targets() -> None:
    report = compute_impact(_targets(), ["pyproject.toml"])
    assert report.invalidated_all is True
    assert report.affected == ("app", "core", "docs")
    assert report.direct == ("app", "core", "docs")


def test_root_lockfile_change_invalidates_all() -> None:
    report = compute_impact(_targets(), ["requirements.lock"])
    assert report.invalidated_all is True


def test_custom_global_files_override_defaults() -> None:
    report = compute_impact(_targets(), ["pyproject.toml"], global_files=["tox.ini"])
    assert report.invalidated_all is False
    assert report.affected == ()


def test_rename_touches_old_and_new_locations() -> None:
    change = FileChange(path="app/new.py", status="renamed", old_path="core/old.py")
    report = compute_impact(_targets(), [change])
    assert report.direct == ("app", "core")
    assert report.affected == ("app", "core")


def test_deleted_file_affects_owner() -> None:
    change = FileChange(path="core/x.py", status="deleted")
    report = compute_impact(_targets(), [change])
    assert report.direct == ("core",)
    assert report.affected == ("app", "core")


def test_parsed_diff_feeds_impact() -> None:
    report = compute_impact(_targets(), parse_diff(RENAMED + BINARY))
    assert report.direct == ()
    assert report.affected == ()


@pytest.mark.parametrize("bad", ["../escape.py", "/abs/x.py", "core/../../x"])
def test_traversal_in_changed_files_rejected(bad: str) -> None:
    with pytest.raises(PathTraversalError):
        compute_impact(_targets(), [bad])


def test_empty_inputs_produce_empty_report() -> None:
    report = compute_impact([], [])
    assert report.direct == ()
    assert report.affected == ()
    assert report.invalidated_all is False


def test_unknown_dependency_rejected() -> None:
    targets = [BuildTarget("a", ("a/**",), deps=("ghost",))]
    with pytest.raises(ValueError):
        compute_impact(targets, ["a/x"])


def test_dependency_cycle_rejected() -> None:
    targets = [
        BuildTarget("a", ("a/**",), deps=("b",)),
        BuildTarget("b", ("b/**",), deps=("a",)),
    ]
    with pytest.raises(ValueError, match="cycle"):
        compute_impact(targets, ["a/x"])


def test_duplicate_target_rejected() -> None:
    targets = [BuildTarget("a", ("a/**",)), BuildTarget("a", ("b/**",))]
    with pytest.raises(ValueError):
        compute_impact(targets, [])


def test_non_positive_weight_rejected() -> None:
    with pytest.raises(ValueError):
        compute_impact([BuildTarget("a", ("a/**",), weight=0)], [])


# ---------- batching ----------


def test_batches_pack_by_weight_within_capacity() -> None:
    batches = plan_test_batches(_targets(), {"core", "app", "docs"}, capacity=3)
    assert len(batches) == 2
    assert batches[0].targets == ("core",)
    assert batches[0].weight == 3
    assert batches[0].commands == ("pytest core",)
    assert batches[1].targets == ("app", "docs")
    assert batches[1].weight == 3
    assert batches[1].commands == ("pytest app",)


def test_large_capacity_gives_single_batch() -> None:
    (batch,) = plan_test_batches(_targets(), {"core", "app", "docs"}, capacity=10)
    assert batch.targets == ("app", "core", "docs")
    assert batch.weight == 6
    assert batch.commands == ("pytest app", "pytest core")


def test_oversized_target_gets_own_batch() -> None:
    batches = plan_test_batches(_targets(), {"core"}, capacity=1)
    assert len(batches) == 1
    assert batches[0].targets == ("core",)
    assert batches[0].weight == 3


def test_empty_affected_set_gives_no_batches() -> None:
    assert plan_test_batches(_targets(), set(), capacity=5) == ()


@pytest.mark.parametrize("capacity", [0, -1, True])
def test_invalid_capacity_rejected(capacity: int) -> None:
    with pytest.raises(ValueError):
        plan_test_batches(_targets(), {"core"}, capacity=capacity)


def test_unknown_affected_name_rejected() -> None:
    with pytest.raises(ValueError):
        plan_test_batches(_targets(), {"nope"}, capacity=5)
