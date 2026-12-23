"""Tests for the diff hunk parser and the affected-target engine."""

from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_a05 import (
    BuildTarget,
    compute_impact,
    glob_match,
)
from repo_ready.diff_hunk_parser_l23_a05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileChange,
    PathTraversalError,
    parse_unified_diff,
    validate_repo_path,
)

MODIFIED_DIFF = """\
diff --git a/src/a.py b/src/a.py
index 111..222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,3 +1,4 @@
 x
-y
+z
+w
 q
"""

ADDED_DIFF = """\
diff --git a/new.txt b/new.txt
new file mode 100644
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+a
+b
"""

DELETED_DIFF = """\
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-x
"""

RENAMED_DIFF = """\
diff --git a/old/name.py b/new/name.py
similarity index 90%
rename from old/name.py
rename to new/name.py
--- a/old/name.py
+++ b/new/name.py
@@ -1 +1 @@
-a
+b
"""

PURE_RENAME_DIFF = """\
diff --git a/x.txt b/y.txt
similarity index 100%
rename from x.txt
rename to y.txt
"""

BINARY_DIFF = """\
diff --git a/img.png b/img.png
index 1..2 100644
Binary files a/img.png and b/img.png differ
"""


# ---------------------------------------------------------------- parser


def test_modified_file_has_exact_hunk_ranges() -> None:
    (change,) = parse_unified_diff(MODIFIED_DIFF)
    assert change.path == "src/a.py"
    assert change.status == MODIFIED
    assert change.old_path is None
    assert change.binary is False
    (hunk,) = change.hunks
    assert (hunk.old_start, hunk.old_count) == (1, 3)
    assert (hunk.new_start, hunk.new_count) == (1, 4)
    assert hunk.old_range == (1, 3)
    assert hunk.new_range == (1, 4)
    assert change.new_line_ranges == ((1, 4),)
    assert change.old_line_ranges == ((1, 3),)


def test_added_file_has_no_old_range() -> None:
    (change,) = parse_unified_diff(ADDED_DIFF)
    assert change.path == "new.txt"
    assert change.status == ADDED
    assert change.old_path is None
    (hunk,) = change.hunks
    assert hunk.old_range is None
    assert hunk.new_range == (1, 2)
    assert change.old_line_ranges == ()


def test_deleted_file_reports_old_path_and_no_new_range() -> None:
    (change,) = parse_unified_diff(DELETED_DIFF)
    assert change.path == "gone.py"
    assert change.status == DELETED
    assert change.new_line_ranges == ()
    assert change.old_line_ranges == ((1, 1),)


def test_rename_with_edit_reports_new_path_and_old_path() -> None:
    (change,) = parse_unified_diff(RENAMED_DIFF)
    assert change == FileChange(
        path="new/name.py",
        status=RENAMED,
        old_path="old/name.py",
        binary=False,
        hunks=change.hunks,
    )
    assert change.new_line_ranges == ((1, 1),)


def test_pure_rename_has_no_hunks() -> None:
    (change,) = parse_unified_diff(PURE_RENAME_DIFF)
    assert change.status == RENAMED
    assert change.path == "y.txt"
    assert change.old_path == "x.txt"
    assert change.hunks == ()


def test_binary_change_is_flagged_without_hunks() -> None:
    (change,) = parse_unified_diff(BINARY_DIFF)
    assert change.path == "img.png"
    assert change.status == MODIFIED
    assert change.binary is True
    assert change.hunks == ()


def test_pure_insertion_hunk_has_empty_old_side() -> None:
    diff = "--- a/f.txt\n+++ b/f.txt\n@@ -5,0 +6,2 @@\n+a\n+b\n"
    (change,) = parse_unified_diff(diff)
    (hunk,) = change.hunks
    assert hunk.old_range is None
    assert hunk.new_range == (6, 7)


def test_no_newline_marker_is_not_counted_as_a_line() -> None:
    diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n"
    (change,) = parse_unified_diff(diff)
    assert change.hunks[0].old_range == (1, 1)
    assert change.hunks[0].new_range == (1, 1)


def test_multiple_files_keep_their_order() -> None:
    changes = parse_unified_diff(MODIFIED_DIFF + ADDED_DIFF + DELETED_DIFF)
    assert [(c.path, c.status) for c in changes] == [
        ("src/a.py", MODIFIED),
        ("new.txt", ADDED),
        ("gone.py", DELETED),
    ]


def test_empty_diff_gives_no_changes() -> None:
    assert parse_unified_diff("") == ()


def test_non_string_diff_is_rejected() -> None:
    with pytest.raises(TypeError):
        parse_unified_diff(None)  # type: ignore[arg-type]


def test_hunk_before_any_file_header_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")


def test_malformed_hunk_header_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_unified_diff("--- a/f\n+++ b/f\n@@ bogus @@\n")


def test_truncated_hunk_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_unified_diff("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n")


def test_path_traversal_in_header_is_rejected() -> None:
    with pytest.raises(PathTraversalError):
        parse_unified_diff("--- a/../etc/x\n+++ b/../etc/x\n@@ -1 +1 @@\n-a\n+b\n")


def test_path_traversal_in_git_header_is_rejected() -> None:
    with pytest.raises(PathTraversalError):
        parse_unified_diff("diff --git a/../x b/../x\n")


def test_validate_repo_path_normalizes_separators_and_dots() -> None:
    assert validate_repo_path("src\\core\\x.py") == "src/core/x.py"
    assert validate_repo_path("./src//a.py") == "src/a.py"


@pytest.mark.parametrize("bad", ["/etc/passwd", "C:/x.txt", "a/../b", "..", "a\\..\\b"])
def test_validate_repo_path_rejects_unsafe_paths(bad: str) -> None:
    with pytest.raises(PathTraversalError):
        validate_repo_path(bad)


@pytest.mark.parametrize("bad", ["", "   ", "./", "."])
def test_validate_repo_path_rejects_empty_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_repo_path(bad)


# ---------------------------------------------------------------- globs


def test_star_does_not_cross_directories() -> None:
    assert glob_match("src/*.py", "src/a.py") is True
    assert glob_match("src/*.py", "src/x/a.py") is False


def test_double_star_matches_zero_or_more_directories() -> None:
    assert glob_match("src/**", "src/a/b/c.py") is True
    assert glob_match("**/*.md", "b.md") is True
    assert glob_match("**/*.md", "docs/a/b.md") is True
    assert glob_match("**/*.md", "docs/a/b.txt") is False


def test_question_mark_matches_one_character() -> None:
    assert glob_match("a?c", "abc") is True
    assert glob_match("a?c", "abbc") is False


def test_empty_glob_is_rejected() -> None:
    with pytest.raises(ValueError):
        glob_match("", "x")


# ---------------------------------------------------------------- engine

TARGETS = [
    BuildTarget("core", ("src/core/**",), weight=3, test_command="pytest tests/core"),
    BuildTarget(
        "api",
        ("src/api/**",),
        depends_on=("core",),
        weight=2,
        test_command="pytest tests/api",
    ),
    BuildTarget(
        "web",
        ("web/**",),
        depends_on=("api",),
        weight=1,
        test_command="pytest tests/web",
    ),
    BuildTarget("docs", ("docs/*.md",), weight=1),
]

ALL_TESTS = (
    "pytest tests/api",
    "pytest tests/core",
    "pytest tests/web",
)


def _change(path: str, status: str = MODIFIED, old_path: str | None = None) -> FileChange:
    return FileChange(path=path, status=status, old_path=old_path)


def test_direct_change_propagates_to_dependents() -> None:
    report = compute_impact(TARGETS, [_change("src/core/x.py")])
    assert report.direct == ("core",)
    assert report.affected == ("api", "core", "web")
    assert report.root_invalidated is False
    assert report.test_commands == ALL_TESTS


def test_leaf_change_does_not_affect_dependencies() -> None:
    report = compute_impact(TARGETS, [_change("web/app.js")])
    assert report.direct == ("web",)
    assert report.affected == ("web",)
    assert report.test_commands == ("pytest tests/web",)


def test_target_without_test_command_contributes_no_command() -> None:
    report = compute_impact(TARGETS, [_change("docs/readme.md")])
    assert report.affected == ("docs",)
    assert report.test_commands == ()


def test_unowned_file_affects_nothing() -> None:
    report = compute_impact(TARGETS, [_change("README.md")])
    assert report.direct == ()
    assert report.affected == ()
    assert report.batches == ()
    assert report.test_commands == ()


def test_no_changes_gives_empty_report() -> None:
    report = compute_impact(TARGETS, [])
    assert report.changed_files == ()
    assert report.direct == ()
    assert report.affected == ()
    assert report.batches == ()


def test_root_config_change_invalidates_every_target() -> None:
    report = compute_impact(TARGETS, [_change("pyproject.toml")])
    assert report.root_invalidated is True
    assert report.direct == ("api", "core", "docs", "web")
    assert report.affected == ("api", "core", "docs", "web")
    assert report.batches == (("api", "core", "docs", "web"),)
    assert report.test_commands == ALL_TESTS


def test_root_lockfile_change_invalidates_every_target() -> None:
    report = compute_impact(TARGETS, [_change("poetry.lock")])
    assert report.root_invalidated is True
    assert report.affected == ("api", "core", "docs", "web")


def test_nested_config_name_does_not_invalidate_everything() -> None:
    report = compute_impact(TARGETS, [_change("src/pyproject.toml")])
    assert report.root_invalidated is False
    assert report.direct == ()
    assert report.affected == ()


def test_rename_counts_old_and_new_paths() -> None:
    report = compute_impact(
        TARGETS, [_change("lib/new.py", RENAMED, old_path="src/core/old.py")]
    )
    assert report.changed_files == ("lib/new.py", "src/core/old.py")
    assert report.direct == ("core",)
    assert report.affected == ("api", "core", "web")


def test_rename_out_of_root_config_invalidates_everything() -> None:
    report = compute_impact(
        TARGETS, [_change("pyproject.toml", RENAMED, old_path="docs/old.md")]
    )
    assert report.root_invalidated is True
    assert report.direct == ("api", "core", "docs", "web")


def test_deletion_affects_owning_target() -> None:
    report = compute_impact(TARGETS, [_change("docs/gone.md", DELETED)])
    assert report.direct == ("docs",)
    assert report.affected == ("docs",)


def test_batches_are_balanced_by_weight() -> None:
    report = compute_impact(TARGETS, [_change("src/core/x.py")], batch_count=2)
    # core (3) goes alone; api (2) and web (1) share the lighter batch.
    assert report.batches == (("core",), ("api", "web"))


def test_more_batches_than_targets_gives_one_target_per_batch() -> None:
    report = compute_impact(TARGETS, [_change("src/core/x.py")], batch_count=5)
    assert report.batches == (("core",), ("api",), ("web",))


def test_batch_order_is_independent_of_input_order() -> None:
    forward = compute_impact(TARGETS, [_change("src/core/x.py"), _change("web/a.js")])
    backward = compute_impact(
        list(reversed(TARGETS)), [_change("web/a.js"), _change("src/core/x.py")]
    )
    assert forward == backward


def test_invalid_batch_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        compute_impact(TARGETS, [], batch_count=0)


def test_traversal_in_changed_path_is_rejected() -> None:
    with pytest.raises(PathTraversalError):
        compute_impact(TARGETS, [_change("../secret.txt")])
    with pytest.raises(PathTraversalError):
        compute_impact(TARGETS, [_change("/etc/passwd")])


def test_duplicate_target_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        compute_impact([BuildTarget("a", ("a/**",)), BuildTarget("a", ("b/**",))], [])


def test_unknown_dependency_is_rejected() -> None:
    with pytest.raises(ValueError):
        compute_impact([BuildTarget("a", ("a/**",), depends_on=("zzz",))], [])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "globs": ("a/**",)},
        {"name": "a", "globs": ()},
        {"name": "a", "globs": ("",)},
        {"name": "a", "globs": ("a/**",), "weight": 0},
        {"name": "a", "globs": ("a/**",), "weight": True},
        {"name": "a", "globs": ("a/**",), "depends_on": ("a",)},
    ],
)
def test_invalid_build_target_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        BuildTarget(**kwargs)
