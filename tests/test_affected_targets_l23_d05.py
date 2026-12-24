"""Tests for the diff hunk parser and the affected-target engine."""

from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_d05 import (
    BuildTarget,
    compute_affected,
    glob_match,
    plan_test_batches,
    test_commands as commands_for,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    DiffParseError,
    FileChange,
    Hunk,
    PathTraversalError,
    parse_diff,
    validate_repo_path,
)

MODIFIED_DIFF = """\
diff --git a/src/a.py b/src/a.py
index 111..222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,2 +1,3 @@
 x
-y
+z
+w
"""

ADDED_DIFF = """\
diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+a
+b
"""

DELETED_DIFF = """\
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1 +0,0 @@
-x
"""

RENAMED_DIFF = """\
diff --git a/old.py b/new.py
similarity index 90%
rename from old.py
rename to new.py
--- a/old.py
+++ b/new.py
@@ -1 +1 @@
-a
+b
"""

BINARY_DIFF = """\
diff --git a/img.png b/img.png
index 111..222 100644
Binary files a/img.png and b/img.png differ
"""


def test_parse_empty_diff_returns_nothing() -> None:
    assert parse_diff("") == ()


def test_parse_modified_file_with_exact_hunk() -> None:
    (change,) = parse_diff(MODIFIED_DIFF)
    assert change.status == "modified"
    assert change.path == "src/a.py"
    assert change.old_path == "src/a.py"
    assert change.is_binary is False
    assert change.hunks == (Hunk(old_start=1, old_count=2, new_start=1, new_count=3),)


def test_parse_added_file() -> None:
    (change,) = parse_diff(ADDED_DIFF)
    assert change.status == "added"
    assert change.path == "new.py"
    assert change.old_path is None
    assert change.hunks == (Hunk(old_start=0, old_count=0, new_start=1, new_count=2),)


def test_parse_deleted_file_defaults_counts_to_one() -> None:
    (change,) = parse_diff(DELETED_DIFF)
    assert change.status == "deleted"
    assert change.path == "old.py"
    assert change.old_path == "old.py"
    assert change.hunks == (Hunk(old_start=1, old_count=1, new_start=0, new_count=0),)


def test_parse_rename_reports_both_paths() -> None:
    (change,) = parse_diff(RENAMED_DIFF)
    assert change.status == "renamed"
    assert change.path == "new.py"
    assert change.old_path == "old.py"


def test_parse_binary_file_has_no_hunks() -> None:
    (change,) = parse_diff(BINARY_DIFF)
    assert change.status == "modified"
    assert change.path == "img.png"
    assert change.is_binary is True
    assert change.hunks == ()


def test_parse_results_sorted_by_path() -> None:
    combined = MODIFIED_DIFF + ADDED_DIFF + DELETED_DIFF
    paths = [change.path for change in parse_diff(combined)]
    assert paths == ["new.py", "old.py", "src/a.py"]


def test_hunk_body_lines_resembling_headers_are_not_file_headers() -> None:
    diff = """\
diff --git a/x.txt b/x.txt
--- a/x.txt
+++ b/x.txt
@@ -1 +1 @@
--- a/fake
+++ b/fake
"""
    changes = parse_diff(diff)
    assert [change.path for change in changes] == ["x.txt"]
    assert changes[0].hunks == (Hunk(1, 1, 1, 1),)


def test_malformed_hunk_header_raises() -> None:
    diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ bogus @@\n"
    with pytest.raises(DiffParseError):
        parse_diff(diff)


def test_hunk_body_shorter_than_header_raises() -> None:
    diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,1 @@\n a\n"
    with pytest.raises(DiffParseError):
        parse_diff(diff)


def test_traversal_in_header_path_is_rejected() -> None:
    diff = "diff --git a/../x b/../x\n--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(PathTraversalError):
        parse_diff(diff)


def test_absolute_header_path_is_rejected() -> None:
    diff = "--- /etc/passwd\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(PathTraversalError):
        parse_diff(diff)


def test_validate_repo_path_normalises_separators_and_dots() -> None:
    assert validate_repo_path("./a//b/") == "a/b"
    assert validate_repo_path("a\\b\\c.py") == "a/b/c.py"


@pytest.mark.parametrize("bad", ["../x", "a/../../x", "/abs/x", "C:/x", "a/.."])
def test_validate_repo_path_rejects_traversal(bad: str) -> None:
    with pytest.raises(PathTraversalError):
        validate_repo_path(bad)


@pytest.mark.parametrize("bad", ["", "   ", "."])
def test_validate_repo_path_rejects_empty(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_repo_path(bad)


def test_glob_star_stays_within_segment_and_globstar_crosses() -> None:
    assert glob_match("src/*.py", "src/a.py")
    assert not glob_match("src/*.py", "src/sub/a.py")
    assert glob_match("src/**", "src/sub/a.py")
    assert glob_match("requirements*.txt", "requirements-dev.txt")
    assert not glob_match("requirements*.txt", "docs/requirements.txt")


def _targets() -> list[BuildTarget]:
    return [
        BuildTarget("core", ("core/**",), weight=3, test_command="pytest core"),
        BuildTarget("api", ("api/**",), depends_on=("core",), weight=2, test_command="pytest api"),
        BuildTarget("web", ("web/**",), depends_on=("api",), weight=5, test_command="pytest web"),
        BuildTarget("docs", ("docs/*.md",), weight=1),
    ]


def _change(path: str, old_path: str | None = None, status: str = "modified") -> FileChange:
    return FileChange(status, path, old_path if old_path is not None else path)


def test_direct_and_transitive_propagation() -> None:
    report = compute_affected(_targets(), [_change("core/x.py")])
    assert report.direct == ("core",)
    assert report.transitive == ("api", "web")
    assert report.affected == ("api", "core", "web")
    assert report.all_targets is False
    assert report.unowned == ()


def test_leaf_change_does_not_affect_dependencies() -> None:
    report = compute_affected(_targets(), [_change("web/app.py")])
    assert report.direct == ("web",)
    assert report.transitive == ()


def test_unowned_path_is_reported_and_affects_nothing() -> None:
    report = compute_affected(_targets(), [_change("misc/readme.txt")])
    assert report.direct == ()
    assert report.affected == ()
    assert report.unowned == ("misc/readme.txt",)


def test_root_config_change_triggers_all_targets() -> None:
    report = compute_affected(_targets(), [_change("poetry.lock")])
    assert report.all_targets is True
    assert report.root_triggers == ("poetry.lock",)
    assert report.affected == ("api", "core", "docs", "web")


def test_root_pattern_under_github_triggers_all_targets() -> None:
    report = compute_affected(_targets(), [_change(".github/workflows/ci.yml")])
    assert report.all_targets is True


def test_rename_counts_old_and_new_paths() -> None:
    change = FileChange("renamed", "web/new.py", "core/old.py")
    report = compute_affected(_targets(), [change])
    assert report.direct == ("core", "web")
    assert report.transitive == ("api",)


def test_deletion_counts_old_path() -> None:
    change = FileChange("deleted", "api/gone.py", "api/gone.py")
    report = compute_affected(_targets(), [change])
    assert report.direct == ("api",)
    assert report.transitive == ("web",)


def test_traversal_in_change_path_is_rejected() -> None:
    with pytest.raises(PathTraversalError):
        compute_affected(_targets(), [_change("../outside.py")])


def test_empty_changes_affect_nothing() -> None:
    report = compute_affected(_targets(), [])
    assert report.affected == ()
    assert report.all_targets is False


def test_cycle_and_bad_graph_are_rejected() -> None:
    cyclic = [
        BuildTarget("a", ("a/**",), depends_on=("b",)),
        BuildTarget("b", ("b/**",), depends_on=("a",)),
    ]
    with pytest.raises(ValueError, match="cycle"):
        compute_affected(cyclic, [])
    with pytest.raises(ValueError):
        compute_affected([BuildTarget("a", ("a/**",), depends_on=("zz",))], [])
    with pytest.raises(ValueError):
        compute_affected([BuildTarget("a", ("a/**",)), BuildTarget("a", ("b/**",))], [])


def test_build_target_validation() -> None:
    with pytest.raises(ValueError):
        BuildTarget("", ("x/**",))
    with pytest.raises(ValueError):
        BuildTarget("x", ())
    with pytest.raises(ValueError):
        BuildTarget("x", ("x/**",), weight=0)
    with pytest.raises(ValueError):
        BuildTarget("x", ("x/**",), depends_on=("x",))


def test_batches_are_first_fit_decreasing_and_within_limit() -> None:
    names = ["core", "api", "web", "docs"]
    batches = plan_test_batches(_targets(), names, max_weight=5)
    assert batches == (("web",), ("api", "core"), ("docs",))
    for batch in batches:
        assert sum(t.weight for t in _targets() if t.name in batch) <= 5


def test_batches_pack_when_room_allows() -> None:
    batches = plan_test_batches(_targets(), ["core", "docs", "api"], max_weight=6)
    assert batches == (("api", "core", "docs"),)


def test_batches_empty_selection_and_invalid_inputs() -> None:
    assert plan_test_batches(_targets(), [], max_weight=3) == ()
    with pytest.raises(ValueError):
        plan_test_batches(_targets(), ["web"], max_weight=4)
    with pytest.raises(ValueError):
        plan_test_batches(_targets(), ["nope"], max_weight=4)
    with pytest.raises(ValueError):
        plan_test_batches(_targets(), ["core"], max_weight=0)


def test_test_commands_are_sorted_and_distinct() -> None:
    assert commands_for(_targets(), ["web", "core", "docs"]) == ("pytest core", "pytest web")
    assert commands_for(_targets(), ["docs"]) == ()


def test_test_commands_unknown_target_raises() -> None:
    with pytest.raises(ValueError):
        commands_for(_targets(), ["missing"])
