"""Tests for the diff hunk parser and the affected-target engine."""

from __future__ import annotations

import pytest

from repo_ready.affected_targets_l23_c05 import (
    ImpactReport,
    Target,
    TargetCycleError,
    compute_affected,
    glob_matches,
    glob_to_regex,
    plan_test_batches,
    test_commands as commands_for,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileChange,
    Hunk,
    PathTraversalError,
    parse_unified_diff,
    validate_repo_path,
)

SAMPLE_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111..2222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -10,3 +10,4 @@ def f():
 a
-b
+c
+d
 e
diff --git a/old.txt b/new.txt
similarity index 90%
rename from old.txt
rename to new.txt
--- a/old.txt
+++ b/new.txt
@@ -1 +1 @@
-x
+y
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-one
-two
diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1 @@
+hi
diff --git a/img.png b/img.png
index 3333..4444 100644
Binary files a/img.png and b/img.png differ
"""


def _target(name, sources, depends=(), weight=1, command=""):
    return Target(
        name=name,
        sources=tuple(sources),
        depends_on=tuple(depends),
        weight=weight,
        test_command=command,
    )


def _graph():
    return [
        _target("core", ["src/core/**"], (), 3, "pytest tests/core"),
        _target("api", ["src/api/*.py"], ("core",), 2, "pytest tests/api"),
        _target("web", ["web/**"], ("api",), 5, "npm test"),
        _target("docs", ["docs/**"], (), 1, ""),
    ]


# ---------------------------------------------------------------- diff parser


def test_parse_sample_diff_paths_statuses_and_hunks():
    changes = parse_unified_diff(SAMPLE_DIFF)
    by_path = {change.path: change for change in changes}
    assert [change.path for change in changes] == [
        "gone.py",
        "img.png",
        "new.py",
        "new.txt",
        "src/app.py",
    ]
    assert by_path["src/app.py"].status == MODIFIED
    assert by_path["src/app.py"].hunks == (Hunk(10, 3, 10, 4),)
    assert by_path["new.py"].status == ADDED
    assert by_path["new.py"].hunks == (Hunk(0, 0, 1, 1),)
    assert by_path["gone.py"].status == DELETED
    assert by_path["gone.py"].hunks == (Hunk(1, 2, 0, 0),)


def test_rename_reports_destination_and_source():
    by_path = {change.path: change for change in parse_unified_diff(SAMPLE_DIFF)}
    renamed = by_path["new.txt"]
    assert renamed.status == RENAMED
    assert renamed.old_path == "old.txt"
    assert renamed.hunks == (Hunk(1, 1, 1, 1),)
    assert renamed.touched_paths() == ("new.txt", "old.txt")
    assert "old.txt" not in by_path


def test_binary_file_is_flagged_without_hunks():
    by_path = {change.path: change for change in parse_unified_diff(SAMPLE_DIFF)}
    binary = by_path["img.png"]
    assert binary.status == MODIFIED
    assert binary.binary is True
    assert binary.hunks == ()


def test_hunk_header_without_counts_defaults_to_one():
    text = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -5 +7 @@\n-a\n+b\n"
    (change,) = parse_unified_diff(text)
    assert change.hunks == (Hunk(5, 1, 7, 1),)


def test_removed_line_that_looks_like_header_is_content():
    text = (
        "diff --git a/x.py b/x.py\n"
        "--- a/x.py\n"
        "+++ b/x.py\n"
        "@@ -1,2 +1,1 @@\n"
        "--- not a header\n"
        "-keep\n"
        "+ok\n"
    )
    changes = parse_unified_diff(text)
    assert len(changes) == 1
    assert changes[0].path == "x.py"


def test_empty_diff_yields_no_changes():
    assert parse_unified_diff("") == ()


def test_non_string_diff_is_rejected():
    with pytest.raises(TypeError):
        parse_unified_diff(None)


def test_malformed_hunk_header_is_rejected():
    with pytest.raises(ValueError):
        parse_unified_diff("diff --git a/x b/x\n@@ bogus @@\n")


def test_traversal_in_diff_header_is_rejected():
    text = "diff --git a/../etc/passwd b/../etc/passwd\n"
    with pytest.raises(PathTraversalError):
        parse_unified_diff(text)


def test_absolute_target_in_plus_header_is_rejected():
    text = "diff --git a/x b/x\n--- a/x\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(PathTraversalError):
        parse_unified_diff(text)


def test_validate_repo_path_normalises_and_rejects():
    assert validate_repo_path("./src//a/b.py") == "src/a/b.py"
    assert validate_repo_path("src\\a.py") == "src/a.py"
    with pytest.raises(PathTraversalError):
        validate_repo_path("/abs/path.py")
    with pytest.raises(PathTraversalError):
        validate_repo_path("a/../../b")
    with pytest.raises(ValueError):
        validate_repo_path("   ")
    with pytest.raises(ValueError):
        validate_repo_path("./")


def test_file_change_touched_paths_for_plain_change():
    change = FileChange(path="b.py", status=MODIFIED)
    assert change.touched_paths() == ("b.py",)


# ------------------------------------------------------------- glob matching


def test_glob_star_does_not_cross_segments():
    assert glob_matches("src/*.py", "src/b.py") is True
    assert glob_matches("src/*.py", "src/a/b.py") is False


def test_glob_double_star_crosses_segments_and_allows_zero_dirs():
    assert glob_matches("src/**", "src/a/b.py") is True
    assert glob_matches("a/**/c.py", "a/c.py") is True
    assert glob_matches("a/**/c.py", "a/x/y/c.py") is True


def test_glob_question_mark_matches_one_non_separator_char():
    assert glob_matches("a?c", "abc") is True
    assert glob_matches("a?c", "a/c") is False


def test_glob_to_regex_rejects_traversal_and_absolute_patterns():
    with pytest.raises(PathTraversalError):
        glob_to_regex("../secrets/**")
    with pytest.raises(PathTraversalError):
        glob_to_regex("/etc/*")
    with pytest.raises(ValueError):
        glob_to_regex("")


# --------------------------------------------------------------- impact


def test_direct_and_transitive_propagation():
    report = compute_affected(
        _graph(), [FileChange(path="src/core/util.py", status=MODIFIED)]
    )
    assert isinstance(report, ImpactReport)
    assert report.direct == ("core",)
    assert report.transitive == ("api", "web")
    assert report.affected == ("api", "core", "web")
    assert report.invalidated_all is False
    assert report.root_triggers == ()


def test_unrelated_change_affects_nothing():
    report = compute_affected(
        _graph(), [FileChange(path="misc/notes.txt", status=MODIFIED)]
    )
    assert report.direct == ()
    assert report.transitive == ()
    assert report.affected == ()
    assert report.invalidated_all is False


def test_deleted_file_still_counts_for_its_target():
    report = compute_affected(
        _graph(), [FileChange(path="web/old.js", status=DELETED)]
    )
    assert report.direct == ("web",)
    assert report.affected == ("web",)


def test_rename_counts_source_path_as_well():
    change = FileChange(path="docs/new.md", status=RENAMED, old_path="web/old.md")
    report = compute_affected(_graph(), [change])
    assert report.direct == ("docs", "web")
    assert report.changed_paths == ("docs/new.md", "web/old.md")


def test_root_lockfile_invalidates_every_target():
    report = compute_affected(
        _graph(), [FileChange(path="requirements.lock", status=MODIFIED)]
    )
    assert report.invalidated_all is True
    assert report.affected == ("api", "core", "docs", "web")
    assert report.root_triggers == ("requirements.lock",)


def test_root_config_invalidates_every_target_but_nested_copy_does_not():
    root = compute_affected(
        _graph(), [FileChange(path="pyproject.toml", status=MODIFIED)]
    )
    assert root.invalidated_all is True
    assert len(root.affected) == 4
    nested = compute_affected(
        _graph(), [FileChange(path="tools/pyproject.toml", status=MODIFIED)]
    )
    assert nested.invalidated_all is False
    assert nested.affected == ()


def test_custom_root_patterns_are_respected():
    report = compute_affected(
        _graph(),
        [FileChange(path="ci/matrix.yml", status=MODIFIED)],
        root_patterns=["ci/*.yml"],
    )
    assert report.invalidated_all is True


def test_compute_affected_rejects_traversal_in_changes():
    change = FileChange(path="../outside.py", status=MODIFIED)
    with pytest.raises(PathTraversalError):
        compute_affected(_graph(), [change])


def test_compute_affected_rejects_cyclic_graph():
    cyclic = [_target("a", ["a/**"], ("b",)), _target("b", ["b/**"], ("a",))]
    with pytest.raises(TargetCycleError) as info:
        compute_affected(cyclic, [])
    assert info.value.cycle == ("a", "b", "a")


def test_graph_validation_rejects_bad_targets():
    with pytest.raises(ValueError):
        compute_affected([_target("x", ["x/**"]), _target("x", ["y/**"])], [])
    with pytest.raises(ValueError):
        compute_affected([_target("x", ["x/**"], ("missing",))], [])
    with pytest.raises(ValueError):
        compute_affected([_target("x", ["x/**"], (), 0)], [])
    with pytest.raises(ValueError):
        compute_affected([_target("", ["x/**"])], [])


# --------------------------------------------------------------- batching


def test_batches_are_weight_balanced_and_deterministic():
    names = ["core", "api", "web", "docs"]
    batches = plan_test_batches(_graph(), names, 2)
    assert batches == (("docs", "web"), ("api", "core"))
    assert plan_test_batches(_graph(), list(reversed(names)), 2) == batches


def test_single_batch_holds_everything_sorted():
    batches = plan_test_batches(_graph(), ["web", "core", "api", "docs"], 1)
    assert batches == (("api", "core", "docs", "web"),)


def test_more_batches_than_targets_gives_one_target_each():
    batches = plan_test_batches(_graph(), ["core", "api", "web", "docs"], 10)
    assert batches == (("web",), ("core",), ("api",), ("docs",))


def test_empty_selection_gives_no_batches():
    assert plan_test_batches(_graph(), [], 3) == ()


def test_batching_rejects_bad_counts_and_unknown_names():
    with pytest.raises(ValueError):
        plan_test_batches(_graph(), ["core"], 0)
    with pytest.raises(ValueError):
        plan_test_batches(_graph(), ["core"], True)
    with pytest.raises(ValueError):
        plan_test_batches(_graph(), ["nope"], 2)


def test_test_commands_are_sorted_distinct_and_skip_empty():
    commands = commands_for(_graph(), ["core", "web", "docs", "api"])
    assert commands == ("npm test", "pytest tests/api", "pytest tests/core")


def test_test_commands_reject_unknown_target():
    with pytest.raises(ValueError):
        commands_for(_graph(), ["nope"])
