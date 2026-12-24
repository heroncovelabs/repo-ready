import textwrap

import pytest

from repo_ready.affected_targets_l23_c05 import (
    BuildTarget,
    TargetGraphError,
    compute_impact,
    glob_matches,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    Hunk,
    PathTraversalError,
    parse_diff,
    validate_repo_path,
)


def dedent(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


# ---------------------------------------------------------------- parser


def test_empty_diff_gives_no_changes():
    assert parse_diff("") == ()


def test_modified_file_with_exact_hunk_range():
    diff = dedent(
        """
        diff --git a/src/app.py b/src/app.py
        index 1111111..2222222 100644
        --- a/src/app.py
        +++ b/src/app.py
        @@ -10,3 +10,4 @@ def f():
         keep
        -old
        +new
        +extra
         tail
        """
    )
    (change,) = parse_diff(diff)
    assert change == FileChange(
        path="src/app.py",
        status=MODIFIED,
        hunks=(Hunk(old_start=10, old_count=3, new_start=10, new_count=4),),
    )
    assert change.hunks[0].new_end == 13
    assert change.hunks[0].old_end == 12


def test_added_file_uses_dev_null_old_side():
    diff = dedent(
        """
        diff --git a/new.txt b/new.txt
        new file mode 100644
        --- /dev/null
        +++ b/new.txt
        @@ -0,0 +1,2 @@
        +one
        +two
        """
    )
    (change,) = parse_diff(diff)
    assert change.path == "new.txt"
    assert change.status == ADDED
    assert change.hunks == (Hunk(0, 0, 1, 2),)


def test_deleted_file_reports_old_path():
    diff = dedent(
        """
        diff --git a/gone.py b/gone.py
        deleted file mode 100644
        --- a/gone.py
        +++ /dev/null
        @@ -1,2 +0,0 @@
        -a
        -b
        """
    )
    (change,) = parse_diff(diff)
    assert change.path == "gone.py"
    assert change.status == DELETED
    assert change.hunks == (Hunk(1, 2, 0, 0),)


def test_rename_reports_new_path_and_old_path():
    diff = dedent(
        """
        diff --git a/old/name.py b/new/name.py
        similarity index 90%
        rename from old/name.py
        rename to new/name.py
        --- a/old/name.py
        +++ b/new/name.py
        @@ -1 +1 @@
        -x
        +y
        """
    )
    (change,) = parse_diff(diff)
    assert change.status == RENAMED
    assert change.path == "new/name.py"
    assert change.old_path == "old/name.py"
    assert change.touched_paths == ("old/name.py", "new/name.py")


def test_pure_rename_without_hunks():
    diff = dedent(
        """
        diff --git a/a.txt b/b.txt
        similarity index 100%
        rename from a.txt
        rename to b.txt
        """
    )
    (change,) = parse_diff(diff)
    assert change.status == RENAMED
    assert change.path == "b.txt"
    assert change.hunks == ()


def test_binary_file_is_flagged_without_hunks():
    diff = dedent(
        """
        diff --git a/logo.png b/logo.png
        index 1..2 100644
        Binary files a/logo.png and b/logo.png differ
        """
    )
    (change,) = parse_diff(diff)
    assert change.path == "logo.png"
    assert change.status == MODIFIED
    assert change.is_binary is True
    assert change.hunks == ()


def test_multiple_files_sorted_by_path():
    diff = dedent(
        """
        diff --git a/z.py b/z.py
        --- a/z.py
        +++ b/z.py
        @@ -1 +1 @@
        -a
        +b
        diff --git a/a.py b/a.py
        --- a/a.py
        +++ b/a.py
        @@ -1 +1 @@
        -a
        +b
        """
    )
    assert [c.path for c in parse_diff(diff)] == ["a.py", "z.py"]


def test_header_like_text_inside_hunk_is_body():
    diff = dedent(
        """
        diff --git a/doc.md b/doc.md
        --- a/doc.md
        +++ b/doc.md
        @@ -1,2 +1,2 @@
        --- a/evil.py
        +++ b/evil.py
         ctx
        """
    )
    (change,) = parse_diff(diff)
    assert change.path == "doc.md"


def test_no_newline_marker_does_not_count_as_a_line():
    diff = dedent(
        """
        diff --git a/n.txt b/n.txt
        --- a/n.txt
        +++ b/n.txt
        @@ -1 +1 @@
        -a
        \\ No newline at end of file
        +a
        \\ No newline at end of file
        """
    )
    (change,) = parse_diff(diff)
    assert change.hunks == (Hunk(1, 1, 1, 1),)


def test_truncated_hunk_is_malformed():
    diff = dedent(
        """
        diff --git a/a.py b/a.py
        --- a/a.py
        +++ b/a.py
        @@ -1,3 +1,3 @@
        -a
        """
    )
    with pytest.raises(DiffParseError):
        parse_diff(diff)


def test_hunk_before_file_header_is_malformed():
    with pytest.raises(DiffParseError):
        parse_diff("@@ -1 +1 @@\n-a\n+b\n")


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_diff(None)  # type: ignore[arg-type]


def test_traversal_in_diff_header_is_rejected():
    diff = dedent(
        """
        diff --git a/../secret.py b/../secret.py
        --- a/../secret.py
        +++ b/../secret.py
        @@ -1 +1 @@
        -a
        +b
        """
    )
    with pytest.raises(PathTraversalError):
        parse_diff(diff)


def test_absolute_path_in_diff_is_rejected():
    diff = dedent(
        """
        diff --git a/etc/x b/etc/x
        --- a/etc/x
        +++ /etc/x
        @@ -1 +1 @@
        -a
        +b
        """
    )
    with pytest.raises(PathTraversalError):
        parse_diff(diff)


@pytest.mark.parametrize("raw", ["../x", "a/../../x", "/abs/x", "\\abs\\x", "C:/x"])
def test_validate_repo_path_rejects_unsafe(raw):
    with pytest.raises(PathTraversalError):
        validate_repo_path(raw)


def test_validate_repo_path_normalizes_dot_segments():
    assert validate_repo_path("./src//app.py") == "src/app.py"


def test_validate_repo_path_rejects_empty():
    with pytest.raises(DiffParseError):
        validate_repo_path("")


# ---------------------------------------------------------------- glob


def test_glob_single_star_stays_in_segment():
    assert glob_matches("src/app.py", "src/*.py")
    assert not glob_matches("src/sub/app.py", "src/*.py")


def test_glob_question_mark_matches_one_char():
    assert glob_matches("a1.txt", "a?.txt")
    assert not glob_matches("a12.txt", "a?.txt")


def test_glob_double_star_matches_any_depth():
    assert glob_matches("pkg/x.py", "pkg/**")
    assert glob_matches("pkg/a/b/x.py", "pkg/**/x.py")
    assert glob_matches("pkg/x.py", "pkg/**/x.py")
    assert not glob_matches("other/x.py", "pkg/**/x.py")


def test_glob_rejects_traversal_pattern():
    with pytest.raises(PathTraversalError):
        glob_matches("a", "../*")


def test_glob_rejects_empty_pattern():
    with pytest.raises(ValueError):
        glob_matches("a", "")


# ---------------------------------------------------------------- impact


def target(name, globs, deps=(), weight=1, command=""):
    return BuildTarget(
        name=name,
        globs=tuple(globs),
        depends_on=tuple(deps),
        weight=weight,
        test_command=command,
    )


def modified(path):
    return FileChange(path=path, status=MODIFIED)


GRAPH = [
    target("core", ["core/**"], weight=3, command="pytest core"),
    target("lib", ["lib/**"], deps=["core"], weight=2, command="pytest lib"),
    target("app", ["app/**"], deps=["lib"], weight=1, command="pytest app"),
    target("docs", ["docs/**"], weight=1),
]


def test_direct_target_only_for_owned_file():
    report = compute_impact(GRAPH, [modified("docs/readme.md")])
    assert report.direct_targets == ("docs",)
    assert report.affected_targets == ("docs",)
    assert report.root_invalidated is False
    assert report.unowned_paths == ()


def test_transitive_dependents_are_affected():
    report = compute_impact(GRAPH, [modified("core/x.py")])
    assert report.direct_targets == ("core",)
    assert report.affected_targets == ("app", "core", "lib")


def test_middle_target_affects_only_dependents():
    report = compute_impact(GRAPH, [modified("lib/y.py")])
    assert report.direct_targets == ("lib",)
    assert report.affected_targets == ("app", "lib")


def test_unowned_file_is_reported():
    report = compute_impact(GRAPH, [modified("tools/run.sh")])
    assert report.direct_targets == ()
    assert report.affected_targets == ()
    assert report.unowned_paths == ("tools/run.sh",)


def test_rename_affects_both_old_and_new_owner():
    change = FileChange(
        path="app/new.py", status=RENAMED, old_path="lib/old.py"
    )
    report = compute_impact(GRAPH, [change])
    assert report.changed_paths == ("app/new.py", "lib/old.py")
    assert report.direct_targets == ("app", "lib")
    assert report.affected_targets == ("app", "lib")


def test_deleted_file_affects_owner():
    report = compute_impact(GRAPH, [FileChange(path="core/gone.py", status=DELETED)])
    assert report.direct_targets == ("core",)
    assert report.affected_targets == ("app", "core", "lib")


def test_root_lockfile_invalidates_all_targets():
    report = compute_impact(GRAPH, [modified("poetry.lock")])
    assert report.root_invalidated is True
    assert report.affected_targets == ("app", "core", "docs", "lib")
    assert report.direct_targets == ()
    assert report.unowned_paths == ("poetry.lock",)


def test_root_pyproject_invalidates_all_targets():
    report = compute_impact(GRAPH, [modified("pyproject.toml")])
    assert report.root_invalidated is True
    assert len(report.affected_targets) == 4


def test_nested_pyproject_does_not_invalidate():
    report = compute_impact(GRAPH, [modified("app/pyproject.toml")])
    assert report.root_invalidated is False
    assert report.affected_targets == ("app",)


def test_custom_root_patterns_override_defaults():
    report = compute_impact(GRAPH, [modified("pyproject.toml")], root_patterns=["deploy.yml"])
    assert report.root_invalidated is False


def test_empty_inputs_give_empty_report():
    report = compute_impact([], [])
    assert report.changed_paths == ()
    assert report.affected_targets == ()
    assert report.root_invalidated is False


def test_impact_from_parsed_diff():
    diff = dedent(
        """
        diff --git a/core/x.py b/core/x.py
        --- a/core/x.py
        +++ b/core/x.py
        @@ -1 +1 @@
        -a
        +b
        """
    )
    report = compute_impact(GRAPH, parse_diff(diff))
    assert report.affected_targets == ("app", "core", "lib")


def test_traversal_path_in_change_is_rejected():
    with pytest.raises(PathTraversalError):
        compute_impact(GRAPH, [modified("../outside.py")])


def test_cycle_in_targets_is_rejected():
    cyc = [target("a", ["a/**"], deps=["b"]), target("b", ["b/**"], deps=["a"])]
    with pytest.raises(TargetGraphError):
        compute_impact(cyc, [])


def test_unknown_dependency_is_rejected():
    with pytest.raises(ValueError):
        compute_impact([target("a", ["a/**"], deps=["ghost"])], [])


def test_duplicate_target_names_are_rejected():
    with pytest.raises(ValueError):
        compute_impact([target("a", ["a/**"]), target("a", ["b/**"])], [])


def test_nonpositive_weight_is_rejected():
    with pytest.raises(ValueError):
        compute_impact([target("a", ["a/**"], weight=0)], [])


# ---------------------------------------------------------------- batching


def test_batches_pack_heaviest_first_deterministically():
    targets = [
        target("a", ["a/**"], weight=3, command="pytest a"),
        target("b", ["b/**"], weight=2, command="pytest b"),
        target("c", ["c/**"], weight=1, command="pytest c"),
        target("d", ["d/**"], weight=1, command="pytest d"),
    ]
    batches = plan_test_batches(targets, ["a", "b", "c", "d"], max_batches=2)
    assert len(batches) == 2
    assert batches[0].targets == ("a", "d")
    assert batches[0].weight == 4
    assert batches[0].commands == ("pytest a", "pytest d")
    assert batches[1].targets == ("b", "c")
    assert batches[1].weight == 3
    assert batches[1].index == 1


def test_batches_fewer_targets_than_slots():
    targets = [target("a", ["a/**"], weight=5), target("b", ["b/**"])]
    batches = plan_test_batches(targets, ["b"], max_batches=4)
    assert len(batches) == 1
    assert batches[0].targets == ("b",)
    assert batches[0].weight == 1


def test_batches_empty_affected_gives_no_batches():
    assert plan_test_batches(GRAPH, [], max_batches=3) == ()


def test_batches_reject_bad_max_and_unknown_names():
    with pytest.raises(ValueError):
        plan_test_batches(GRAPH, ["core"], max_batches=0)
    with pytest.raises(ValueError):
        plan_test_batches(GRAPH, ["ghost"], max_batches=2)


def test_batches_duplicate_commands_are_listed_once():
    targets = [
        target("a", ["a/**"], command="pytest shared"),
        target("b", ["b/**"], command="pytest shared"),
    ]
    (batch,) = plan_test_batches(targets, ["a", "b"], max_batches=1)
    assert batch.commands == ("pytest shared",)
    assert batch.weight == 2
