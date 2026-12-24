import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraphError,
    compute_affected,
    match_glob,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    DiffParseError,
    FileChange,
    HunkRange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)


def diff(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_changes(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_has_exact_hunk_range(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/src/app.py b/src/app.py
                --- a/src/app.py
                +++ b/src/app.py
                @@ -1,2 +1,3 @@
                 ctx
                -old
                +new
                +extra
                """
            )
        )
        self.assertEqual(
            changes,
            (FileChange("modified", "src/app.py", "src/app.py", False, (HunkRange(1, 3),)),),
        )

    def test_added_file_from_dev_null(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/new.py b/new.py
                new file mode 100644
                --- /dev/null
                +++ b/new.py
                @@ -0,0 +1,2 @@
                +a
                +b
                """
            )
        )
        self.assertEqual(changes, (FileChange("added", "new.py", None, False, (HunkRange(1, 2),)),))

    def test_deleted_file_reports_old_path_and_zero_count_hunk(self) -> None:
        changes = parse_diff(
            diff(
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
        )
        self.assertEqual(changes, (FileChange("deleted", "gone.py", "gone.py", False, (HunkRange(1, 0),)),))

    def test_rename_with_edits_keeps_old_and_new_paths(self) -> None:
        changes = parse_diff(
            diff(
                """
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
            )
        )
        self.assertEqual(changes, (FileChange("renamed", "new.py", "old.py", False, (HunkRange(1, 1),)),))

    def test_pure_rename_has_no_hunks(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/a.py b/pkg/a.py
                similarity index 100%
                rename from a.py
                rename to pkg/a.py
                """
            )
        )
        self.assertEqual(changes, (FileChange("renamed", "pkg/a.py", "a.py", False, ()),))

    def test_binary_file_is_flagged_without_hunks(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/img.png b/img.png
                index 1111111..2222222 100644
                Binary files a/img.png and b/img.png differ
                """
            )
        )
        self.assertEqual(changes, (FileChange("modified", "img.png", "img.png", True, ()),))

    def test_changes_are_sorted_by_path(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/z.py b/z.py
                --- a/z.py
                +++ b/z.py
                diff --git a/a.py b/a.py
                --- a/a.py
                +++ b/a.py
                """
            )
        )
        self.assertEqual([change.path for change in changes], ["a.py", "z.py"])

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff(diff("""
                diff --git a/x.py b/x.py
                --- a/x.py
                +++ b/x.py
                @@ -1,3 +1,3 @@
                 a
                """))

    def test_traversal_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            parse_diff(diff("""
                diff --git a/../x.py b/../x.py
                --- a/../x.py
                +++ b/../x.py
                """))

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            parse_diff(diff("""
                diff --git a/x b/x
                --- a/x
                +++ b//etc/passwd
                """))


class TestValidateRepoPath(unittest.TestCase):
    def test_normalizes_dot_segments_and_backslashes(self) -> None:
        self.assertEqual(validate_repo_path("./pkg//mod\\a.py"), "pkg/mod/a.py")

    def test_rejects_traversal_absolute_and_empty(self) -> None:
        for raw in ("../x", "a/../../x", "/etc/passwd", "C:\\x", "", "  ", "./"):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                validate_repo_path(raw)


class TestGlob(unittest.TestCase):
    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(match_glob("src/*.py", "src/a.py"))
        self.assertFalse(match_glob("src/*.py", "src/x/a.py"))

    def test_double_star_matches_any_depth(self) -> None:
        self.assertTrue(match_glob("src/**/*.py", "src/a.py"))
        self.assertTrue(match_glob("src/**/*.py", "src/x/y/a.py"))
        self.assertFalse(match_glob("src/**/*.py", "lib/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_glob("src/?.py", "src/a.py"))
        self.assertFalse(match_glob("src/?.py", "src/ab.py"))


TARGETS = (
    Target("core", ("core/**",), (), 2, "pytest core"),
    Target("api", ("api/**",), ("core",), 3, "pytest api"),
    Target("web", ("web/**",), ("api",), 1, "pytest web"),
    Target("docs", ("docs/**",), (), 1, ""),
)


def change(path: str, old: str | None = None, kind: str = "modified") -> FileChange:
    return FileChange(kind, path, old if old is not None else path)


class TestComputeAffected(unittest.TestCase):
    def test_direct_change_propagates_to_dependents(self) -> None:
        report = compute_affected(TARGETS, [change("core/a.py")])
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "core", "web"))
        self.assertFalse(report.invalidated_all)

    def test_leaf_change_affects_only_itself(self) -> None:
        report = compute_affected(TARGETS, [change("docs/readme.md")])
        self.assertEqual(report.direct, ("docs",))
        self.assertEqual(report.transitive, ("docs",))
        self.assertEqual(report.commands, ())

    def test_rename_counts_old_and_new_sides(self) -> None:
        report = compute_affected(TARGETS, [change("api/new.py", "core/old.py", "renamed")])
        self.assertEqual(report.direct, ("api", "core"))
        self.assertEqual(report.transitive, ("api", "core", "web"))

    def test_deletion_affects_owning_target(self) -> None:
        report = compute_affected(TARGETS, [change("docs/gone.md", kind="deleted")])
        self.assertEqual(report.direct, ("docs",))

    def test_root_config_change_invalidates_all_targets(self) -> None:
        report = compute_affected(TARGETS, [change("docs/readme.md"), change("app.lock")])
        self.assertTrue(report.invalidated_all)
        self.assertEqual(report.direct, ("api", "core", "docs", "web"))
        self.assertEqual(report.transitive, ("api", "core", "docs", "web"))

    def test_no_changes_affect_nothing(self) -> None:
        report = compute_affected(TARGETS, [])
        self.assertEqual(report.direct, ())
        self.assertEqual(report.batches, ())
        self.assertEqual(report.commands, ())

    def test_batches_pack_by_weight_limit(self) -> None:
        report = compute_affected(TARGETS, [change("core/a.py")], max_batch_weight=3)
        self.assertEqual(report.batches[0].targets, ("api",))
        self.assertEqual(report.batches[0].weight, 3)
        self.assertEqual(report.batches[1].targets, ("core", "web"))
        self.assertEqual(report.batches[1].weight, 3)
        self.assertEqual(report.commands, ("pytest api", "pytest core", "pytest web"))

    def test_single_batch_when_limit_is_large(self) -> None:
        report = compute_affected(TARGETS, [change("core/a.py")])
        self.assertEqual(len(report.batches), 1)
        self.assertEqual(report.batches[0].targets, ("api", "core", "web"))
        self.assertEqual(report.batches[0].weight, 6)

    def test_unsafe_change_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_affected(TARGETS, [change("../x.py")])

    def test_invalid_batch_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_affected(TARGETS, [], max_batch_weight=0)

    def test_dependency_cycle_is_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            compute_affected(
                [Target("a", ("a/**",), ("b",)), Target("b", ("b/**",), ("a",))],
                [],
            )

    def test_unknown_dependency_is_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            compute_affected([Target("a", ("a/**",), ("ghost",))], [])


if __name__ == "__main__":
    unittest.main()
