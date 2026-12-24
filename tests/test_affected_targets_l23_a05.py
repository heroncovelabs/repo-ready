import unittest

from repo_ready.affected_targets_l23_a05 import (
    TargetSpec,
    UnsafePathError,
    compute_affected,
    glob_to_regex,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_a05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    parse_diff,
)


MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,3 @@
 keep
-old
+new
 end
"""


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_changes(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_has_exact_ranges(self) -> None:
        (change,) = parse_diff(MODIFY)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/app.py")
        self.assertEqual(change.added_ranges, ((2, 2),))
        self.assertEqual(change.removed_ranges, ((2, 2),))
        self.assertFalse(change.is_binary)

    def test_added_file_has_no_old_path(self) -> None:
        diff = (
            "diff --git a/new.py b/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+a\n"
            "+b\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.new_path, "new.py")
        self.assertEqual(change.added_ranges, ((1, 2),))
        self.assertEqual(change.removed_ranges, ())

    def test_deleted_file_has_no_new_path(self) -> None:
        diff = (
            "diff --git a/gone.py b/gone.py\n"
            "deleted file mode 100644\n"
            "--- a/gone.py\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-a\n"
            "-b\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.old_path, "gone.py")
        self.assertEqual(change.path, "gone.py")
        self.assertEqual(change.removed_ranges, ((1, 2),))

    def test_rename_reports_both_paths(self) -> None:
        diff = (
            "diff --git a/old.py b/pkg/new.py\n"
            "similarity index 100%\n"
            "rename from old.py\n"
            "rename to pkg/new.py\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "old.py")
        self.assertEqual(change.new_path, "pkg/new.py")
        self.assertEqual(change.added_ranges, ())

    def test_binary_file_is_flagged_without_ranges(self) -> None:
        diff = (
            "diff --git a/logo.png b/logo.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/logo.png and b/logo.png differ\n"
        )
        (change,) = parse_diff(diff)
        self.assertTrue(change.is_binary)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.added_ranges, ())

    def test_multiple_hunks_produce_separate_ranges(self) -> None:
        diff = (
            "diff --git a/f.py b/f.py\n"
            "--- a/f.py\n"
            "+++ b/f.py\n"
            "@@ -1,2 +1,4 @@\n"
            " keep\n"
            "+one\n"
            "+two\n"
            " tail\n"
            "@@ -10 +11 @@\n"
            "-x\n"
            "+y\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.added_ranges, ((2, 3), (11, 11)))
        self.assertEqual(change.removed_ranges, ((10, 10),))

    def test_hunk_count_mismatch_is_rejected(self) -> None:
        diff = (
            "diff --git a/f.py b/f.py\n"
            "--- a/f.py\n"
            "+++ b/f.py\n"
            "@@ -1,5 +1,5 @@\n"
            "-a\n"
            "+b\n"
        )
        with self.assertRaises(DiffParseError):
            parse_diff(diff)

    def test_malformed_hunk_header_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff("diff --git a/f.py b/f.py\n@@ bogus @@\n")

    def test_traversal_path_is_rejected(self) -> None:
        diff = (
            "diff --git a/../evil.py b/../evil.py\n"
            "--- a/../evil.py\n"
            "+++ b/../evil.py\n"
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_absolute_path_is_rejected(self) -> None:
        diff = "--- /dev/null\n+++ /etc/passwd\n@@ -0,0 +1 @@\n+x\n"
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_diff(None)  # type: ignore[arg-type]


def change(status: str, old: str | None, new: str | None) -> FileChange:
    return FileChange(status=status, old_path=old, new_path=new)


TARGETS = (
    TargetSpec("core", ("src/core/**",), weight=3, test_command="pytest tests/core"),
    TargetSpec("api", ("src/api/**",), ("core",), weight=2, test_command="pytest tests/api"),
    TargetSpec("web", ("web/**",), ("api",), weight=1, test_command="pytest tests/web"),
    TargetSpec("docs", ("docs/*.md",), weight=1, test_command="make docs-test"),
)


class TestGlobMatching(unittest.TestCase):
    def test_double_star_matches_nested_segments(self) -> None:
        self.assertIsNotNone(glob_to_regex("src/**").match("src/a/b/c.py"))

    def test_single_star_does_not_cross_segments(self) -> None:
        self.assertIsNotNone(glob_to_regex("docs/*.md").match("docs/a.md"))
        self.assertIsNone(glob_to_regex("docs/*.md").match("docs/x/a.md"))

    def test_traversal_glob_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            glob_to_regex("../secret/**")

    def test_empty_glob_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            glob_to_regex("  ")


class TestComputeAffected(unittest.TestCase):
    def test_direct_match_propagates_to_dependents(self) -> None:
        report = compute_affected(TARGETS, [change(MODIFIED, "src/core/x.py", "src/core/x.py")])
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "core", "web"))
        self.assertFalse(report.invalidated_all)

    def test_leaf_change_does_not_affect_dependencies(self) -> None:
        report = compute_affected(TARGETS, [change(MODIFIED, "web/a.ts", "web/a.ts")])
        self.assertEqual(report.direct, ("web",))
        self.assertEqual(report.transitive, ("web",))

    def test_rename_counts_old_and_new_side(self) -> None:
        report = compute_affected(
            TARGETS, [change(RENAMED, "src/core/a.py", "docs/a.md")]
        )
        self.assertEqual(report.direct, ("core", "docs"))
        self.assertEqual(report.transitive, ("api", "core", "docs", "web"))

    def test_deletion_counts_old_side(self) -> None:
        report = compute_affected(TARGETS, [change(DELETED, "web/gone.ts", None)])
        self.assertEqual(report.direct, ("web",))

    def test_unowned_change_affects_nothing(self) -> None:
        report = compute_affected(TARGETS, [change(ADDED, None, "README.md")])
        self.assertEqual(report.direct, ())
        self.assertEqual(report.transitive, ())

    def test_root_config_invalidates_every_target(self) -> None:
        report = compute_affected(TARGETS, [change(MODIFIED, "requirements.lock", "requirements.lock")])
        self.assertTrue(report.invalidated_all)
        self.assertEqual(report.transitive, ("api", "core", "docs", "web"))

    def test_unsafe_change_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_affected(TARGETS, [change(ADDED, None, "../outside.py")])

    def test_unknown_dependency_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_affected([TargetSpec("a", ("a/**",), ("ghost",))], [])


class TestPlanTestBatches(unittest.TestCase):
    def test_batches_are_balanced_by_weight(self) -> None:
        batches = plan_test_batches(TARGETS, ["api", "core", "docs", "web"], 2)
        # core(3) -> batch 0; api(2) -> batch 1; docs(1) -> batch 1 (2 < 3);
        # web(1) ties at 3 and goes to batch 0 by lowest index.
        self.assertEqual(batches[0].targets, ("core", "web"))
        self.assertEqual(batches[0].weight, 4)
        self.assertEqual(batches[1].targets, ("api", "docs"))
        self.assertEqual(batches[1].weight, 3)
        self.assertEqual(
            batches[0].commands, ("pytest tests/core", "pytest tests/web")
        )

    def test_no_affected_targets_gives_no_batches(self) -> None:
        self.assertEqual(plan_test_batches(TARGETS, [], 3), ())

    def test_more_batches_than_targets_drops_empty_ones(self) -> None:
        batches = plan_test_batches(TARGETS, ["core"], 4)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].index, 0)

    def test_invalid_batch_count_is_rejected(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan_test_batches(TARGETS, ["core"], bad)

    def test_unknown_affected_target_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(TARGETS, ["nope"], 1)


if __name__ == "__main__":
    unittest.main()
