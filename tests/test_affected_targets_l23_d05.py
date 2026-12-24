import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    compute_affected,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileChange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)


WORKSPACE = (
    Target("utils", ("packages/utils/**",), (), "pytest packages/utils", 2),
    Target("core", ("packages/core/**",), ("utils",), "pytest packages/core", 3),
    Target("api", ("apps/api/**",), ("core",), "pytest apps/api", 5),
    Target("web", ("apps/web/**",), ("api",), "pytest apps/web", 1),
    Target("docs", ("docs/**",), (), "pytest docs", 1),
)


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_files(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_with_exact_hunk_range(self) -> None:
        diff = (
            "diff --git a/src/app.py b/src/app.py\n"
            "--- a/src/app.py\n"
            "+++ b/src/app.py\n"
            "@@ -3,2 +4,3 @@\n"
            " keep\n"
            "-old\n"
            "+new\n"
            "+extra\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.kind, MODIFIED)
        self.assertEqual(change.path, "src/app.py")
        self.assertFalse(change.binary)
        self.assertEqual(len(change.hunks), 1)
        self.assertEqual(change.hunks[0].new_range, (4, 3))
        self.assertEqual(change.hunks[0].old_range, (3, 2))

    def test_added_file_from_dev_null(self) -> None:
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
        self.assertEqual(change.kind, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.new_path, "new.py")
        self.assertEqual(change.hunks[0].new_range, (1, 2))

    def test_deleted_file_keeps_old_path(self) -> None:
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
        self.assertEqual(change.kind, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "gone.py")
        self.assertEqual(change.hunks[0].old_range, (1, 2))

    def test_pure_rename_has_both_paths(self) -> None:
        diff = (
            "diff --git a/old.py b/pkg/new.py\n"
            "similarity index 100%\n"
            "rename from old.py\n"
            "rename to pkg/new.py\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.kind, RENAMED)
        self.assertEqual(change.old_path, "old.py")
        self.assertEqual(change.new_path, "pkg/new.py")
        self.assertEqual(change.hunks, [])

    def test_binary_file_is_flagged_without_hunks(self) -> None:
        diff = (
            "diff --git a/logo.png b/logo.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/logo.png and b/logo.png differ\n"
        )
        (change,) = parse_diff(diff)
        self.assertTrue(change.binary)
        self.assertEqual(change.kind, MODIFIED)
        self.assertEqual(change.hunks, [])

    def test_hunk_without_counts_defaults_to_one(self) -> None:
        diff = (
            "diff --git a/f.py b/f.py\n"
            "--- a/f.py\n"
            "+++ b/f.py\n"
            "@@ -5 +5 @@\n"
            "-a\n"
            "+b\n"
        )
        (change,) = parse_diff(diff)
        self.assertEqual(change.hunks[0].old_range, (5, 1))
        self.assertEqual(change.hunks[0].new_range, (5, 1))

    def test_header_lookalike_inside_hunk_is_ignored(self) -> None:
        diff = (
            "diff --git a/real.py b/real.py\n"
            "--- a/real.py\n"
            "+++ b/real.py\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/evil.py\n"
            "+++ b/evil.py\n"
        )
        self.assertEqual([c.path for c in parse_diff(diff)], ["real.py"])

    def test_results_sorted_by_path(self) -> None:
        diff = (
            "diff --git a/z.py b/z.py\n"
            "--- a/z.py\n"
            "+++ b/z.py\n"
            "diff --git a/a.py b/a.py\n"
            "--- a/a.py\n"
            "+++ b/a.py\n"
        )
        self.assertEqual([c.path for c in parse_diff(diff)], ["a.py", "z.py"])

    def test_traversal_path_is_rejected(self) -> None:
        diff = (
            "diff --git a/../evil.py b/../evil.py\n"
            "--- a/../evil.py\n"
            "+++ b/../evil.py\n"
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_absolute_path_is_rejected(self) -> None:
        diff = "--- a/x.py\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_diff(None)  # type: ignore[arg-type]

    def test_malformed_hunk_header_is_rejected(self) -> None:
        diff = "diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n@@ bogus @@\n"
        with self.assertRaises(ValueError):
            parse_diff(diff)


class TestValidateRepoPath(unittest.TestCase):
    def test_normalizes_dot_and_double_slashes(self) -> None:
        self.assertEqual(validate_repo_path("./a//b.py"), "a/b.py")

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            validate_repo_path("   ")

    def test_rejects_windows_drive(self) -> None:
        with self.assertRaises(UnsafePathError):
            validate_repo_path("C:/x.py")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            validate_repo_path(3)  # type: ignore[arg-type]


class TestGlobMatch(unittest.TestCase):
    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))
        self.assertFalse(glob_match("src/*.py", "src/sub/a.py"))

    def test_double_star_matches_any_depth(self) -> None:
        self.assertTrue(glob_match("apps/api/**", "apps/api/x/y.py"))
        self.assertTrue(glob_match("apps/api/**", "apps/api/z.py"))
        self.assertFalse(glob_match("apps/api/**", "apps/apix/z.py"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("**/conftest.py", "conftest.py"))

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            glob_match("  ", "a.py")


class TestComputeAffected(unittest.TestCase):
    def test_leaf_change_affects_only_itself(self) -> None:
        result = compute_affected(WORKSPACE, ["apps/web/index.ts"])
        self.assertEqual(result.direct, ("web",))
        self.assertEqual(result.transitive, ())
        self.assertEqual(result.affected, ("web",))
        self.assertFalse(result.invalidate_all)

    def test_transitive_propagation_to_dependents(self) -> None:
        result = compute_affected(WORKSPACE, ["packages/utils/strings.py"])
        self.assertEqual(result.direct, ("utils",))
        self.assertEqual(result.transitive, ("api", "core", "web"))
        self.assertEqual(result.affected, ("api", "core", "utils", "web"))

    def test_middle_change_does_not_touch_dependencies(self) -> None:
        result = compute_affected(WORKSPACE, ["apps/api/server.py"])
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("web",))

    def test_rename_affects_old_and_new_owners(self) -> None:
        change = FileChange(RENAMED, "docs/a.md", "apps/web/a.md")
        result = compute_affected(WORKSPACE, [change])
        self.assertEqual(result.direct, ("docs", "web"))
        self.assertEqual(result.affected, ("docs", "web"))

    def test_deletion_affects_old_owner(self) -> None:
        change = FileChange(DELETED, "docs/old.md", None)
        result = compute_affected(WORKSPACE, [change])
        self.assertEqual(result.direct, ("docs",))

    def test_unowned_change_affects_nothing(self) -> None:
        result = compute_affected(WORKSPACE, ["README.md"])
        self.assertEqual(result.affected, ())
        self.assertFalse(result.invalidate_all)

    def test_no_changes_affects_nothing(self) -> None:
        self.assertEqual(compute_affected(WORKSPACE, []).affected, ())

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        result = compute_affected(WORKSPACE, ["requirements.lock"])
        self.assertTrue(result.invalidate_all)
        self.assertEqual(result.affected, ("api", "core", "docs", "utils", "web"))

    def test_root_pyproject_invalidates_all_targets(self) -> None:
        result = compute_affected(WORKSPACE, ["docs/a.md", "pyproject.toml"])
        self.assertTrue(result.invalidate_all)
        self.assertEqual(len(result.affected), 5)

    def test_nested_conftest_invalidates_all(self) -> None:
        result = compute_affected(WORKSPACE, ["apps/web/tests/conftest.py"])
        self.assertTrue(result.invalidate_all)

    def test_unsafe_change_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_affected(WORKSPACE, ["../escape.py"])

    def test_unknown_dependency_is_rejected(self) -> None:
        bad = (Target("a", ("a/**",), ("ghost",)),)
        with self.assertRaises(ValueError):
            compute_affected(bad, ["a/x.py"])

    def test_cycle_is_rejected(self) -> None:
        cyclic = (Target("a", ("a/**",), ("b",)), Target("b", ("b/**",), ("a",)))
        with self.assertRaises(ValueError):
            compute_affected(cyclic, ["a/x.py"])

    def test_duplicate_target_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_affected((Target("a"), Target("a")), [])


class TestPlanTestBatches(unittest.TestCase):
    def test_single_batch_holds_all_commands_sorted(self) -> None:
        batches = plan_test_batches(WORKSPACE, ["api", "core"], max_batches=1)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].targets, ("api", "core"))
        self.assertEqual(batches[0].weight, 8)

    def test_weight_balanced_batches(self) -> None:
        batches = plan_test_batches(WORKSPACE, ["api", "core", "utils", "web", "docs"], max_batches=2)
        # Order by (-weight, name): api5, core3, utils2, docs1, web1.
        # api->b0 [5,0]; core->b1 [5,3]; utils->b1 [5,5]; docs->b0 [6,5];
        # web->b1 [6,6].
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0].targets, ("api", "docs"))
        self.assertEqual(batches[1].targets, ("core", "utils", "web"))
        self.assertEqual([b.weight for b in batches], [6, 6])

    def test_batch_count_capped_by_target_count(self) -> None:
        batches = plan_test_batches(WORKSPACE, ["docs"], max_batches=4)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest docs",))

    def test_empty_affected_yields_no_batches(self) -> None:
        self.assertEqual(plan_test_batches(WORKSPACE, [], max_batches=3), ())

    def test_targets_without_command_are_skipped(self) -> None:
        targets = (Target("a", (), (), ""), Target("b", (), (), "pytest b", 1))
        batches = plan_test_batches(targets, ["a", "b"])
        self.assertEqual(batches[0].targets, ("b",))

    def test_invalid_max_batches_is_rejected(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan_test_batches(WORKSPACE, ["docs"], max_batches=bad)

    def test_unknown_affected_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(WORKSPACE, ["nope"])

    def test_zero_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches((Target("a", (), (), "x", 0),), ["a"])


if __name__ == "__main__":
    unittest.main()
