import textwrap
import unittest

from repo_ready.affected_targets_l23_a05 import (
    BuildTarget,
    TargetGraphError,
    compute_affected,
    match_glob,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_a05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    LineRange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)


def diff(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


TARGETS = (
    BuildTarget("core", ("src/core/**",), (), 3, "pytest tests/core"),
    BuildTarget("api", ("src/api/**",), ("core",), 2, "pytest tests/api"),
    BuildTarget("docs", ("docs/*.md",), (), 1, "make docs-check"),
)


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_yields_nothing(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_with_exact_ranges(self) -> None:
        text = diff(
            """
            diff --git a/src/a.py b/src/a.py
            index 1..2 100644
            --- a/src/a.py
            +++ b/src/a.py
            @@ -3,2 +3,3 @@ def f():
            -x
            +y
            +z
            @@ -10 +11 @@
            -q
            +r
            """
        )
        (change,) = parse_diff(text)
        self.assertEqual(change.kind, MODIFIED)
        self.assertEqual(change.path, "src/a.py")
        self.assertEqual(change.old_path, "src/a.py")
        self.assertEqual(change.new_path, "src/a.py")
        self.assertFalse(change.binary)
        self.assertEqual(change.old_ranges, (LineRange(3, 2), LineRange(10, 1)))
        self.assertEqual(change.new_ranges, (LineRange(3, 3), LineRange(11, 1)))

    def test_line_range_end_is_inclusive(self) -> None:
        self.assertEqual(LineRange(3, 2).end, 4)

    def test_added_file(self) -> None:
        text = diff(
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
        (change,) = parse_diff(text)
        self.assertEqual(change.kind, ADDED)
        self.assertEqual(change.path, "new.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.new_ranges, (LineRange(1, 2),))

    def test_deleted_file(self) -> None:
        text = diff(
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
        (change,) = parse_diff(text)
        self.assertEqual(change.kind, DELETED)
        self.assertEqual(change.path, "gone.py")
        self.assertEqual(change.old_path, "gone.py")
        self.assertIsNone(change.new_path)
        self.assertEqual(change.old_ranges, (LineRange(1, 2),))

    def test_pure_rename(self) -> None:
        text = diff(
            """
            diff --git a/old.py b/pkg/new.py
            similarity index 100%
            rename from old.py
            rename to pkg/new.py
            """
        )
        (change,) = parse_diff(text)
        self.assertEqual(change.kind, RENAMED)
        self.assertEqual(change.path, "pkg/new.py")
        self.assertEqual(change.old_path, "old.py")
        self.assertEqual(change.new_path, "pkg/new.py")

    def test_binary_file_is_flagged_without_ranges(self) -> None:
        text = diff(
            """
            diff --git a/logo.png b/logo.png
            index 1..2 100644
            Binary files a/logo.png and b/logo.png differ
            """
        )
        (change,) = parse_diff(text)
        self.assertEqual(change.kind, MODIFIED)
        self.assertTrue(change.binary)
        self.assertEqual(change.old_ranges, ())
        self.assertEqual(change.new_ranges, ())

    def test_results_sorted_by_path(self) -> None:
        text = diff(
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
        self.assertEqual([c.path for c in parse_diff(text)], ["a.py", "z.py"])

    def test_header_lookalike_inside_hunk_is_ignored(self) -> None:
        text = diff(
            """
            diff --git a/r.py b/r.py
            --- a/r.py
            +++ b/r.py
            @@ -1,2 +1,2 @@
            --- a/evil.py
            +++ b/evil.py
            """
        )
        self.assertEqual([c.path for c in parse_diff(text)], ["r.py"])

    def test_traversal_path_is_rejected(self) -> None:
        text = diff(
            """
            diff --git a/../x.py b/../x.py
            --- a/../x.py
            +++ b/../x.py
            """
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(text)

    def test_absolute_path_is_rejected(self) -> None:
        text = diff(
            """
            --- /dev/null
            +++ /etc/passwd
            """
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(text)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_diff(None)  # type: ignore[arg-type]

    def test_file_change_is_frozen(self) -> None:
        change = FileChange(ADDED, "a", None, "a")
        with self.assertRaises(AttributeError):
            change.path = "b"  # type: ignore[misc]


class TestValidateRepoPath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(validate_repo_path("./src\\\\a//b.py"), "src/a/b.py")

    def test_rejects_parent_segments(self) -> None:
        for raw in ("../x", "a/../../x", "a\\..\\x"):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                validate_repo_path(raw)

    def test_rejects_absolute_and_drive_paths(self) -> None:
        for raw in ("/etc/passwd", "C:/x", "C:\\x"):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                validate_repo_path(raw)

    def test_rejects_empty_and_dot_only(self) -> None:
        for raw in ("", "   ", ".", "./"):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                validate_repo_path(raw)

    def test_unsafe_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UnsafePathError, ValueError))
        self.assertTrue(issubclass(DiffParseError, ValueError))


class TestGlob(unittest.TestCase):
    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_glob("docs/*.md", "docs/a.md"))
        self.assertFalse(match_glob("docs/*.md", "docs/x/a.md"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(match_glob("a?.py", "ab.py"))
        self.assertFalse(match_glob("a?.py", "a/.py"))

    def test_double_star_matches_any_depth(self) -> None:
        self.assertTrue(match_glob("src/**", "src/a/b/c.py"))
        self.assertTrue(match_glob("src/**/x.py", "src/x.py"))
        self.assertTrue(match_glob("src/**/x.py", "src/q/r/x.py"))
        self.assertFalse(match_glob("src/**", "srcx/a.py"))

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            match_glob("", "a")


class TestComputeAffected(unittest.TestCase):
    def test_direct_target_from_changed_file(self) -> None:
        plan = compute_affected(TARGETS, ["docs/readme.md"])
        self.assertEqual(plan.direct, ("docs",))
        self.assertEqual(plan.affected, ("docs",))
        self.assertFalse(plan.invalidate_all)

    def test_transitive_propagation_to_dependents(self) -> None:
        plan = compute_affected(TARGETS, ["src/core/x.py"])
        self.assertEqual(plan.direct, ("core",))
        self.assertEqual(plan.affected, ("api", "core"))

    def test_unowned_file_affects_nothing(self) -> None:
        plan = compute_affected(TARGETS, ["README.md"])
        self.assertEqual(plan.direct, ())
        self.assertEqual(plan.affected, ())

    def test_rename_counts_old_and_new_side(self) -> None:
        change = FileChange(RENAMED, "docs/b.md", "src/core/a.py", "docs/b.md")
        plan = compute_affected(TARGETS, [change])
        self.assertEqual(plan.direct, ("core", "docs"))
        self.assertEqual(plan.affected, ("api", "core", "docs"))
        self.assertEqual(plan.changed_paths, ("docs/b.md", "src/core/a.py"))

    def test_deletion_counts_old_side(self) -> None:
        change = FileChange(DELETED, "docs/gone.md", "docs/gone.md", None)
        plan = compute_affected(TARGETS, [change])
        self.assertEqual(plan.direct, ("docs",))
        self.assertEqual(plan.changed_paths, ("docs/gone.md",))

    def test_root_config_invalidates_all_targets(self) -> None:
        plan = compute_affected(TARGETS, ["requirements.lock"])
        self.assertTrue(plan.invalidate_all)
        self.assertEqual(plan.direct, ("api", "core", "docs"))
        self.assertEqual(plan.affected, ("api", "core", "docs"))

    def test_root_config_pattern_can_be_overridden(self) -> None:
        plan = compute_affected(TARGETS, ["requirements.lock"], root_config_patterns=())
        self.assertFalse(plan.invalidate_all)
        self.assertEqual(plan.affected, ())

    def test_unsafe_changed_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_affected(TARGETS, ["../etc/x"])

    def test_empty_changes_yield_empty_plan(self) -> None:
        plan = compute_affected(TARGETS, [])
        self.assertEqual(plan.direct, ())
        self.assertEqual(plan.affected, ())
        self.assertEqual(plan.changed_paths, ())

    def test_cycle_is_rejected(self) -> None:
        cyclic = (
            BuildTarget("a", ("a/**",), ("b",)),
            BuildTarget("b", ("b/**",), ("a",)),
        )
        with self.assertRaisesRegex(TargetGraphError, "cycle"):
            compute_affected(cyclic, ["a/x"])

    def test_unknown_dependency_is_rejected(self) -> None:
        bad = (BuildTarget("a", ("a/**",), ("ghost",)),)
        with self.assertRaisesRegex(TargetGraphError, "ghost"):
            compute_affected(bad, ["a/x"])

    def test_duplicate_name_is_rejected(self) -> None:
        dup = (BuildTarget("a", ("a/**",)), BuildTarget("a", ("b/**",)))
        with self.assertRaisesRegex(TargetGraphError, "duplicate"):
            compute_affected(dup, [])

    def test_zero_weight_is_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            compute_affected((BuildTarget("a", ("a/**",), (), 0),), [])


class TestPlanTestBatches(unittest.TestCase):
    def test_first_fit_decreasing_packing(self) -> None:
        # core(3) fills batch 0 alone; api(2) fits no room with core, so batch 1;
        # docs(1) then fits batch 1 (2+1=3 <= 3).
        batches = plan_test_batches(TARGETS, ["api", "core", "docs"], 3)
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0].targets, ("core",))
        self.assertEqual(batches[0].total_weight, 3)
        self.assertEqual(batches[1].targets, ("api", "docs"))
        self.assertEqual(batches[1].total_weight, 3)
        self.assertEqual(batches[1].commands, ("pytest tests/api", "make docs-check"))

    def test_large_capacity_yields_one_batch(self) -> None:
        (batch,) = plan_test_batches(TARGETS, ["docs", "api", "core"], 10)
        self.assertEqual(batch.index, 0)
        self.assertEqual(batch.targets, ("api", "core", "docs"))
        self.assertEqual(batch.total_weight, 6)

    def test_no_affected_targets_yield_no_batches(self) -> None:
        self.assertEqual(plan_test_batches(TARGETS, [], 3), ())

    def test_capacity_must_be_positive_int(self) -> None:
        for bad in (0, -1, True, 2.5):
            with self.subTest(bad=bad), self.assertRaises(TargetGraphError):
                plan_test_batches(TARGETS, ["docs"], bad)  # type: ignore[arg-type]

    def test_target_heavier_than_capacity_is_rejected(self) -> None:
        with self.assertRaisesRegex(TargetGraphError, "exceeds capacity"):
            plan_test_batches(TARGETS, ["core"], 2)

    def test_unknown_affected_target_is_rejected(self) -> None:
        with self.assertRaisesRegex(TargetGraphError, "unknown"):
            plan_test_batches(TARGETS, ["ghost"], 3)

    def test_packing_is_deterministic(self) -> None:
        first = plan_test_batches(TARGETS, ["docs", "core", "api"], 3)
        second = plan_test_batches(TARGETS, ["api", "docs", "core"], 3)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
