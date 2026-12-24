import textwrap
import unittest

from repo_ready.affected_targets_l23_c05 import (
    BuildTarget,
    TestBatch,
    compute_affected,
    glob_to_regex,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    FileChange,
    LineRange,
    UnsafePathError,
    normalize_repo_path,
    parse_diff,
)


def parse(text: str):
    return parse_diff(textwrap.dedent(text).lstrip("\n"))


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_yields_nothing(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_has_exact_hunk_range(self) -> None:
        change = parse(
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
        self.assertEqual(
            change,
            (FileChange("modified", "src/app.py", hunks=(LineRange(10, 13),)),),
        )

    def test_hunk_without_count_is_one_line(self) -> None:
        change = parse(
            """
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -4 +7 @@
            -x
            +y
            """
        )
        self.assertEqual(change[0].hunks, (LineRange(7, 7),))

    def test_multiple_hunks_are_kept_in_order(self) -> None:
        change = parse(
            """
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -1 +1,2 @@
            -a
            +a
            +b
            @@ -20,2 +21,2 @@
             c
            -d
            +e
            """
        )
        self.assertEqual(change[0].hunks, (LineRange(1, 2), LineRange(21, 22)))

    def test_pure_deletion_hunk_adds_no_range(self) -> None:
        change = parse(
            """
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -3,2 +2,0 @@
            -x
            -y
            """
        )
        self.assertEqual(change[0].status, "modified")
        self.assertEqual(change[0].hunks, ())

    def test_added_file(self) -> None:
        change = parse(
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
        self.assertEqual(
            change, (FileChange("added", "new.py", hunks=(LineRange(1, 2),)),)
        )

    def test_deleted_file_reports_old_path(self) -> None:
        change = parse(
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
        self.assertEqual(change, (FileChange("deleted", "gone.py"),))

    def test_pure_rename_has_old_and_new_path(self) -> None:
        change = parse(
            """
            diff --git a/old.py b/pkg/new.py
            similarity index 100%
            rename from old.py
            rename to pkg/new.py
            """
        )
        self.assertEqual(
            change, (FileChange("renamed", "pkg/new.py", old_path="old.py"),)
        )

    def test_rename_with_edit_keeps_hunks(self) -> None:
        change = parse(
            """
            diff --git a/old.py b/new.py
            similarity index 80%
            rename from old.py
            rename to new.py
            --- a/old.py
            +++ b/new.py
            @@ -5 +5,2 @@
            -a
            +b
            +c
            """
        )
        self.assertEqual(
            change,
            (
                FileChange(
                    "renamed",
                    "new.py",
                    old_path="old.py",
                    hunks=(LineRange(5, 6),),
                ),
            ),
        )

    def test_binary_modification_is_flagged_without_hunks(self) -> None:
        change = parse(
            """
            diff --git a/logo.png b/logo.png
            index 1111111..2222222 100644
            Binary files a/logo.png and b/logo.png differ
            """
        )
        self.assertEqual(
            change, (FileChange("modified", "logo.png", binary=True),)
        )

    def test_binary_addition_keeps_added_status(self) -> None:
        change = parse(
            """
            diff --git a/img.png b/img.png
            new file mode 100644
            Binary files /dev/null and b/img.png differ
            """
        )
        self.assertEqual(change, (FileChange("added", "img.png", binary=True),))

    def test_binary_deletion_reports_old_path(self) -> None:
        change = parse(
            """
            diff --git a/img.png b/img.png
            deleted file mode 100644
            Binary files a/img.png and /dev/null differ
            """
        )
        self.assertEqual(change, (FileChange("deleted", "img.png", binary=True),))

    def test_mode_only_change_has_no_hunks(self) -> None:
        change = parse(
            """
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual(change, (FileChange("modified", "run.sh"),))

    def test_output_is_sorted_by_path(self) -> None:
        change = parse(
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
        self.assertEqual([item.path for item in change], ["a.py", "z.py"])

    def test_body_lines_are_not_read_as_headers(self) -> None:
        change = parse(
            """
            diff --git a/real.py b/real.py
            --- a/real.py
            +++ b/real.py
            @@ -1,2 +1,2 @@
            --- a/evil.py
            +++ b/evil.py
            """
        )
        self.assertEqual(
            change, (FileChange("modified", "real.py", hunks=(LineRange(1, 2),)),)
        )

    def test_traversal_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            parse(
                """
                diff --git a/../evil.py b/../evil.py
                --- a/../evil.py
                +++ b/../evil.py
                """
            )

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            parse(
                """
                diff --git a/etc/x b/etc/x
                --- /dev/null
                +++ /etc/passwd
                """
            )

    def test_malformed_hunk_header_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse(
                """
                diff --git a/a.py b/a.py
                --- a/a.py
                +++ b/a.py
                @@ nonsense @@
                """
            )

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_diff(None)  # type: ignore[arg-type]


class TestLineRangeAndPaths(unittest.TestCase):
    def test_range_length_is_inclusive(self) -> None:
        self.assertEqual(LineRange(3, 3).length, 1)
        self.assertEqual(LineRange(3, 5).length, 3)

    def test_range_boundaries_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            LineRange(0, 1)
        with self.assertRaises(ValueError):
            LineRange(5, 4)

    def test_normalize_strips_prefixes_and_dots(self) -> None:
        self.assertEqual(normalize_repo_path("b/./pkg//mod.py"), "pkg/mod.py")

    def test_normalize_rejects_empty_and_unsafe(self) -> None:
        for raw in ("", "  ", "/abs", "C:/x", "a/../b", "../up"):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                normalize_repo_path(raw)


TARGETS = (
    BuildTarget("core", ("core/**",), (), 2),
    BuildTarget("api", ("api/**",), ("core",), 3),
    BuildTarget("web", ("web/**",), ("api",), 1),
    BuildTarget("docs", ("docs/*.md",), (), 1),
)


class TestGlobMatching(unittest.TestCase):
    def test_single_star_stays_in_segment(self) -> None:
        pattern = glob_to_regex("docs/*.md")
        self.assertIsNotNone(pattern.match("docs/a.md"))
        self.assertIsNone(pattern.match("docs/sub/a.md"))

    def test_double_star_crosses_segments(self) -> None:
        pattern = glob_to_regex("core/**")
        self.assertIsNotNone(pattern.match("core/a/b/c.py"))
        self.assertIsNone(pattern.match("corex/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        pattern = glob_to_regex("v?.txt")
        self.assertIsNotNone(pattern.match("v1.txt"))
        self.assertIsNone(pattern.match("v12.txt"))

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            glob_to_regex("")


class TestComputeAffected(unittest.TestCase):
    def test_direct_match_only(self) -> None:
        result = compute_affected(TARGETS, ["web/app.ts"])
        self.assertEqual(result.direct, ("web",))
        self.assertEqual(result.affected, ("web",))
        self.assertFalse(result.root_invalidated)

    def test_change_propagates_to_transitive_dependents(self) -> None:
        result = compute_affected(TARGETS, ["core/lib.py"])
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.affected, ("api", "core", "web"))

    def test_unowned_file_affects_nothing(self) -> None:
        result = compute_affected(TARGETS, ["README.md"])
        self.assertEqual(result.direct, ())
        self.assertEqual(result.affected, ())

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        result = compute_affected(TARGETS, ["requirements.lock"])
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.affected, ("api", "core", "docs", "web"))
        self.assertEqual(result.direct, ("api", "core", "docs", "web"))

    def test_root_config_in_subdirectory_is_not_global(self) -> None:
        result = compute_affected(TARGETS, ["web/pyproject.toml"])
        self.assertFalse(result.root_invalidated)

    def test_rename_touches_old_and_new_path(self) -> None:
        change = FileChange("renamed", "docs/new.md", old_path="core/old.py")
        result = compute_affected(TARGETS, [change])
        self.assertEqual(result.direct, ("core", "docs"))
        self.assertEqual(result.affected, ("api", "core", "docs", "web"))

    def test_deleted_file_still_affects_its_owner(self) -> None:
        result = compute_affected(TARGETS, [FileChange("deleted", "api/gone.py")])
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.affected, ("api", "web"))

    def test_traversal_change_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_affected(TARGETS, ["core/../../etc/x"])

    def test_bad_target_graph_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_affected(
                (BuildTarget("a", ("a/**",), ("ghost",)),), ["a/x"]
            )
        with self.assertRaises(ValueError):
            BuildTarget("", ("a/**",))
        with self.assertRaises(ValueError):
            BuildTarget("b", ())
        with self.assertRaises(ValueError):
            BuildTarget("c", ("c/**",), (), 0)


class TestPlanTestBatches(unittest.TestCase):
    def test_first_fit_decreasing_packs_by_weight(self) -> None:
        batches = plan_test_batches(
            TARGETS, ["core", "api", "web", "docs"], capacity=3
        )
        self.assertEqual(
            batches,
            (
                # api (3) fills batch 0 alone.
                TestBatch(index=0, targets=("api",), weight=3),
                # core (2) opens batch 1; docs (1) fills it to capacity.
                TestBatch(index=1, targets=("core", "docs"), weight=3),
                # web (1) finds no room left in batches 0 and 1.
                TestBatch(index=2, targets=("web",), weight=1),
            ),
        )

    def test_batches_are_deterministic(self) -> None:
        first = plan_test_batches(TARGETS, ["web", "docs"], capacity=10)
        second = plan_test_batches(TARGETS, ["docs", "web"], capacity=10)
        self.assertEqual(first, second)
        self.assertEqual(first[0].targets, ("docs", "web"))
        self.assertEqual(first[0].weight, 2)

    def test_empty_selection_has_no_batches(self) -> None:
        self.assertEqual(plan_test_batches(TARGETS, [], capacity=2), ())

    def test_target_heavier_than_capacity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(TARGETS, ["api"], capacity=2)

    def test_non_positive_capacity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(TARGETS, ["core"], capacity=0)

    def test_unknown_selected_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(TARGETS, ["ghost"], capacity=5)


if __name__ == "__main__":
    unittest.main()
