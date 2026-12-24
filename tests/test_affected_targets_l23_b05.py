import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    compute_affected,
    glob_to_regex,
    plan_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    DiffParseError,
    LineRange,
    PathTraversalError,
    parse_diff,
    safe_repo_path,
)


def diff(text: str):
    return parse_diff(textwrap.dedent(text).lstrip("\n"))


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_changes(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_has_exact_ranges(self) -> None:
        (change,) = diff("""
            diff --git a/src/app.py b/src/app.py
            --- a/src/app.py
            +++ b/src/app.py
            @@ -1,2 +1,3 @@
            -old
            +new
            +extra
             keep
        """)
        self.assertEqual(change.path, "src/app.py")
        self.assertEqual(change.kind, "modified")
        self.assertIsNone(change.old_path)
        self.assertFalse(change.binary)
        self.assertEqual(change.old_ranges, (LineRange(1, 2),))
        self.assertEqual(change.new_ranges, (LineRange(1, 3),))

    def test_added_file(self) -> None:
        (change,) = diff("""
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +one
            +two
        """)
        self.assertEqual(change.kind, "added")
        self.assertEqual(change.path, "new.py")
        self.assertEqual(change.new_ranges, (LineRange(1, 2),))
        self.assertEqual(change.old_ranges, (LineRange(0, 0),))

    def test_deleted_file_reports_old_side(self) -> None:
        (change,) = diff("""
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -one
            -two
        """)
        self.assertEqual(change.kind, "deleted")
        self.assertEqual(change.path, "gone.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.old_ranges, (LineRange(1, 2),))
        self.assertEqual(change.new_ranges, (LineRange(0, 0),))

    def test_rename_with_edit_records_old_and_new_path(self) -> None:
        (change,) = diff("""
            diff --git a/old.py b/pkg/new.py
            similarity index 80%
            rename from old.py
            rename to pkg/new.py
            --- a/old.py
            +++ b/pkg/new.py
            @@ -3 +3 @@
            -a
            +b
        """)
        self.assertEqual(change.kind, "renamed")
        self.assertEqual(change.path, "pkg/new.py")
        self.assertEqual(change.old_path, "old.py")
        self.assertEqual(change.old_ranges, (LineRange(3, 1),))
        self.assertEqual(change.new_ranges, (LineRange(3, 1),))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = diff("""
            diff --git a/old.py b/new.py
            similarity index 100%
            rename from old.py
            rename to new.py
        """)
        self.assertEqual(change.kind, "renamed")
        self.assertEqual(change.path, "new.py")
        self.assertEqual(change.old_path, "old.py")
        self.assertEqual(change.new_ranges, ())

    def test_binary_modification_uses_git_header_paths(self) -> None:
        (change,) = diff("""
            diff --git a/assets/logo.png b/assets/logo.png
            index 1111111..2222222 100644
            Binary files a/assets/logo.png and b/assets/logo.png differ
        """)
        self.assertTrue(change.binary)
        self.assertEqual(change.kind, "modified")
        self.assertEqual(change.path, "assets/logo.png")
        self.assertEqual(change.new_ranges, ())

    def test_deleted_binary_file(self) -> None:
        (change,) = diff("""
            diff --git a/image.png b/image.png
            deleted file mode 100644
            Binary files a/image.png and /dev/null differ
        """)
        self.assertTrue(change.binary)
        self.assertEqual(change.kind, "deleted")
        self.assertEqual(change.path, "image.png")

    def test_results_are_sorted_by_path(self) -> None:
        changes = diff("""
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
        """)
        self.assertEqual([change.path for change in changes], ["a.py", "z.py"])

    def test_hunk_body_lookalikes_are_not_headers(self) -> None:
        (change,) = diff("""
            diff --git a/real.py b/real.py
            --- a/real.py
            +++ b/real.py
            @@ -1 +1 @@
            --- a/evil.py
            +++ b/evil.py
        """)
        self.assertEqual(change.path, "real.py")

    def test_malformed_hunk_header_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            diff("""
                diff --git a/f.py b/f.py
                --- a/f.py
                +++ b/f.py
                @@ bogus @@
            """)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff(None)  # type: ignore[arg-type]

    def test_traversal_in_header_is_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            diff("""
                diff --git a/safe.py b/safe.py
                --- a/safe.py
                +++ b/../escape.py
                @@ -1 +1 @@
                -a
                +b
            """)

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            diff("""
                --- /dev/null
                +++ /etc/passwd
                @@ -0,0 +1 @@
                +x
            """)

    def test_line_range_end(self) -> None:
        self.assertEqual(LineRange(1, 3).end, 3)
        self.assertEqual(LineRange(5, 0).end, 4)


class TestSafeRepoPath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(safe_repo_path("./pkg//mod.py"), "pkg/mod.py")
        self.assertEqual(safe_repo_path("pkg\\mod.py"), "pkg/mod.py")

    def test_rejects_traversal_and_absolute_paths(self) -> None:
        for raw in ("../x", "a/../../x", "/etc/passwd", "C:/x", "\\\\host\\share"):
            with self.subTest(raw=raw), self.assertRaises(PathTraversalError):
                safe_repo_path(raw)

    def test_rejects_empty_paths(self) -> None:
        for raw in ("", "   ", "./"):
            with self.subTest(raw=raw), self.assertRaises(PathTraversalError):
                safe_repo_path(raw)


TARGETS = (
    Target("core", ("core/**",), (), 3),
    Target("api", ("api/**",), ("core",), 2),
    Target("web", ("web/*.ts",), ("api",), 2),
    Target("docs", ("docs/*.md",), (), 1),
)


class TestGlobMatching(unittest.TestCase):
    def test_single_star_stays_in_one_segment(self) -> None:
        regex = glob_to_regex("web/*.ts")
        self.assertTrue(regex.match("web/a.ts"))
        self.assertFalse(regex.match("web/x/a.ts"))

    def test_double_star_crosses_segments(self) -> None:
        regex = glob_to_regex("**/*.py")
        self.assertTrue(regex.match("a.py"))
        self.assertTrue(regex.match("x/y/a.py"))
        self.assertFalse(regex.match("a.pyc"))

    def test_question_mark_matches_one_character(self) -> None:
        regex = glob_to_regex("a?c")
        self.assertTrue(regex.match("abc"))
        self.assertFalse(regex.match("ac"))

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            glob_to_regex("  ")


class TestComputeAffected(unittest.TestCase):
    def test_leaf_change_is_direct_and_propagates_to_dependents(self) -> None:
        report = compute_affected(TARGETS, ["core/a.py"])
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.affected, ("api", "core", "web"))
        self.assertFalse(report.invalidated_all)

    def test_top_target_change_does_not_reach_dependencies(self) -> None:
        report = compute_affected(TARGETS, ["web/app.ts"])
        self.assertEqual(report.direct, ("web",))
        self.assertEqual(report.affected, ("web",))

    def test_unowned_change_affects_nothing(self) -> None:
        report = compute_affected(TARGETS, ["README.md"])
        self.assertEqual(report.direct, ())
        self.assertEqual(report.affected, ())

    def test_global_lockfile_invalidates_all_targets(self) -> None:
        report = compute_affected(TARGETS, ["requirements.lock"])
        self.assertTrue(report.invalidated_all)
        self.assertEqual(report.affected, ("api", "core", "docs", "web"))

    def test_root_config_invalidates_all_targets(self) -> None:
        report = compute_affected(TARGETS, ["docs/x.md", "pyproject.toml"])
        self.assertTrue(report.invalidated_all)
        self.assertEqual(report.direct, ("api", "core", "docs", "web"))

    def test_accepts_parsed_file_changes(self) -> None:
        changes = diff("""
            diff --git a/docs/a.md b/docs/a.md
            --- a/docs/a.md
            +++ b/docs/a.md
            @@ -1 +1 @@
            -a
            +b
        """)
        report = compute_affected(TARGETS, changes)
        self.assertEqual(report.affected, ("docs",))

    def test_traversal_in_changed_paths_is_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            compute_affected(TARGETS, ["../core/a.py"])

    def test_duplicate_target_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_affected([Target("a"), Target("a")], [])

    def test_unknown_dependency_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_affected([Target("a", deps=("ghost",))], [])

    def test_invalid_weight_is_rejected(self) -> None:
        for weight in (0, True):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                compute_affected([Target("a", weight=weight)], [])


class TestPlanBatches(unittest.TestCase):
    def test_heavy_targets_are_packed_first_within_capacity(self) -> None:
        # core(3) opens batch 1; api(2) cannot fit, so it opens batch 2;
        # web(2) fits beside api (2+2=4); docs(1) fits beside core (3+1=4).
        batches = plan_batches(TARGETS, ["api", "core", "docs", "web"], 4)
        self.assertEqual(batches, (("core", "docs"), ("api", "web")))

    def test_each_target_alone_when_capacity_is_one(self) -> None:
        batches = plan_batches(TARGETS, ["core", "api"], 1)
        self.assertEqual(batches, (("core",), ("api",)))

    def test_oversized_target_gets_its_own_batch(self) -> None:
        batches = plan_batches(TARGETS, ["core", "docs"], 2)
        self.assertEqual(batches, (("core",), ("docs",)))

    def test_nothing_affected_yields_no_batches(self) -> None:
        self.assertEqual(plan_batches(TARGETS, [], 5), ())

    def test_invalid_capacity_is_rejected(self) -> None:
        for capacity in (0, -1, True):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                plan_batches(TARGETS, ["core"], capacity)

    def test_unknown_affected_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_batches(TARGETS, ["ghost"], 2)


if __name__ == "__main__":
    unittest.main()
