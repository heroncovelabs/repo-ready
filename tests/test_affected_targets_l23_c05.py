import unittest

from repo_ready.affected_targets_l23_c05 import (
    ImpactReport,
    TargetSpec,
    compile_glob,
    compute_impact,
    glob_matches,
    plan_batches,
    transitive_dependents,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileChange,
    LineRange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)


def spec(name: str, patterns: tuple[str, ...], deps: tuple[str, ...] = (), weight: int = 1) -> TargetSpec:
    return TargetSpec(name=name, patterns=patterns, dependencies=deps, weight=weight)


TARGETS = (
    spec("utils", ("packages/utils/**",), weight=2),
    spec("core", ("packages/core/**",), ("utils",), weight=3),
    spec("api", ("apps/api/**",), ("core",), weight=5),
    spec("web", ("apps/web/**",), ("api",), weight=4),
    spec("docs", ("docs/**",), weight=1),
)


def change(path: str, kind: str = MODIFIED, old_path: str | None = None) -> FileChange:
    return FileChange(kind=kind, path=path, old_path=old_path)


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_changes(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_has_exact_ranges(self) -> None:
        diff = (
            "diff --git a/src/app.py b/src/app.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/src/app.py\n"
            "+++ b/src/app.py\n"
            "@@ -10,3 +10,4 @@\n"
            " keep\n"
            "-old\n"
            "+new\n"
            "+extra\n"
        )
        (result,) = parse_diff(diff)
        self.assertEqual(result.kind, MODIFIED)
        self.assertEqual(result.path, "src/app.py")
        self.assertIsNone(result.old_path)
        self.assertFalse(result.binary)
        self.assertEqual(result.old_ranges, (LineRange(10, 3),))
        self.assertEqual(result.new_ranges, (LineRange(10, 4),))
        self.assertEqual(result.new_ranges[0].end, 13)

    def test_new_file_is_added(self) -> None:
        diff = (
            "diff --git a/new.py b/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+a\n"
            "+b\n"
        )
        (result,) = parse_diff(diff)
        self.assertEqual(result.kind, ADDED)
        self.assertEqual(result.path, "new.py")
        self.assertEqual(result.new_ranges, (LineRange(1, 2),))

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
        (result,) = parse_diff(diff)
        self.assertEqual(result.kind, DELETED)
        self.assertEqual(result.path, "gone.py")
        self.assertEqual(result.old_ranges, (LineRange(1, 2),))
        self.assertEqual(result.new_ranges, (LineRange(0, 0),))

    def test_rename_reports_destination_and_source(self) -> None:
        diff = (
            "diff --git a/old.py b/pkg/new.py\n"
            "similarity index 80%\n"
            "rename from old.py\n"
            "rename to pkg/new.py\n"
            "--- a/old.py\n"
            "+++ b/pkg/new.py\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (result,) = parse_diff(diff)
        self.assertEqual(result.kind, RENAMED)
        self.assertEqual(result.path, "pkg/new.py")
        self.assertEqual(result.old_path, "old.py")

    def test_pure_rename_without_hunks(self) -> None:
        diff = (
            "diff --git a/a.txt b/b.txt\n"
            "similarity index 100%\n"
            "rename from a.txt\n"
            "rename to b.txt\n"
        )
        (result,) = parse_diff(diff)
        self.assertEqual(result.kind, RENAMED)
        self.assertEqual(result.path, "b.txt")
        self.assertEqual(result.old_path, "a.txt")
        self.assertEqual(result.new_ranges, ())

    def test_binary_file_is_flagged_without_ranges(self) -> None:
        diff = (
            "diff --git a/logo.png b/logo.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/logo.png and b/logo.png differ\n"
        )
        (result,) = parse_diff(diff)
        self.assertTrue(result.binary)
        self.assertEqual(result.kind, MODIFIED)
        self.assertEqual(result.path, "logo.png")
        self.assertEqual(result.new_ranges, ())

    def test_hunk_without_counts_means_one_line(self) -> None:
        diff = (
            "diff --git a/f.py b/f.py\n"
            "--- a/f.py\n"
            "+++ b/f.py\n"
            "@@ -4 +4 @@\n"
            "-a\n"
            "+b\n"
        )
        (result,) = parse_diff(diff)
        self.assertEqual(result.old_ranges, (LineRange(4, 1),))
        self.assertEqual(result.new_ranges, (LineRange(4, 1),))

    def test_multiple_hunks_are_kept_in_order(self) -> None:
        diff = (
            "diff --git a/f.py b/f.py\n"
            "--- a/f.py\n"
            "+++ b/f.py\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
            "@@ -20,2 +21,2 @@\n"
            " x\n"
            "-y\n"
            "+z\n"
        )
        (result,) = parse_diff(diff)
        self.assertEqual(result.new_ranges, (LineRange(1, 1), LineRange(21, 2)))

    def test_results_are_sorted_by_path(self) -> None:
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
        diff = "diff --git a/../evil.py b/../evil.py\n--- a/../evil.py\n+++ b/../evil.py\n"
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_absolute_path_is_rejected(self) -> None:
        diff = "--- /dev/null\n+++ /etc/passwd\n@@ -0,0 +1 @@\n+x\n"
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_malformed_hunk_header_is_rejected(self) -> None:
        diff = "diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n@@ bogus @@\n"
        with self.assertRaises(ValueError):
            parse_diff(diff)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_diff(None)  # type: ignore[arg-type]

    def test_validate_repo_path_normalises(self) -> None:
        self.assertEqual(validate_repo_path("./a//b/c.py"), "a/b/c.py")
        self.assertEqual(validate_repo_path("a\\b.py"), "a/b.py")

    def test_validate_repo_path_rejects_empty_and_unsafe(self) -> None:
        for raw in ("", "/abs", "C:/x", "a/../b", ".."):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                validate_repo_path(raw)


class TestGlob(unittest.TestCase):
    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(glob_matches("docs/*.md", "docs/a.md"))
        self.assertFalse(glob_matches("docs/*.md", "docs/sub/a.md"))

    def test_double_star_crosses_segments(self) -> None:
        self.assertTrue(glob_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(glob_matches("**/x.py", "x.py"))
        self.assertTrue(glob_matches("**/x.py", "a/b/x.py"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(glob_matches("a?.py", "ab.py"))
        self.assertFalse(glob_matches("a?.py", "abc.py"))

    def test_prefix_lookalike_does_not_match(self) -> None:
        self.assertFalse(glob_matches("docs/**", "docs-old/a.md"))

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compile_glob("")


class TestTransitive(unittest.TestCase):
    def test_leaf_seed_affects_only_itself(self) -> None:
        self.assertEqual(transitive_dependents(TARGETS, ["web"]), ("web",))

    def test_base_seed_propagates_to_all_dependents(self) -> None:
        self.assertEqual(
            transitive_dependents(TARGETS, ["utils"]),
            ("api", "core", "utils", "web"),
        )

    def test_unknown_seed_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            transitive_dependents(TARGETS, ["ghost"])

    def test_duplicate_target_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            transitive_dependents((spec("a", ("a/**",)), spec("a", ("b/**",))), ["a"])

    def test_unknown_dependency_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            transitive_dependents((spec("a", ("a/**",), ("ghost",)),), ["a"])


class TestBatching(unittest.TestCase):
    def test_single_batch_holds_all_sorted(self) -> None:
        self.assertEqual(
            plan_batches(TARGETS, ["web", "docs", "utils"], 1),
            (("docs", "utils", "web"),),
        )

    def test_weight_balanced_split(self) -> None:
        # weights: api=5, web=4, core=3, utils=2, docs=1; heaviest first into
        # the lightest batch: api->b0 (5), web->b1 (4), core->b1 (7),
        # utils->b0 (7), docs->b0 (tie at 7, lowest index) -> loads 8 and 7.
        self.assertEqual(
            plan_batches(TARGETS, ["api", "web", "core", "utils", "docs"], 2),
            (("api", "docs", "utils"), ("core", "web")),
        )

    def test_empty_names_give_no_batches(self) -> None:
        self.assertEqual(plan_batches(TARGETS, [], 3), ())

    def test_more_batches_than_targets_drops_empty_ones(self) -> None:
        self.assertEqual(
            plan_batches(TARGETS, ["docs"], 4),
            (("docs",),),
        )

    def test_invalid_batch_count_is_rejected(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan_batches(TARGETS, ["docs"], bad)  # type: ignore[arg-type]

    def test_invalid_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_batches((spec("a", ("a/**",), weight=0),), ["a"], 1)


class TestComputeImpact(unittest.TestCase):
    def test_direct_and_transitive_for_base_change(self) -> None:
        report = compute_impact(TARGETS, [change("packages/utils/x.py")])
        self.assertIsInstance(report, ImpactReport)
        self.assertEqual(report.direct, ("utils",))
        self.assertEqual(report.transitive, ("api", "core", "utils", "web"))
        self.assertFalse(report.all_targets)

    def test_middle_change_does_not_touch_dependencies(self) -> None:
        report = compute_impact(TARGETS, [change("apps/api/server.py")])
        self.assertEqual(report.direct, ("api",))
        self.assertEqual(report.transitive, ("api", "web"))

    def test_no_changes_affect_nothing(self) -> None:
        report = compute_impact(TARGETS, [])
        self.assertEqual(report.direct, ())
        self.assertEqual(report.transitive, ())
        self.assertEqual(report.batches, ())
        self.assertFalse(report.all_targets)

    def test_unowned_file_affects_nothing(self) -> None:
        report = compute_impact(TARGETS, [change("README.md")])
        self.assertEqual(report.direct, ())
        self.assertFalse(report.all_targets)

    def test_root_config_triggers_all_targets(self) -> None:
        for path in ("requirements.lock", "pyproject.toml", "requirements-dev.txt"):
            with self.subTest(path=path):
                report = compute_impact(TARGETS, [change(path)])
                self.assertTrue(report.all_targets)
                self.assertEqual(report.direct, ("api", "core", "docs", "utils", "web"))
                self.assertEqual(report.transitive, report.direct)

    def test_rename_source_of_root_config_triggers_all(self) -> None:
        renamed = change("tox.ini.bak", RENAMED, old_path="setup.cfg")
        report = compute_impact(TARGETS, [renamed])
        self.assertTrue(report.all_targets)

    def test_deleted_file_still_counts_for_its_owner(self) -> None:
        deleted = change("docs/old.md", DELETED)
        report = compute_impact(TARGETS, [deleted])
        self.assertEqual(report.direct, ("docs",))

    def test_rename_counts_both_source_and_destination(self) -> None:
        renamed = change("apps/web/new.ts", RENAMED, old_path="docs/old.md")
        report = compute_impact(TARGETS, [renamed])
        self.assertEqual(report.direct, ("docs", "web"))
        self.assertEqual(report.transitive, ("docs", "web"))

    def test_batches_are_returned_for_transitive_set(self) -> None:
        report = compute_impact(TARGETS, [change("packages/utils/x.py")], batch_count=2)
        self.assertEqual(report.batches, (("api", "utils"), ("core", "web")))

    def test_unsafe_change_path_raises(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_impact(TARGETS, [change("../secret")])

    def test_unsafe_old_path_raises(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_impact(TARGETS, [change("docs/a.md", RENAMED, old_path="/etc/x")])

    def test_parsed_diff_feeds_impact(self) -> None:
        diff = (
            "diff --git a/apps/api/a.py b/apps/api/a.py\n"
            "--- a/apps/api/a.py\n"
            "+++ b/apps/api/a.py\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        report = compute_impact(TARGETS, parse_diff(diff))
        self.assertEqual(report.direct, ("api",))
        self.assertEqual(report.transitive, ("api", "web"))


if __name__ == "__main__":
    unittest.main()
