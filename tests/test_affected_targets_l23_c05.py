import unittest

from repo_ready.affected_targets_l23_c05 import (
    Target,
    TargetGraph,
    TestBatch,
    compute_impact,
    match_glob,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    DiffPathError,
    FileChange,
    Hunk,
    parse_unified_diff,
    validate_repo_path,
)

MODIFIED_DIFF = """\
diff --git a/lib/core/util.py b/lib/core/util.py
index 1111111..2222222 100644
--- a/lib/core/util.py
+++ b/lib/core/util.py
@@ -10,4 +10,5 @@ def helper():
 context
-old line
+new line
+another line
 context
 context
@@ -40,2 +41,1 @@
-removed
 kept
"""

ADDED_DIFF = """\
diff --git a/app/new.py b/app/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/app/new.py
@@ -0,0 +1,3 @@
+one
+two
+three
"""

DELETED_DIFF = """\
diff --git a/lib/core/gone.py b/lib/core/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/lib/core/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-first
-second
"""

RENAME_DIFF = """\
diff --git a/lib/core/old_name.py b/app/new_name.py
similarity index 90%
rename from lib/core/old_name.py
rename to app/new_name.py
index 5555555..6666666 100644
--- a/lib/core/old_name.py
+++ b/app/new_name.py
@@ -3 +3 @@
-before
+after
"""

PURE_RENAME_DIFF = """\
diff --git a/docs/a.md b/docs/b.md
similarity index 100%
rename from docs/a.md
rename to docs/b.md
"""

BINARY_DIFF = """\
diff --git a/assets/logo.png b/assets/logo.png
index 7777777..8888888 100644
Binary files a/assets/logo.png and b/assets/logo.png differ
diff --git a/assets/icon.png b/assets/icon.png
new file mode 100644
index 0000000..9999999
GIT binary patch
literal 4
LcmZQzWMT#Y01f~L

literal 0
HcmV?d00001

"""


def _graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("lib/core/**",), test_command="pytest tests/core", weight=3),
            Target("api", ("lib/api/**",), deps=("core",), test_command="pytest tests/api", weight=2),
            Target("app", ("app/**",), deps=("api",), test_command="pytest tests/app", weight=4),
            Target("docs", ("docs/*.md",), test_command="make docs", weight=1),
        ]
    )


def _change(status: str, path: str, old_path: str | None = None) -> FileChange:
    return FileChange(status=status, path=path, old_path=old_path)


class TestDiffParser(unittest.TestCase):
    def test_modified_file_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFIED_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "lib/core/util.py")
        self.assertEqual(change.old_path, "lib/core/util.py")
        self.assertEqual(change.hunks, (Hunk(10, 4, 10, 5), Hunk(40, 2, 41, 1)))
        self.assertEqual(change.added_ranges, ((11, 12),))
        self.assertEqual(change.removed_ranges, ((11, 11), (40, 40)))
        self.assertFalse(change.binary)

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADDED_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "app/new.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.added_ranges, ((1, 3),))
        self.assertEqual(change.removed_ranges, ())
        self.assertEqual(change.paths, ("app/new.py",))

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETED_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "lib/core/gone.py")
        self.assertEqual(change.removed_ranges, ((1, 2),))
        self.assertEqual(change.added_ranges, ())

    def test_rename_with_edits(self) -> None:
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.path, "app/new_name.py")
        self.assertEqual(change.old_path, "lib/core/old_name.py")
        self.assertEqual(change.hunks, (Hunk(3, 1, 3, 1),))
        self.assertEqual(change.paths, ("lib/core/old_name.py", "app/new_name.py"))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.path), ("docs/a.md", "docs/b.md"))
        self.assertEqual(change.hunks, ())

    def test_binary_files(self) -> None:
        modified, added = parse_unified_diff(BINARY_DIFF)
        self.assertEqual((modified.status, modified.path), (MODIFIED, "assets/logo.png"))
        self.assertTrue(modified.binary)
        self.assertEqual((added.status, added.path), (ADDED, "assets/icon.png"))
        self.assertTrue(added.binary)
        self.assertEqual(added.hunks, ())

    def test_multiple_files_in_order(self) -> None:
        changes = parse_unified_diff(MODIFIED_DIFF + ADDED_DIFF + DELETED_DIFF + RENAME_DIFF)
        self.assertEqual(
            [change.status for change in changes], [MODIFIED, ADDED, DELETED, RENAMED]
        )

    def test_hunk_body_header_lookalikes_are_content(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- not a header\n"
            "+++ not a header\n"
            " tail\n"
            "\\ No newline at end of file\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.path, "notes.txt")
        self.assertEqual(change.removed_ranges, ((1, 1),))
        self.assertEqual(change.added_ranges, ((1, 1),))

    def test_quoted_path(self) -> None:
        diff = (
            'diff --git "a/dir/caf\\303\\251.txt" "b/dir/caf\\303\\251.txt"\n'
            '--- "a/dir/caf\\303\\251.txt"\n'
            '+++ "b/dir/caf\\303\\251.txt"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.path, "dir/caf\u00e9.txt")

    def test_truncated_hunk_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n line\n")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])


class TestPathTraversal(unittest.TestCase):
    def test_validate_rejects_unsafe_paths(self) -> None:
        for path in ("../etc/passwd", "lib/../../x", "/etc/passwd", "C:/win", "a\\..\\b", ""):
            with self.subTest(path=path), self.assertRaises(DiffPathError):
                validate_repo_path(path)

    def test_validate_normalises_safe_paths(self) -> None:
        self.assertEqual(validate_repo_path("./lib//core/x.py"), "lib/core/x.py")

    def test_parser_rejects_traversal_in_headers(self) -> None:
        diff = "--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(DiffPathError):
            parse_unified_diff(diff)

    def test_parser_rejects_absolute_diff_git_path(self) -> None:
        with self.assertRaises(DiffPathError):
            parse_unified_diff("diff --git a//etc/passwd b//etc/passwd\n")

    def test_parser_rejects_traversal_in_rename(self) -> None:
        diff = (
            "diff --git a/ok.txt b/ok2.txt\n"
            "rename from ok.txt\n"
            "rename to ../../escape.txt\n"
        )
        with self.assertRaises(DiffPathError):
            parse_unified_diff(diff)

    def test_matcher_rejects_traversal(self) -> None:
        with self.assertRaises(DiffPathError):
            match_glob("../lib/core/x.py", "**")


class TestGlobMatcher(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("lib/core/a.py", "lib/core/**", True),
            ("lib/core/deep/a.py", "lib/core/**", True),
            ("lib/corex/a.py", "lib/core/**", False),
            ("docs/a.md", "docs/*.md", True),
            ("docs/sub/a.md", "docs/*.md", False),
            ("a/b/c/test_x.py", "**/test_*.py", True),
            ("test_x.py", "**/test_*.py", True),
            ("file1.txt", "file?.txt", True),
            ("file10.txt", "file?.txt", False),
            ("sub/pyproject.toml", "pyproject.toml", False),
        ]
        for path, pattern, expected in cases:
            with self.subTest(path=path, pattern=pattern):
                self.assertIs(match_glob(path, pattern), expected)


class TestTargetGraph(unittest.TestCase):
    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])

    def test_rejects_duplicate_target(self) -> None:
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", ("a/**",)), Target("a", ("b/**",))])

    def test_owners(self) -> None:
        self.assertEqual(_graph().owners("lib/api/routes.py"), ("api",))
        self.assertEqual(_graph().owners("README.md"), ())

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))]
        )
        impact = compute_impact([_change(MODIFIED, "a/x.py", "a/x.py")], graph)
        self.assertEqual(impact.direct, ("a",))
        self.assertEqual(impact.transitive, ("b",))


class TestComputeImpact(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        impact = compute_impact(parse_unified_diff(MODIFIED_DIFF), _graph())
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.transitive, ("api", "app"))
        self.assertEqual(impact.affected, ("api", "app", "core"))
        self.assertEqual(impact.root_invalidated_by, ())

    def test_leaf_change_has_no_transitive(self) -> None:
        impact = compute_impact(parse_unified_diff(ADDED_DIFF), _graph())
        self.assertEqual(impact.direct, ("app",))
        self.assertEqual(impact.transitive, ())

    def test_deletion_affects_owner(self) -> None:
        impact = compute_impact(parse_unified_diff(DELETED_DIFF), _graph())
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.transitive, ("api", "app"))

    def test_rename_affects_both_sides(self) -> None:
        impact = compute_impact(parse_unified_diff(RENAME_DIFF), _graph())
        self.assertEqual(impact.direct, ("app", "core"))
        self.assertEqual(impact.transitive, ("api",))

    def test_unowned_paths_reported(self) -> None:
        impact = compute_impact([_change(ADDED, "README.md")], _graph())
        self.assertEqual(impact.direct, ())
        self.assertEqual(impact.unowned_paths, ("README.md",))

    def test_root_lockfile_invalidates_all(self) -> None:
        changes = [
            _change(MODIFIED, "requirements.lock", "requirements.lock"),
            _change(MODIFIED, "docs/a.md", "docs/a.md"),
        ]
        impact = compute_impact(changes, _graph())
        self.assertEqual(impact.direct, ("api", "app", "core", "docs"))
        self.assertEqual(impact.transitive, ())
        self.assertEqual(impact.root_invalidated_by, ("requirements.lock",))

    def test_nested_lockfile_is_not_root(self) -> None:
        impact = compute_impact(
            [_change(MODIFIED, "lib/core/poetry.lock", "lib/core/poetry.lock")], _graph()
        )
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.root_invalidated_by, ())

    def test_custom_root_patterns(self) -> None:
        impact = compute_impact(
            [_change(MODIFIED, "ci/base.yml", "ci/base.yml")],
            _graph(),
            root_config_patterns=("ci/*.yml",),
        )
        self.assertEqual(impact.affected, ("api", "app", "core", "docs"))
        self.assertEqual(impact.root_invalidated_by, ("ci/base.yml",))


class TestPlanTestBatches(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        batches = plan_test_batches(_graph(), ["core", "api", "app", "docs"], 5)
        self.assertEqual(
            batches,
            [
                TestBatch(("app", "docs"), ("make docs", "pytest tests/app"), 5),
                TestBatch(("api", "core"), ("pytest tests/api", "pytest tests/core"), 5),
            ],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        names = ["docs", "app", "core", "api"]
        expected = plan_test_batches(_graph(), names, 6)
        self.assertEqual(plan_test_batches(_graph(), reversed(names), 6), expected)
        self.assertEqual(plan_test_batches(_graph(), set(names), 6), expected)

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(_graph(), ["app", "docs"], 2)
        self.assertEqual([batch.targets for batch in batches], [("app",), ("docs",)])
        self.assertEqual(batches[0].weight, 4)

    def test_shared_commands_are_deduplicated(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), test_command="pytest", weight=1),
                Target("b", ("b/**",), test_command="pytest", weight=1),
                Target("c", ("c/**",), weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "c"], 10)
        self.assertEqual(batches, [TestBatch(("a", "b"), ("pytest",), 2)])

    def test_empty_plan(self) -> None:
        self.assertEqual(plan_test_batches(_graph(), [], 5), [])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(_graph(), ["core"], 0)
        with self.assertRaises(ValueError):
            plan_test_batches(_graph(), ["nope"], 5)

    def test_end_to_end_plan_from_diff(self) -> None:
        graph = _graph()
        impact = compute_impact(parse_unified_diff(MODIFIED_DIFF), graph)
        batches = plan_test_batches(graph, impact.affected, 9)
        self.assertEqual(
            batches,
            [
                TestBatch(
                    ("api", "app", "core"),
                    ("pytest tests/api", "pytest tests/app", "pytest tests/core"),
                    9,
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
