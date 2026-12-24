import unittest

from repo_ready.affected_targets_l23_a05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    compute_impact,
    compute_impact_from_diff,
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
    PathTraversalError,
    parse_unified_diff,
)

MODIFY_DIFF = """\
diff --git a/lib/core/util.py b/lib/core/util.py
index 1111111..2222222 100644
--- a/lib/core/util.py
+++ b/lib/core/util.py
@@ -10,4 +10,5 @@ def helper():
 context
-old line
+new line
+extra line
 context
 context
@@ -40 +41 @@
-x = 1
+x = 2
"""

ADD_DIFF = """\
diff --git a/app/new.py b/app/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/app/new.py
@@ -0,0 +1,2 @@
+a
+b
"""

DELETE_DIFF = """\
diff --git a/lib/api/gone.py b/lib/api/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/lib/api/gone.py
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
"""

RENAME_DIFF = """\
diff --git a/lib/core/old.py b/app/moved.py
similarity index 90%
rename from lib/core/old.py
rename to app/moved.py
index 5555555..6666666 100644
--- a/lib/core/old.py
+++ b/app/moved.py
@@ -2,2 +2,2 @@
 keep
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
"""

LOCKFILE_DIFF = """\
diff --git a/requirements.lock b/requirements.lock
--- a/requirements.lock
+++ b/requirements.lock
@@ -1 +1 @@
-pkg==1.0
+pkg==1.1
"""


def single(diff: str) -> FileChange:
    changes = parse_unified_diff(diff)
    assert len(changes) == 1, changes
    return changes[0]


def sample_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("lib/core/**",), test_command="pytest tests/core", weight=3),
            Target("api", ("lib/api/**",), deps=("core",), test_command="pytest tests/api", weight=2),
            Target("app", ("app/**",), deps=("api",), test_command="pytest tests/app", weight=4),
            Target("docs", ("docs/*.md",), test_command="mkdocs build --strict", weight=1),
        ]
    )


class DiffParserTests(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        change = single(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.paths, ("lib/core/util.py",))
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (10, 4, 10, 5))
        self.assertEqual(first.removed_lines, (11,))
        self.assertEqual(first.added_lines, (11, 12))
        self.assertEqual(first.old_range, (10, 13))
        self.assertEqual(first.new_range, (10, 14))
        self.assertEqual((second.old_count, second.new_count), (1, 1))
        self.assertEqual(second.removed_lines, (40,))
        self.assertEqual(second.added_lines, (41,))

    def test_added_file(self) -> None:
        change = single(ADD_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.new_path, "app/new.py")
        self.assertEqual(change.hunks[0].added_lines, (1, 2))
        self.assertIsNone(change.hunks[0].old_range)

    def test_deleted_file(self) -> None:
        change = single(DELETE_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.old_path, "lib/api/gone.py")
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "lib/api/gone.py")
        self.assertEqual(change.hunks[0].removed_lines, (1, 2, 3))
        self.assertIsNone(change.hunks[0].new_range)

    def test_rename_with_edits(self) -> None:
        change = single(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.paths, ("lib/core/old.py", "app/moved.py"))
        self.assertEqual(change.hunks[0].removed_lines, (3,))
        self.assertEqual(change.hunks[0].added_lines, (3,))

    def test_pure_rename_without_hunks(self) -> None:
        change = single(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("docs/a.md", "docs/b.md"))
        self.assertEqual(change.hunks, ())

    def test_binary_file(self) -> None:
        change = single(BINARY_DIFF)
        self.assertTrue(change.is_binary)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "assets/logo.png")
        self.assertEqual(change.hunks, ())

    def test_multi_file_diff_keeps_order(self) -> None:
        changes = parse_unified_diff("commit abc\n\n" + MODIFY_DIFF + ADD_DIFF + DELETE_DIFF)
        self.assertEqual([c.status for c in changes], [MODIFIED, ADDED, DELETED])

    def test_plain_diff_with_timestamps(self) -> None:
        diff = (
            "--- a/src/x.c\t2024-01-01 00:00:00\n"
            "+++ b/src/x.c\t2024-01-02 00:00:00\n"
            "@@ -1 +1,2 @@\n"
            " a\n"
            "+b\n"
            "--- a/src/y.c\n"
            "+++ b/src/y.c\n"
            "@@ -3 +3 @@\n"
            "-c\n"
            "+d\n"
        )
        changes = parse_unified_diff(diff)
        self.assertEqual([c.path for c in changes], ["src/x.c", "src/y.c"])
        self.assertEqual(changes[0].hunks[0].added_lines, (2,))

    def test_quoted_path_with_space(self) -> None:
        diff = (
            'diff --git "a/dir/my file.py" "b/dir/my file.py"\n'
            '--- "a/dir/my file.py"\n'
            '+++ "b/dir/my file.py"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(single(diff).path, "dir/my file.py")

    def test_no_newline_marker_is_ignored(self) -> None:
        diff = (
            "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n"
            "\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        )
        change = single(diff)
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_truncated_hunk_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n")

    def test_malformed_hunk_header_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/f\n+++ b/f\n@@ nonsense @@\n")


class PathTraversalTests(unittest.TestCase):
    def test_dotdot_in_file_header_rejected(self) -> None:
        diff = "--- a/../etc/passwd\n+++ b/../etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_dotdot_in_git_header_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff("diff --git a/x/../../y b/x/../../y\n")

    def test_dotdot_in_rename_rejected(self) -> None:
        diff = (
            "diff --git a/ok.py b/ok2.py\n"
            "rename from ok.py\n"
            "rename to lib/../../escape.py\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff("--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n")

    def test_windows_style_traversal_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff("--- a/x\\..\\..\\y\n+++ b/x\n")
        with self.assertRaises(PathTraversalError):
            parse_unified_diff("--- C:/Windows/x\n+++ b/x\n")

    def test_traversal_in_file_change_rejected_by_engine(self) -> None:
        change = FileChange(status=MODIFIED, old_path="../x", new_path="../x")
        with self.assertRaises(PathTraversalError):
            compute_impact([change], sample_graph())

    def test_path_traversal_error_is_a_diff_parse_error(self) -> None:
        self.assertTrue(issubclass(PathTraversalError, DiffParseError))

    def test_dotted_names_are_not_traversal(self) -> None:
        diff = "--- a/lib/..hidden/a..b.py\n+++ b/lib/..hidden/a..b.py\n"
        self.assertEqual(single(diff).path, "lib/..hidden/a..b.py")


class GlobTests(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(match_glob("lib/**", "lib/a/b/c.py"))
        self.assertTrue(match_glob("**/*.py", "top.py"))
        self.assertTrue(match_glob("**/*.py", "a/b/c.py"))
        self.assertTrue(match_glob("docs/*.md", "docs/a.md"))
        self.assertFalse(match_glob("docs/*.md", "docs/sub/a.md"))
        self.assertTrue(match_glob("src/?.c", "src/x.c"))
        self.assertFalse(match_glob("src/?.c", "src/xy.c"))
        self.assertTrue(match_glob("pkg/", "pkg/mod/x.py"))
        self.assertFalse(match_glob("a.b", "axb"))


class GraphTests(unittest.TestCase):
    def test_unknown_dependency_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])

    def test_duplicate_target_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",)), Target("a", ("b/**",))])

    def test_non_positive_weight_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), weight=0)])

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))]
        )
        report = compute_impact(parse_unified_diff("--- a/a/x\n+++ b/a/x\n"), graph)
        self.assertEqual(report.direct, ("a",))
        self.assertEqual(report.transitive, ("b",))


class ImpactTests(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        report = compute_impact_from_diff(MODIFY_DIFF, sample_graph())
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "app"))
        self.assertEqual(report.affected, ("api", "app", "core"))
        self.assertFalse(report.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        report = compute_impact_from_diff(ADD_DIFF, sample_graph())
        self.assertEqual(report.direct, ("app",))
        self.assertEqual(report.transitive, ())

    def test_deletion_affects_old_owner(self) -> None:
        report = compute_impact_from_diff(DELETE_DIFF, sample_graph())
        self.assertEqual(report.direct, ("api",))
        self.assertEqual(report.transitive, ("app",))

    def test_rename_affects_both_owners(self) -> None:
        report = compute_impact_from_diff(RENAME_DIFF, sample_graph())
        self.assertEqual(report.direct, ("app", "core"))
        self.assertEqual(report.transitive, ("api",))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        report = compute_impact_from_diff(LOCKFILE_DIFF + BINARY_DIFF, sample_graph())
        self.assertTrue(report.root_invalidated)
        self.assertEqual(report.root_triggers, ("requirements.lock",))
        self.assertEqual(report.direct, ("api", "app", "core", "docs"))
        self.assertEqual(report.transitive, ())
        self.assertEqual(report.unowned_paths, ("assets/logo.png",))

    def test_nested_lockfile_is_not_root(self) -> None:
        diff = "--- a/vendor/poetry.lock\n+++ b/vendor/poetry.lock\n"
        report = compute_impact_from_diff(diff, sample_graph())
        self.assertFalse(report.root_invalidated)
        self.assertEqual(report.affected, ())

    def test_custom_root_globs(self) -> None:
        diff = "--- a/ci/config.yml\n+++ b/ci/config.yml\n"
        report = compute_impact_from_diff(diff, sample_graph(), root_globs=("ci/**",))
        self.assertEqual(report.root_triggers, ("ci/config.yml",))
        self.assertEqual(len(report.direct), 4)


class BatchingTests(unittest.TestCase):
    def test_first_fit_decreasing_batches(self) -> None:
        graph = sample_graph()
        batches = plan_test_batches(graph, graph.targets, max_batch_weight=5)
        self.assertEqual(
            [(b.commands, b.weight) for b in batches],
            [
                (("pytest tests/app", "mkdocs build --strict"), 5),
                (("pytest tests/core", "pytest tests/api"), 5),
            ],
        )
        self.assertEqual(batches[0].targets, ("app", "docs"))

    def test_batching_is_deterministic(self) -> None:
        graph = sample_graph()
        first = plan_test_batches(graph, ["docs", "core", "app", "api"], 6)
        second = plan_test_batches(graph, ["api", "app", "core", "docs"], 6)
        self.assertEqual(first, second)

    def test_shared_command_runs_once(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), test_command="pytest", weight=2),
                Target("b", ("b/**",), test_command="pytest", weight=3),
                Target("c", ("c/**",), test_command="", weight=9),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "c"], 10)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest",))
        self.assertEqual(batches[0].targets, ("a", "b"))
        self.assertEqual(batches[0].weight, 3)

    def test_oversized_target_gets_own_batch(self) -> None:
        graph = sample_graph()
        batches = plan_test_batches(graph, ["app", "docs"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("app",), ("docs",)])

    def test_empty_plan_and_invalid_inputs(self) -> None:
        graph = sample_graph()
        self.assertEqual(plan_test_batches(graph, [], 5), [])
        with self.assertRaises(ValueError):
            plan_test_batches(graph, ["core"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(graph, ["nope"], 5)


if __name__ == "__main__":
    unittest.main()
