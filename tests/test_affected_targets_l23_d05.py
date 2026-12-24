import unittest

from repo_ready.affected_targets_l23_d05 import (
    PlanBatch,
    Target,
    TargetGraph,
    TargetGraphError,
    analyze_diff,
    compute_affected,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    PathTraversalError,
    parse_unified_diff,
    validate_path,
)

MODIFY_DIFF = """\
diff --git a/lib/core/util.py b/lib/core/util.py
index 1111111..2222222 100644
--- a/lib/core/util.py
+++ b/lib/core/util.py
@@ -3,4 +3,5 @@ def helper():
 a = 1
-b = 2
+b = 3
+c = 4
 d = 5
 e = 6
@@ -20 +21 @@
-old
+new
"""

ADD_DIFF = """\
diff --git a/app/new.py b/app/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/app/new.py
@@ -0,0 +1,2 @@
+x = 1
+y = 2
"""

DELETE_DIFF = """\
diff --git a/lib/core/gone.py b/lib/core/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/lib/core/gone.py
+++ /dev/null
@@ -1,3 +0,0 @@
-one
-two
-three
"""

RENAME_DIFF = """\
diff --git a/lib/core/mover.py b/app/mover.py
similarity index 90%
rename from lib/core/mover.py
rename to app/mover.py
index 5555555..6666666 100644
--- a/lib/core/mover.py
+++ b/app/mover.py
@@ -1,2 +1,2 @@
-import core
+import app
 run()
"""

PURE_RENAME_DIFF = """\
diff --git a/docs/a.md b/docs/b.md
similarity index 100%
rename from docs/a.md
rename to docs/b.md
"""

BINARY_DIFF = """\
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..7777777
Binary files /dev/null and b/assets/logo.png differ
"""


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("lib/core/**",), test_command="pytest tests/core", weight=3),
            Target("api", ("lib/api/**/*.py",), deps=("core",), test_command="pytest tests/api", weight=2),
            Target("app", ("app/",), deps=("api",), test_command="pytest tests/app", weight=4),
            Target("docs", ("docs/*.md",), test_command="make docs", weight=1),
            Target("assets", ("assets/*.[pj][np]g",), weight=1),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.old_path, "lib/core/util.py")
        self.assertEqual(change.new_path, "lib/core/util.py")
        first, second = change.hunks
        self.assertEqual(first.old_range, (3, 6))
        self.assertEqual(first.new_range, (3, 7))
        self.assertEqual(first.added_lines, (4, 5))
        self.assertEqual(first.deleted_lines, (4,))
        self.assertEqual((second.old_count, second.new_count), (1, 1))
        self.assertEqual(change.added_ranges, ((4, 5), (21, 21)))
        self.assertEqual(change.deleted_ranges, ((4, 4), (20, 20)))

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADD_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.path, "app/new.py")
        self.assertIsNone(change.hunks[0].old_range)
        self.assertEqual(change.added_ranges, ((1, 2),))

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETE_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "lib/core/gone.py")
        self.assertEqual(change.deleted_ranges, ((1, 3),))
        self.assertIsNone(change.hunks[0].new_range)

    def test_renamed_file_with_edits(self) -> None:
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "lib/core/mover.py")
        self.assertEqual(change.new_path, "app/mover.py")
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.paths, ("lib/core/mover.py", "app/mover.py"))
        self.assertEqual(change.added_ranges, ((1, 1),))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("docs/a.md", "docs/b.md"))
        self.assertEqual(change.hunks, ())

    def test_binary_file(self) -> None:
        (change,) = parse_unified_diff(BINARY_DIFF)
        self.assertTrue(change.is_binary)
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "assets/logo.png")

    def test_multiple_sections_and_preamble(self) -> None:
        text = "commit abc\nAuthor: someone\n\n" + MODIFY_DIFF + ADD_DIFF + DELETE_DIFF + RENAME_DIFF
        statuses = [change.status for change in parse_unified_diff(text)]
        self.assertEqual(statuses, [MODIFIED, ADDED, DELETED, RENAMED])

    def test_bare_unified_diff_with_timestamps(self) -> None:
        text = (
            "--- a/x.txt\t2026-01-01 00:00:00\n"
            "+++ b/x.txt\t2026-01-02 00:00:00\n"
            "@@ -1 +1,2 @@\n"
            " keep\n"
            "+more\n"
            "\\ No newline at end of file\n"
        )
        (change,) = parse_unified_diff(text)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "x.txt")
        self.assertEqual(change.added_ranges, ((2, 2),))

    def test_hunk_body_lines_resembling_headers(self) -> None:
        text = (
            "diff --git a/n.txt b/n.txt\n"
            "--- a/n.txt\n"
            "+++ b/n.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/old\n"
            "+++ b/new\n"
            " tail\n"
        )
        (change,) = parse_unified_diff(text)
        self.assertEqual(change.path, "n.txt")
        self.assertEqual(change.deleted_ranges, ((1, 1),))
        self.assertEqual(change.added_ranges, ((1, 1),))

    def test_quoted_paths(self) -> None:
        text = (
            'diff --git "a/sp ace/caf\\303\\251.txt" "b/sp ace/caf\\303\\251.txt"\n'
            "new file mode 100644\n"
            "Binary files /dev/null and \"b/sp ace/caf\\303\\251.txt\" differ\n"
        )
        (change,) = parse_unified_diff(text)
        self.assertEqual(change.path, "sp ace/caf\u00e9.txt")

    def test_truncated_hunk_raises(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(text)


class TestPathTraversal(unittest.TestCase):
    def test_validate_path(self) -> None:
        self.assertEqual(validate_path("src/a..b/c.py"), "src/a..b/c.py")
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:\\win", "a\\..\\b", ""):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)

    def test_dotdot_in_file_header(self) -> None:
        text = "--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(text)

    def test_absolute_path_in_header(self) -> None:
        text = "--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(text)

    def test_traversal_in_rename_and_git_header(self) -> None:
        rename = PURE_RENAME_DIFF.replace("rename to docs/b.md", "rename to ../b.md")
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(rename)
        with self.assertRaises(PathTraversalError):
            parse_unified_diff("diff --git a/../x b/../x\ndeleted file mode 100644\n")

    def test_file_change_and_owner_lookup_fail_closed(self) -> None:
        with self.assertRaises(PathTraversalError):
            FileChange(MODIFIED, "lib/../../x", "lib/../../x")
        with self.assertRaises(PathTraversalError):
            make_graph().owners("/abs/path.py")


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        self.assertTrue(glob_match("lib/core/**", "lib/core/a/b.py"))
        self.assertTrue(glob_match("**/*.py", "top.py"))
        self.assertTrue(glob_match("lib/**/x.py", "lib/x.py"))
        self.assertTrue(glob_match("app/", "app/deep/file.txt"))
        self.assertTrue(glob_match("docs/?.md", "docs/a.md"))
        self.assertTrue(glob_match("f[!0-9].txt", "fa.txt"))
        self.assertFalse(glob_match("f[!0-9].txt", "f1.txt"))
        self.assertFalse(glob_match("docs/*.md", "docs/sub/a.md"))
        self.assertFalse(glob_match("lib/core/**", "lib/core2/a.py"))
        self.assertFalse(glob_match("a.b", "axb"))


class TestTargetGraph(unittest.TestCase):
    def test_rejects_unknown_dependency_and_duplicates(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",)), Target("a", ("b/**",))])
        with self.assertRaises(TargetGraphError):
            Target("a", ("a/**",), weight=0)

    def test_transitive_propagation(self) -> None:
        result = analyze_diff(MODIFY_DIFF, make_graph(), max_batch_weight=10)[0]
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.affected, ("api", "app", "core"))
        self.assertEqual(result.transitive, ("api", "app"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        result = analyze_diff(ADD_DIFF, make_graph(), max_batch_weight=10)[0]
        self.assertEqual(result.direct, ("app",))
        self.assertEqual(result.affected, ("app",))

    def test_cycles_terminate(self) -> None:
        graph = TargetGraph(
            [Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))]
        )
        changes = [FileChange(MODIFIED, "a/x", "a/x")]
        self.assertEqual(compute_affected(changes, graph).affected, ("a", "b"))

    def test_rename_affects_both_sides(self) -> None:
        result = analyze_diff(RENAME_DIFF, make_graph(), max_batch_weight=10)[0]
        self.assertEqual(result.direct, ("app", "core"))
        self.assertEqual(result.affected, ("api", "app", "core"))

    def test_deletion_uses_old_path(self) -> None:
        result = analyze_diff(DELETE_DIFF, make_graph(), max_batch_weight=10)[0]
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.affected, ("api", "app", "core"))

    def test_unmatched_paths_reported(self) -> None:
        changes = [FileChange(ADDED, None, "README.md")]
        result = compute_affected(changes, make_graph())
        self.assertEqual(result.affected, ())
        self.assertEqual(result.unmatched_paths, ("README.md",))


class TestRootInvalidation(unittest.TestCase):
    def test_lockfile_triggers_all_targets(self) -> None:
        changes = [
            FileChange(MODIFIED, "requirements.lock", "requirements.lock"),
            FileChange(MODIFIED, "docs/a.md", "docs/a.md"),
        ]
        result = compute_affected(changes, make_graph())
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.affected, ("api", "app", "assets", "core", "docs"))
        self.assertEqual(result.direct, ("docs",))
        self.assertEqual(result.unmatched_paths, ())

    def test_nested_lockfile_is_not_root(self) -> None:
        changes = [FileChange(MODIFIED, "docs/package-lock.json", "docs/package-lock.json")]
        self.assertFalse(compute_affected(changes, make_graph()).root_invalidated)

    def test_custom_root_configs_and_deleted_config(self) -> None:
        changes = [FileChange(DELETED, "config/global.yaml", None)]
        graph = make_graph()
        self.assertFalse(compute_affected(changes, graph).root_invalidated)
        result = compute_affected(changes, graph, root_configs=("config/*.yaml",))
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.affected, graph.names)


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        batches = plan_test_batches(make_graph(), make_graph().names, max_batch_weight=5)
        self.assertEqual(
            batches,
            [
                PlanBatch(("app", "docs"), ("pytest tests/app", "make docs"), 5),
                PlanBatch(("api", "core"), ("pytest tests/api", "pytest tests/core"), 5),
            ],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        forward = plan_test_batches(graph, ["core", "api", "app", "docs"], 6)
        backward = plan_test_batches(graph, ["docs", "app", "api", "core", "core"], 6)
        self.assertEqual(forward, backward)

    def test_oversized_target_gets_own_batch_and_untestable_skipped(self) -> None:
        batches = plan_test_batches(make_graph(), ["app", "assets", "docs"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("app",), ("docs",)])
        self.assertEqual(batches[0].weight, 4)

    def test_shared_commands_deduplicated(self) -> None:
        graph = TargetGraph(
            [
                Target("x", ("x/**",), test_command="pytest", weight=1),
                Target("y", ("y/**",), test_command="pytest", weight=1),
            ]
        )
        (batch,) = plan_test_batches(graph, ["x", "y"], max_batch_weight=4)
        self.assertEqual(batch.commands, ("pytest",))

    def test_invalid_batch_weight(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(make_graph(), ["core"], max_batch_weight=0)

    def test_analyze_diff_end_to_end(self) -> None:
        result, batches = analyze_diff(MODIFY_DIFF, make_graph(), max_batch_weight=6)
        self.assertEqual(result.affected, ("api", "app", "core"))
        self.assertEqual([b.targets for b in batches], [("api", "app"), ("core",)])


if __name__ == "__main__":
    unittest.main()
