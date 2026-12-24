import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    glob_match,
    paths_from_changes,
    plan_for_diff,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    PathTraversalError,
    parse_unified_diff,
    validate_path,
)

MODIFY_DIFF = """\
diff --git a/src/core/util.py b/src/core/util.py
index 1111111..2222222 100644
--- a/src/core/util.py
+++ b/src/core/util.py
@@ -10,6 +10,7 @@ def helper():
 context one
-old line
+new line
+another new line
 context two
 context three
 context four
 context five
@@ -40,3 +41,2 @@
 keep
-drop a
-drop b
+replace
"""

ADD_DIFF = """\
diff --git a/src/api/new.py b/src/api/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/api/new.py
@@ -0,0 +1,3 @@
+one
+two
+three
"""

DELETE_DIFF = """\
diff --git a/src/web/gone.py b/src/web/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/src/web/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-first
-second
"""

RENAME_DIFF = """\
diff --git a/src/core/old_name.py b/src/api/new_name.py
similarity index 90%
rename from src/core/old_name.py
rename to src/api/new_name.py
index 5555555..6666666 100644
--- a/src/core/old_name.py
+++ b/src/api/new_name.py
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


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=3),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("web", ("src/web/**", "templates/*.html"), "pytest tests/web", deps=("api",)),
            Target("docs", ("docs/**", "*.md"), "make docs"),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.old_path, "src/core/util.py")
        self.assertEqual(change.new_path, "src/core/util.py")
        self.assertEqual(len(change.hunks), 2)
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count), (10, 6))
        self.assertEqual((first.new_start, first.new_count), (10, 7))
        self.assertEqual(first.added_lines, ((11, 12),))
        self.assertEqual(first.removed_lines, ((11, 11),))
        self.assertEqual(second.added_lines, ((42, 42),))
        self.assertEqual(second.removed_lines, ((41, 42),))
        self.assertEqual(change.added_lines, ((11, 12), (42, 42)))
        self.assertFalse(change.is_binary)

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADD_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertEqual(change.added_lines, ((1, 3),))
        self.assertEqual(change.removed_lines, ())

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETE_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/web/gone.py")
        self.assertEqual(change.removed_lines, ((1, 2),))
        self.assertEqual(change.touched_paths, ("src/web/gone.py",))

    def test_renamed_file_with_edits(self) -> None:
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "src/core/old_name.py")
        self.assertEqual(change.new_path, "src/api/new_name.py")
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.hunks[0].old_count, 1)
        self.assertEqual(change.added_lines, ((3, 3),))
        self.assertEqual(
            change.touched_paths, ("src/api/new_name.py", "src/core/old_name.py")
        )

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("docs/a.md", "docs/b.md"))
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.similarity, 100)

    def test_binary_files(self) -> None:
        modified, added = parse_unified_diff(BINARY_DIFF)
        self.assertTrue(modified.is_binary)
        self.assertEqual(modified.status, MODIFIED)
        self.assertEqual(modified.path, "assets/logo.png")
        self.assertTrue(added.is_binary)
        self.assertEqual(added.status, ADDED)
        self.assertEqual(added.path, "assets/icon.png")
        self.assertEqual(added.hunks, ())

    def test_multiple_files_in_order(self) -> None:
        changes = parse_unified_diff(MODIFY_DIFF + ADD_DIFF + DELETE_DIFF + RENAME_DIFF)
        self.assertEqual(
            [change.status for change in changes], [MODIFIED, ADDED, DELETED, RENAMED]
        )

    def test_hunk_lines_resembling_headers_are_body(self) -> None:
        diff = (
            "diff --git a/notes.txt b/notes.txt\n"
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- not a header\n"
            "+++ not a header\n"
            " tail\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.removed_lines, ((1, 1),))
        self.assertEqual(change.added_lines, ((1, 1),))

    def test_no_newline_marker_is_ignored(self) -> None:
        diff = (
            "--- a/x.txt\n"
            "+++ b/x.txt\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "\\ No newline at end of file\n"
            "+new\n"
            "\\ No newline at end of file\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.added_lines, ((1, 1),))

    def test_plain_unified_diff_with_timestamps(self) -> None:
        diff = (
            "--- /dev/null\t2024-01-01 00:00:00\n"
            "+++ b/new.txt\t2024-01-02 00:00:00\n"
            "@@ -0,0 +1 @@\n"
            "+hello\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.new_path, "new.txt")

    def test_quoted_paths(self) -> None:
        diff = (
            'diff --git "a/dir/caf\\303\\251.txt" "b/dir/caf\\303\\251.txt"\n'
            "deleted file mode 100644\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.old_path, "dir/caf\u00e9.txt")

    def test_truncated_hunk_raises(self) -> None:
        diff = "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n context\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(diff)

    def test_hunk_without_header_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class TestPathTraversal(unittest.TestCase):
    def test_validate_path_rejects_unsafe(self) -> None:
        for path in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/x", "a\\..\\b", ""):
            with self.subTest(path=path), self.assertRaises(PathTraversalError):
                validate_path(path)

    def test_validate_path_accepts_safe(self) -> None:
        self.assertEqual(validate_path("src/a..b/c.py"), "src/a..b/c.py")
        self.assertEqual(validate_path("src\\win.py"), "src/win.py")

    def test_diff_with_dotdot_segment_rejected(self) -> None:
        diff = (
            "diff --git a/../secrets b/../secrets\n"
            "--- a/../secrets\n"
            "+++ b/../secrets\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_diff_with_absolute_path_rejected(self) -> None:
        diff = "--- /dev/null\n+++ /etc/cron.d/job\n@@ -0,0 +1 @@\n+x\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_rename_target_traversal_rejected(self) -> None:
        diff = (
            "diff --git a/ok.txt b/ok.txt\n"
            "similarity index 100%\n"
            "rename from ok.txt\n"
            "rename to ../../outside.txt\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_graph_rejects_unsafe_paths(self) -> None:
        with self.assertRaises(PathTraversalError):
            make_graph().affected(["src/core/a.py", "/abs/path.py"])


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/core/a.py", "src/core/**", True),
            ("src/core/deep/a.py", "src/core/**", True),
            ("src/corex/a.py", "src/core/**", False),
            ("README.md", "*.md", True),
            ("docs/README.md", "*.md", False),
            ("docs/README.md", "**/*.md", True),
            ("README.md", "**/*.md", True),
            ("a/b/c/d.py", "a/**/d.py", True),
            ("a/d.py", "a/**/d.py", True),
            ("file1.txt", "file?.txt", True),
            ("file10.txt", "file?.txt", False),
            ("pkg+v1/x", "pkg+v1/*", True),
        ]
        for path, pattern, expected in cases:
            with self.subTest(path=path, pattern=pattern):
                self.assertEqual(glob_match(path, pattern), expected)


class TestAffectedTargets(unittest.TestCase):
    def test_direct_and_transitive_propagation(self) -> None:
        result = make_graph().affected(["src/core/util.py"])
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "web"))
        self.assertEqual(result.all, ("api", "core", "web"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_does_not_propagate_upward(self) -> None:
        result = make_graph().affected(["templates/index.html"])
        self.assertEqual(result.direct, ("web",))
        self.assertEqual(result.transitive, ())

    def test_unowned_path_affects_nothing(self) -> None:
        result = make_graph().affected(["scripts/tool.sh"])
        self.assertEqual(result.all, ())

    def test_rename_affects_both_sides(self) -> None:
        graph = make_graph()
        paths = paths_from_changes(parse_unified_diff(RENAME_DIFF))
        result = graph.affected(paths)
        self.assertEqual(result.direct, ("api", "core"))
        self.assertEqual(result.transitive, ("web",))

    def test_deletion_affects_owner(self) -> None:
        paths = paths_from_changes(parse_unified_diff(DELETE_DIFF))
        self.assertEqual(paths, ("src/web/gone.py",))
        result = make_graph().affected(paths)
        self.assertEqual(result.direct, ("web",))
        self.assertEqual(result.transitive, ())

    def test_root_lockfile_invalidates_everything(self) -> None:
        result = make_graph().affected(["requirements.lock", "src/web/a.py"])
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.all, ("api", "core", "docs", "web"))

    def test_custom_root_configs(self) -> None:
        graph = TargetGraph(make_graph().targets.values(), root_configs=("ci/**",))
        self.assertTrue(graph.affected(["ci/build.yml"]).root_invalidated)
        self.assertFalse(graph.affected(["pyproject.toml"]).root_invalidated)

    def test_nested_lockfile_is_not_root(self) -> None:
        result = make_graph().affected(["src/web/package.json"])
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("web",))

    def test_dependency_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "test a", deps=("b",)),
                Target("b", ("b/**",), "test b", deps=("a",)),
            ]
        )
        result = graph.affected(["a/x.py"])
        self.assertEqual(result.direct, ("a",))
        self.assertEqual(result.transitive, ("b",))

    def test_invalid_graphs_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        graph = TargetGraph(
            [
                Target("big", ("big/**",), "test big", weight=5),
                Target("mid", ("mid/**",), "test mid", weight=3),
                Target("small", ("small/**",), "test small", weight=2),
                Target("tiny", ("tiny/**",), "test tiny", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["tiny", "small", "mid", "big"], 5)
        self.assertEqual(
            batches,
            (
                TestBatch(("big",), ("test big",), 5),
                TestBatch(("mid", "small"), ("test mid", "test small"), 5),
                TestBatch(("tiny",), ("test tiny",), 1),
            ),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["web", "docs", "core", "api"]
        expected = plan_test_batches(graph, names, 4)
        self.assertEqual(plan_test_batches(graph, list(reversed(names)), 4), expected)
        self.assertEqual(plan_test_batches(graph, set(names), 4), expected)

    def test_equal_weights_ordered_by_command(self) -> None:
        graph = TargetGraph(
            [Target("z", (), "cmd-a"), Target("y", (), "cmd-c"), Target("x", (), "cmd-b")]
        )
        (batch,) = plan_test_batches(graph, ["x", "y", "z"], 10)
        self.assertEqual(batch.commands, ("cmd-a", "cmd-b", "cmd-c"))
        self.assertEqual(batch.targets, ("x", "y", "z"))
        self.assertEqual(batch.weight, 3)

    def test_shared_command_runs_once(self) -> None:
        graph = TargetGraph(
            [
                Target("a", (), "pytest", weight=2),
                Target("b", (), "pytest", weight=3),
                Target("c", (), "make lint", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "c"], 10)
        self.assertEqual(batches, (TestBatch(("a", "b", "c"), ("pytest", "make lint"), 4),))

    def test_overweight_target_gets_own_batch(self) -> None:
        graph = TargetGraph([Target("huge", (), "slow", weight=9), Target("t", (), "fast")])
        batches = plan_test_batches(graph, ["huge", "t"], 4)
        self.assertEqual([b.targets for b in batches], [("huge",), ("t",)])
        self.assertEqual(batches[0].weight, 9)

    def test_empty_and_invalid_requests(self) -> None:
        graph = make_graph()
        self.assertEqual(plan_test_batches(graph, [], 3), ())
        with self.assertRaises(TargetGraphError):
            plan_test_batches(graph, ["core"], 0)
        with self.assertRaises(KeyError):
            plan_test_batches(graph, ["nope"], 3)

    def test_plan_for_diff_end_to_end(self) -> None:
        affected, batches = plan_for_diff(MODIFY_DIFF + DELETE_DIFF, make_graph(), 3)
        self.assertEqual(affected.direct, ("core", "web"))
        self.assertEqual(affected.transitive, ("api",))
        self.assertEqual(
            batches,
            (
                TestBatch(("core",), ("pytest tests/core",), 3),
                TestBatch(("api", "web"), ("pytest tests/api", "pytest tests/web"), 3),
            ),
        )

    def test_plan_for_diff_root_invalidation(self) -> None:
        diff = (
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "--- a/pyproject.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        affected, batches = plan_for_diff(diff, make_graph(), 100)
        self.assertTrue(affected.root_invalidated)
        self.assertEqual(batches[0].targets, ("api", "core", "docs", "web"))


if __name__ == "__main__":
    unittest.main()
