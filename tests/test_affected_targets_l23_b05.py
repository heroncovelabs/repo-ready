import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    compute_affected,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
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

MULTI_FILE_DIFF = """\
diff --git a/src/core/util.py b/src/core/util.py
index 1111111..2222222 100644
--- a/src/core/util.py
+++ b/src/core/util.py
@@ -3,4 +3,5 @@ def helper():
 keep
-old line
+new line
+extra line
 keep
 keep
@@ -20,2 +21,1 @@
-gone
 tail
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+body
\\ No newline at end of file
diff --git a/src/api/legacy.py b/src/api/legacy.py
deleted file mode 100644
index 4444444..0000000
--- a/src/api/legacy.py
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
diff --git a/src/api/old_name.py b/src/web/new_name.py
similarity index 90%
rename from src/api/old_name.py
rename to src/web/new_name.py
index 5555555..6666666 100644
--- a/src/api/old_name.py
+++ b/src/web/new_name.py
@@ -2 +2 @@
-x = 1
+x = 2
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..7777777
Binary files /dev/null and b/assets/logo.png differ
"""


def _graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), weight=3, test_command="pytest tests/core"),
            Target("api", ("src/api/**",), deps=("core",), weight=2, test_command="pytest tests/api"),
            Target("web", ("src/web/**",), deps=("api",), weight=4, test_command="pytest tests/web"),
            Target("docs", ("docs/**/*.md",), weight=1, test_command="mkdocs build"),
            Target("tools", ("tools/*.py",), weight=1),
        ]
    )


def _modified(path: str) -> FileChange:
    return FileChange(status=MODIFIED, path=path, old_path=path)


class TestDiffParser(unittest.TestCase):
    def setUp(self) -> None:
        self.changes = {change.path: change for change in parse_unified_diff(MULTI_FILE_DIFF)}

    def test_statuses(self) -> None:
        statuses = {path: change.status for path, change in self.changes.items()}
        self.assertEqual(
            statuses,
            {
                "src/core/util.py": MODIFIED,
                "docs/new.md": ADDED,
                "src/api/legacy.py": DELETED,
                "src/web/new_name.py": RENAMED,
                "assets/logo.png": ADDED,
            },
        )

    def test_modified_exact_line_ranges(self) -> None:
        change = self.changes["src/core/util.py"]
        self.assertEqual(len(change.hunks), 2)
        first, second = change.hunks
        self.assertEqual((first.old_range, first.new_range), ((3, 6), (3, 7)))
        self.assertEqual(first.removed_lines, (4,))
        self.assertEqual(first.added_lines, (4, 5))
        self.assertEqual(second.removed_lines, (20,))
        self.assertEqual(change.added_ranges, ((4, 5),))
        self.assertEqual(change.removed_ranges, ((4, 4), (20, 20)))

    def test_added_file_and_no_newline_marker(self) -> None:
        change = self.changes["docs/new.md"]
        self.assertIsNone(change.old_path)
        self.assertEqual(change.added_ranges, ((1, 2),))
        self.assertIsNone(change.hunks[0].old_range)

    def test_deletion(self) -> None:
        change = self.changes["src/api/legacy.py"]
        self.assertEqual(change.old_path, "src/api/legacy.py")
        self.assertEqual(change.removed_ranges, ((1, 3),))
        self.assertEqual(change.added_ranges, ())
        self.assertEqual(change.paths, ("src/api/legacy.py",))

    def test_rename(self) -> None:
        change = self.changes["src/web/new_name.py"]
        self.assertEqual(change.old_path, "src/api/old_name.py")
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.paths, ("src/api/old_name.py", "src/web/new_name.py"))
        self.assertEqual(change.added_ranges, ((2, 2),))

    def test_pure_rename_without_hunks(self) -> None:
        diff = (
            "diff --git a/a/one.py b/b/two.py\n"
            "similarity index 100%\n"
            "rename from a/one.py\n"
            "rename to b/two.py\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual((change.status, change.old_path, change.path), (RENAMED, "a/one.py", "b/two.py"))
        self.assertEqual(change.hunks, ())

    def test_binary_file(self) -> None:
        change = self.changes["assets/logo.png"]
        self.assertTrue(change.is_binary)
        self.assertEqual(change.hunks, ())

    def test_binary_deletion_from_git_header_only(self) -> None:
        diff = (
            "diff --git a/bin/tool.bin b/bin/tool.bin\n"
            "deleted file mode 100644\n"
            "GIT binary patch\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual((change.status, change.path, change.is_binary), (DELETED, "bin/tool.bin", True))

    def test_quoted_path_and_plain_diff_without_git_header(self) -> None:
        diff = (
            '--- "a/dir/caf\\303\\251.txt"\t2024-01-01\n'
            '+++ "b/dir/caf\\303\\251.txt"\t2024-01-02\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
            "--- a/other.txt\n"
            "+++ b/other.txt\n"
            "@@ -5,0 +6 @@\n"
            "+c\n"
        )
        first, second = parse_unified_diff(diff)
        self.assertEqual(first.path, "dir/caf\u00e9.txt")
        self.assertEqual(second.path, "other.txt")
        self.assertEqual(second.added_ranges, ((6, 6),))

    def test_truncated_hunk_is_rejected(self) -> None:
        diff = "--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(diff)

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])


class TestPathTraversal(unittest.TestCase):
    def test_validate_path_rejects_unsafe(self) -> None:
        for path in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/win.ini", "\\\\host\\share", "a\\..\\b", ""):
            with self.subTest(path=path), self.assertRaises(PathTraversalError):
                validate_path(path)

    def test_validate_path_normalises(self) -> None:
        self.assertEqual(validate_path("./src//pkg/./mod.py"), "src/pkg/mod.py")

    def test_parser_rejects_traversal_in_headers(self) -> None:
        diff = "--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_parser_rejects_traversal_in_rename_target(self) -> None:
        diff = (
            "diff --git a/ok.py b/ok.py\n"
            "similarity index 100%\n"
            "rename from ok.py\n"
            "rename to ../../escape.py\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_parser_rejects_absolute_path(self) -> None:
        diff = "--- /dev/null\n+++ /abs/file.py\n@@ -0,0 +1 @@\n+a\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_compute_affected_rejects_constructed_traversal(self) -> None:
        change = FileChange(status=MODIFIED, path="src/../../x", old_path="src/../../x")
        with self.assertRaises(PathTraversalError):
            compute_affected([change], _graph())


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        self.assertTrue(glob_match("src/core/a/b.py", "src/core/**"))
        self.assertTrue(glob_match("docs/a.md", "docs/**/*.md"))
        self.assertTrue(glob_match("docs/x/y/a.md", "docs/**/*.md"))
        self.assertFalse(glob_match("docs/a.txt", "docs/**/*.md"))
        self.assertTrue(glob_match("tools/run.py", "tools/*.py"))
        self.assertFalse(glob_match("tools/sub/run.py", "tools/*.py"))
        self.assertTrue(glob_match("requirements-dev.txt", "requirements*.txt"))
        self.assertFalse(glob_match("pkg/requirements.txt", "requirements*.txt"))
        self.assertTrue(glob_match("a1.py", "a?.py"))
        self.assertFalse(glob_match("src.core/x", "src/core/**"))


class TestTargetGraph(unittest.TestCase):
    def test_unknown_dependency(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])

    def test_duplicate_and_bad_weight(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), weight=0)])

    def test_from_mapping(self) -> None:
        graph = TargetGraph.from_mapping(
            {"lib": {"globs": ["lib/**"]}, "app": {"globs": ["app/**"], "deps": ["lib"], "weight": 2}}
        )
        self.assertEqual(graph.targets["app"].deps, ("lib",))
        self.assertEqual(graph.dependents_closure(["lib"]), {"app"})

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph([Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))])
        result = compute_affected([_modified("a/x.py")], graph)
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))


class TestComputeAffected(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        result = compute_affected([_modified("src/core/util.py")], _graph())
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "web"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        result = compute_affected([_modified("src/web/view.py")], _graph())
        self.assertEqual((result.direct, result.transitive), (("web",), ()))

    def test_rename_affects_both_sides(self) -> None:
        change = FileChange(status=RENAMED, path="src/web/new.py", old_path="src/api/old.py")
        result = compute_affected([change], _graph())
        self.assertEqual(result.direct, ("api", "web"))
        self.assertEqual(result.transitive, ())

    def test_deletion_affects_owner_and_dependents(self) -> None:
        change = FileChange(status=DELETED, path="src/api/legacy.py", old_path="src/api/legacy.py")
        result = compute_affected([change], _graph())
        self.assertEqual((result.direct, result.transitive), (("api",), ("web",)))

    def test_root_invalidation_triggers_all_targets(self) -> None:
        result = compute_affected([_modified("requirements.lock"), _modified("docs/a.md")], _graph())
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.direct, ("docs",))
        self.assertEqual(result.all, ("api", "core", "docs", "tools", "web"))
        self.assertEqual(result.unowned_paths, ())

    def test_nested_lockfile_is_not_root_config(self) -> None:
        result = compute_affected([_modified("vendor/pkg/poetry.lock")], _graph())
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.all, ())
        self.assertEqual(result.unowned_paths, ("vendor/pkg/poetry.lock",))

    def test_custom_root_globs(self) -> None:
        result = compute_affected([_modified("ci/config.yml")], _graph(), root_globs=("ci/**",))
        self.assertTrue(result.root_invalidated)
        self.assertEqual(len(result.all), 5)

    def test_end_to_end_from_diff(self) -> None:
        result = compute_affected(parse_unified_diff(MULTI_FILE_DIFF), _graph())
        self.assertEqual(result.direct, ("api", "core", "docs", "web"))
        self.assertEqual(result.transitive, ())
        self.assertEqual(result.unowned_paths, ("assets/logo.png",))


class TestPlanTestBatches(unittest.TestCase):
    def test_first_fit_decreasing_is_deterministic(self) -> None:
        graph = _graph()
        affected = compute_affected([_modified("pyproject.toml")], graph)
        batches = plan_test_batches(affected, graph, max_batch_weight=5)
        self.assertEqual(
            batches,
            [
                TestBatch(("web", "docs"), 5, ("pytest tests/web", "mkdocs build")),
                TestBatch(("core", "api"), 5, ("pytest tests/core", "pytest tests/api")),
            ],
        )
        self.assertEqual(batches, plan_test_batches(affected, graph, max_batch_weight=5))

    def test_targets_without_command_are_skipped(self) -> None:
        graph = _graph()
        affected = compute_affected([_modified("tools/run.py")], graph)
        self.assertEqual(affected.direct, ("tools",))
        self.assertEqual(plan_test_batches(affected, graph, max_batch_weight=10), [])

    def test_oversized_target_gets_own_batch(self) -> None:
        graph = _graph()
        affected = compute_affected([_modified("src/api/x.py")], graph)
        batches = plan_test_batches(affected, graph, max_batch_weight=3)
        self.assertEqual([batch.targets for batch in batches], [("web",), ("api",)])
        self.assertEqual([batch.weight for batch in batches], [4, 2])

    def test_duplicate_commands_collapse(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), weight=1, test_command="make test"),
                Target("b", ("b/**",), weight=1, test_command="make test"),
            ]
        )
        affected = compute_affected([_modified("a/x"), _modified("b/y")], graph)
        (batch,) = plan_test_batches(affected, graph, max_batch_weight=10)
        self.assertEqual((batch.targets, batch.commands), (("a", "b"), ("make test",)))

    def test_invalid_capacity(self) -> None:
        graph = _graph()
        affected = compute_affected([], graph)
        with self.assertRaises(ValueError):
            plan_test_batches(affected, graph, max_batch_weight=0)


if __name__ == "__main__":
    unittest.main()
