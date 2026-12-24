import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    TargetGraph,
    TestBatch,
    affected_from_diff,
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
    Hunk,
    PathTraversalError,
    parse_unified_diff,
    validate_repo_path,
)

MODIFIED_DIFF = """\
diff --git a/src/core/util.py b/src/core/util.py
index 1111111..2222222 100644
--- a/src/core/util.py
+++ b/src/core/util.py
@@ -10,4 +10,5 @@ def helper():
 context
-old line
+new line
+extra line
 context
 context
"""

ADDED_DIFF = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+body
"""

DELETED_DIFF = """\
diff --git a/src/api/old.py b/src/api/old.py
deleted file mode 100644
index 4444444..0000000
--- a/src/api/old.py
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
"""

RENAME_DIFF = """\
diff --git a/src/core/a.py b/src/web/a.py
similarity index 90%
rename from src/core/a.py
rename to src/web/a.py
index 5555555..6666666 100644
--- a/src/core/a.py
+++ b/src/web/a.py
@@ -3 +3 @@
-x = 1
+x = 2
"""

PURE_RENAME_DIFF = """\
diff --git a/old name.txt b/new name.txt
similarity index 100%
rename from old name.txt
rename to new name.txt
"""

BINARY_DIFF = """\
diff --git a/assets/logo.png b/assets/logo.png
index 7777777..8888888 100644
Binary files a/assets/logo.png and b/assets/logo.png differ
diff --git a/assets/icon.png b/assets/icon.png
deleted file mode 100644
index 9999999..0000000
Binary files a/assets/icon.png and /dev/null differ
"""


def build_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), weight=3, test_command="pytest tests/core"),
            Target("api", ("src/api/**",), deps=("core",), weight=2, test_command="pytest tests/api"),
            Target("web", ("src/web/**", "static/*.js"), deps=("api",), weight=4, test_command="pytest tests/web"),
            Target("docs", ("docs/**", "**/*.md"), weight=1, test_command="make docs"),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFIED_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.old_path, "src/core/util.py")
        self.assertEqual(change.new_path, "src/core/util.py")
        self.assertFalse(change.is_binary)
        (hunk,) = change.hunks
        self.assertEqual(hunk.old_range, (10, 13))
        self.assertEqual(hunk.new_range, (10, 14))
        self.assertEqual(hunk.removed_lines, (11,))
        self.assertEqual(hunk.added_lines, (11, 12))

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADDED_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.path, "docs/new.md")
        self.assertEqual(change.hunks, (Hunk(0, 0, 1, 2, (), (1, 2)),))
        self.assertIsNone(change.hunks[0].old_range)

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETED_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/api/old.py")
        self.assertEqual(change.hunks[0].removed_lines, (1, 2, 3))
        self.assertIsNone(change.hunks[0].new_range)

    def test_rename_with_edit(self) -> None:
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.paths, ("src/core/a.py", "src/web/a.py"))
        self.assertEqual(change.hunks, (Hunk(3, 1, 3, 1, (3,), (3,)),))

    def test_pure_rename_with_spaces(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change, FileChange(RENAMED, "old name.txt", "new name.txt"))

    def test_binary_sections(self) -> None:
        modified, deleted = parse_unified_diff(BINARY_DIFF)
        self.assertEqual(modified, FileChange(MODIFIED, "assets/logo.png", "assets/logo.png", is_binary=True))
        self.assertEqual(deleted, FileChange(DELETED, "assets/icon.png", None, is_binary=True))

    def test_git_binary_patch_marks_binary(self) -> None:
        diff = (
            "diff --git a/bin/tool b/bin/tool\n"
            "new file mode 100755\n"
            "GIT binary patch\n"
            "literal 4\n"
            "Lc${NkU|;|M00aO5\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change, FileChange(ADDED, None, "bin/tool", is_binary=True))

    def test_multiple_files_and_header_lookalike_lines(self) -> None:
        diff = (
            "--- a/a.txt\t2024-01-01\n"
            "+++ b/a.txt\t2024-01-02\n"
            "@@ -1,2 +1,1 @@\n"
            "--- not a header\n"
            " keep\n"
            "\\ No newline at end of file\n"
            "--- a/b.txt\n"
            "+++ b/b.txt\n"
            "@@ -5,0 +6,1 @@\n"
            "+++ not a header either\n"
        )
        first, second = parse_unified_diff(diff)
        self.assertEqual((first.path, first.status), ("a.txt", MODIFIED))
        self.assertEqual(first.hunks[0].removed_lines, (1,))
        self.assertEqual((second.path, second.hunks[0].added_lines), ("b.txt", (6,)))

    def test_mode_only_change_has_no_hunks(self) -> None:
        diff = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_unified_diff(diff), (FileChange(MODIFIED, "run.sh", "run.sh"),))

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_truncated_hunk_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n context\n")

    def test_body_mismatch_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n+a\n+b\n")


class TestPathTraversal(unittest.TestCase):
    def test_validate_rejects_unsafe_paths(self) -> None:
        for path in ("../etc/passwd", "src/../../x", "/etc/passwd", "\\\\server\\x", "C:/x", "a\\..\\b", ""):
            with self.subTest(path=path), self.assertRaises(PathTraversalError):
                validate_repo_path(path)

    def test_validate_accepts_dotted_names(self) -> None:
        self.assertEqual(validate_repo_path("src/..hidden/file..txt"), "src/..hidden/file..txt")

    def test_diff_git_header_traversal_rejected(self) -> None:
        diff = "diff --git a/../secret b/../secret\nindex 1..2 100644\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_plus_header_absolute_path_rejected(self) -> None:
        diff = "--- a/ok.txt\n+++ /etc/shadow\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_rename_to_traversal_rejected(self) -> None:
        diff = "diff --git a/x b/x\nrename from x\nrename to ../../x\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_hand_built_change_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            FileChange(MODIFIED, "ok", "/abs/path")

    def test_affected_from_diff_fails_closed(self) -> None:
        with self.assertRaises(PathTraversalError):
            affected_from_diff(build_graph(), "--- a/src/core/../../x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n")


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/**", "src/a/b.py", True),
            ("src/**", "srcx/a.py", False),
            ("**/*.md", "README.md", True),
            ("**/*.md", "a/b/c.md", True),
            ("static/*.js", "static/app.js", True),
            ("static/*.js", "static/vendor/app.js", False),
            ("file?.txt", "file1.txt", True),
            ("file?.txt", "file/.txt", False),
            ("a.b", "axb", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(glob_match(pattern, path), expected)


class TestAffectedTargets(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        result = affected_from_diff(build_graph(), MODIFIED_DIFF)
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "web"))
        self.assertEqual(result.all, ("api", "core", "web"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_dependents(self) -> None:
        result = compute_affected(build_graph(), [FileChange(MODIFIED, "static/app.js", "static/app.js")])
        self.assertEqual((result.direct, result.transitive), (("web",), ()))

    def test_deletion_affects_old_owner(self) -> None:
        result = affected_from_diff(build_graph(), DELETED_DIFF)
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("web",))

    def test_rename_affects_both_owners(self) -> None:
        result = affected_from_diff(build_graph(), RENAME_DIFF)
        self.assertEqual(result.direct, ("core", "web"))
        self.assertEqual(result.transitive, ("api",))

    def test_unowned_paths_reported(self) -> None:
        result = affected_from_diff(build_graph(), BINARY_DIFF)
        self.assertEqual(result.all, ())
        self.assertEqual(result.unowned_paths, ("assets/icon.png", "assets/logo.png"))

    def test_root_lockfile_invalidates_all(self) -> None:
        change = FileChange(MODIFIED, "requirements.lock", "requirements.lock")
        result = compute_affected(build_graph(), [change])
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.all, ("api", "core", "docs", "web"))

    def test_nested_lockfile_is_not_root(self) -> None:
        change = FileChange(MODIFIED, "src/core/poetry.lock", "src/core/poetry.lock")
        result = compute_affected(build_graph(), [change])
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("core",))

    def test_custom_root_patterns(self) -> None:
        graph = TargetGraph(build_graph().targets.values(), root_patterns=("ci/**",))
        self.assertTrue(compute_affected(graph, [FileChange(ADDED, None, "ci/build.yml")]).root_invalidated)
        self.assertFalse(compute_affected(graph, [FileChange(ADDED, None, "pyproject.toml")]).root_invalidated)

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph([Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))])
        result = compute_affected(graph, [FileChange(ADDED, None, "a/x")])
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))

    def test_invalid_graphs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", (), deps=("missing",))])
        with self.assertRaises(ValueError):
            Target("a", (), weight=0)


class TestPlanBatches(unittest.TestCase):
    def test_first_fit_decreasing(self) -> None:
        graph = build_graph()
        batches = plan_test_batches(graph, ["docs", "api", "core", "web"], max_batch_weight=5)
        self.assertEqual(
            batches,
            (
                TestBatch(("web", "docs"), 5, ("pytest tests/web", "make docs")),
                TestBatch(("core", "api"), 5, ("pytest tests/core", "pytest tests/api")),
            ),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = build_graph()
        first = plan_test_batches(graph, ["web", "docs", "core", "api", "core"], 6)
        second = plan_test_batches(graph, ["api", "core", "docs", "web"], 6)
        self.assertEqual(first, second)

    def test_overweight_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(build_graph(), ["web", "docs"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("web",), ("docs",)])

    def test_shared_commands_deduplicated(self) -> None:
        targets = {
            "x": Target("x", (), weight=1, test_command="pytest"),
            "y": Target("y", (), weight=1, test_command="pytest"),
            "z": Target("z", (), weight=1),
        }
        (batch,) = plan_test_batches(targets, ["x", "y", "z"], 10)
        self.assertEqual(batch, TestBatch(("x", "y", "z"), 3, ("pytest",)))

    def test_plan_from_affected_result(self) -> None:
        graph = build_graph()
        result = affected_from_diff(graph, MODIFIED_DIFF)
        batches = plan_test_batches(graph, result.all, max_batch_weight=100)
        self.assertEqual(batches, (TestBatch(("web", "core", "api"), 9, ("pytest tests/web", "pytest tests/core", "pytest tests/api")),))

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(plan_test_batches(build_graph(), [], 3), ())
        with self.assertRaises(ValueError):
            plan_test_batches(build_graph(), ["core"], 0)


if __name__ == "__main__":
    unittest.main()
