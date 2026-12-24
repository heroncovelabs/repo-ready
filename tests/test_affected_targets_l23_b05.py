import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    compute_affected,
    glob_match,
    plan_from_diff,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    LineRange,
    PathTraversalError,
    parse_unified_diff,
)

MODIFY_DIFF = """\
diff --git a/src/core/util.py b/src/core/util.py
index 1111111..2222222 100644
--- a/src/core/util.py
+++ b/src/core/util.py
@@ -2,4 +2,5 @@ def helper():
 keep
-old one
-old two
+new one
+new two
+new three
 keep
@@ -20,3 +21,2 @@
 ctx
--- removed line that looks like a header
 ctx
"""

ADD_DELETE_DIFF = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+hello
+world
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
"""

RENAME_DIFF = """\
diff --git a/src/core/old_name.py b/src/api/new_name.py
similarity index 90%
rename from src/core/old_name.py
rename to src/api/new_name.py
index 5555555..6666666 100644
--- a/src/core/old_name.py
+++ b/src/api/new_name.py
@@ -4 +4 @@
-x = 1
+x = 2
diff --git a/src/web/a.txt b/src/web/b.txt
similarity index 100%
rename from src/web/a.txt
rename to src/web/b.txt
"""

BINARY_DIFF = """\
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..7777777
Binary files /dev/null and b/assets/logo.png differ
diff --git a/assets/icon.png b/assets/icon.png
index 8888888..9999999 100644
GIT binary patch
literal 12
TcmZ?wbhEHbRA2y#00062
"""

PLAIN_DIFF = """\
--- a/src/web/app.js\t2024-01-01 00:00:00
+++ b/src/web/app.js\t2024-01-02 00:00:00
@@ -1 +1,2 @@
 keep
+added
--- a/requirements.lock
+++ b/requirements.lock
@@ -1 +1 @@
-pkg==1
+pkg==2
"""


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=5),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=3),
            Target("web", ("src/web/**", "*.web.json"), "npm test", deps=("api",), weight=4),
            Target("docs", ("docs/**/*.md",), "make docs", weight=1),
            Target("cli", ("src/cli/*.py",), "pytest tests/cli", deps=("core",), weight=2),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/util.py")
        self.assertIsNone(change.old_path)
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (2, 4, 2, 5))
        self.assertEqual(first.removed, (LineRange(3, 4),))
        self.assertEqual(first.added, (LineRange(3, 5),))
        self.assertEqual(first.added[0].count, 3)
        self.assertEqual(second.removed, (LineRange(21, 21),))
        self.assertEqual(second.added, ())
        self.assertEqual(change.removed_lines, (LineRange(3, 4), LineRange(21, 21)))

    def test_added_and_deleted_files(self) -> None:
        added, deleted = parse_unified_diff(ADD_DELETE_DIFF)
        self.assertEqual((added.path, added.status), ("docs/new.md", ADDED))
        self.assertEqual(added.added_lines, (LineRange(1, 2),))
        self.assertEqual((deleted.path, deleted.status), ("src/api/legacy.py", DELETED))
        self.assertEqual(deleted.old_path, "src/api/legacy.py")
        self.assertEqual(deleted.removed_lines, (LineRange(1, 3),))
        self.assertEqual(deleted.added_lines, ())

    def test_renames_with_and_without_hunks(self) -> None:
        edited, pure = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(edited.status, RENAMED)
        self.assertEqual((edited.old_path, edited.path), ("src/core/old_name.py", "src/api/new_name.py"))
        self.assertEqual(edited.paths, ("src/core/old_name.py", "src/api/new_name.py"))
        self.assertEqual(edited.added_lines, (LineRange(4, 4),))
        self.assertEqual(pure.status, RENAMED)
        self.assertEqual((pure.old_path, pure.path), ("src/web/a.txt", "src/web/b.txt"))
        self.assertEqual(pure.hunks, ())

    def test_binary_files(self) -> None:
        added, modified = parse_unified_diff(BINARY_DIFF)
        self.assertEqual((added.path, added.status, added.binary), ("assets/logo.png", ADDED, True))
        self.assertEqual((modified.path, modified.status, modified.binary), ("assets/icon.png", MODIFIED, True))
        self.assertEqual(modified.hunks, ())

    def test_plain_unified_diff_with_timestamps(self) -> None:
        app, lock = parse_unified_diff(PLAIN_DIFF)
        self.assertEqual((app.path, app.status), ("src/web/app.js", MODIFIED))
        self.assertEqual(app.added_lines, (LineRange(2, 2),))
        self.assertEqual((lock.path, lock.status), ("requirements.lock", MODIFIED))

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])

    def test_truncated_hunk_fails(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n ctx\n")

    def test_malformed_hunk_header_fails(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ bogus @@\n")

    def test_hunk_without_file_header_fails(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")


class TestPathTraversal(unittest.TestCase):
    def assert_rejected(self, diff: str) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_dotdot_in_git_header(self) -> None:
        self.assert_rejected("diff --git a/../etc/passwd b/../etc/passwd\n")

    def test_dotdot_in_file_header(self) -> None:
        self.assert_rejected("--- a/src/x\n+++ b/src/../../x\n@@ -1 +1 @@\n-a\n+b\n")

    def test_absolute_path(self) -> None:
        self.assert_rejected("--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n")

    def test_windows_paths(self) -> None:
        self.assert_rejected("--- a/x\n+++ C:\\Windows\\x\n")
        self.assert_rejected("--- a/x\n+++ b/src\\..\\..\\x\n")

    def test_rename_target_traversal(self) -> None:
        self.assert_rejected(
            "diff --git a/src/a b/src/b\nrename from src/a\nrename to ../../outside\n"
        )

    def test_dotdot_inside_name_is_allowed(self) -> None:
        (change,) = parse_unified_diff("--- a/src/v1..v2.txt\n+++ b/src/v1..v2.txt\n@@ -1 +1 @@\n-a\n+b\n")
        self.assertEqual(change.path, "src/v1..v2.txt")

    def test_compute_affected_revalidates_paths(self) -> None:
        with self.assertRaises(PathTraversalError):
            compute_affected([FileChange("../secrets", MODIFIED)], make_graph())


class TestGlobMatch(unittest.TestCase):
    def test_globs(self) -> None:
        self.assertTrue(glob_match("src/core/a/b.py", "src/core/**"))
        self.assertTrue(glob_match("docs/a.md", "docs/**/*.md"))
        self.assertTrue(glob_match("docs/x/y/a.md", "docs/**/*.md"))
        self.assertTrue(glob_match("src/cli/main.py", "src/cli/*.py"))
        self.assertFalse(glob_match("src/cli/sub/main.py", "src/cli/*.py"))
        self.assertFalse(glob_match("sub/pyproject.toml", "pyproject.toml"))
        self.assertTrue(glob_match("requirements-dev.lock", "requirements*.lock"))
        self.assertFalse(glob_match("src/coreX/a.py", "src/core/**"))
        self.assertTrue(glob_match("a.c", "?.c"))


class TestAffectedTargets(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        affected = compute_affected(parse_unified_diff(MODIFY_DIFF), make_graph())
        self.assertEqual(affected.direct, ("core",))
        self.assertEqual(affected.transitive, ("api", "cli", "web"))
        self.assertFalse(affected.root_invalidated)
        self.assertEqual(affected.all, ("api", "cli", "core", "web"))

    def test_leaf_change_has_no_transitive(self) -> None:
        affected = compute_affected([FileChange("src/web/app.js", MODIFIED)], make_graph())
        self.assertEqual((affected.direct, affected.transitive), (("web",), ()))

    def test_rename_affects_both_sides(self) -> None:
        affected = compute_affected(parse_unified_diff(RENAME_DIFF), make_graph())
        self.assertEqual(affected.direct, ("api", "core", "web"))
        self.assertEqual(affected.transitive, ("cli",))

    def test_deletion_affects_owner(self) -> None:
        changes = [c for c in parse_unified_diff(ADD_DELETE_DIFF) if c.status == DELETED]
        affected = compute_affected(changes, make_graph())
        self.assertEqual(affected.direct, ("api",))
        self.assertEqual(affected.transitive, ("web",))

    def test_unowned_path_affects_nothing(self) -> None:
        affected = compute_affected(parse_unified_diff(BINARY_DIFF), make_graph())
        self.assertEqual(affected.all, ())

    def test_root_config_invalidates_all(self) -> None:
        affected = compute_affected(parse_unified_diff(PLAIN_DIFF), make_graph())
        self.assertTrue(affected.root_invalidated)
        self.assertEqual(affected.root_triggers, ("requirements.lock",))
        self.assertEqual(affected.direct, ("web",))
        self.assertEqual(affected.all, ("api", "cli", "core", "docs", "web"))

    def test_custom_root_globs(self) -> None:
        changes = [FileChange("tools/ci.yml", MODIFIED)]
        self.assertFalse(compute_affected(changes, make_graph()).root_invalidated)
        affected = compute_affected(changes, make_graph(), root_globs=("tools/*.yml",))
        self.assertTrue(affected.root_invalidated)
        self.assertEqual(len(affected.all), 5)

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "t a", deps=("b",)),
                Target("b", ("b/**",), "t b", deps=("a",)),
            ]
        )
        affected = compute_affected([FileChange("a/x", MODIFIED)], graph)
        self.assertEqual((affected.direct, affected.transitive), (("a",), ("b",)))

    def test_invalid_graphs(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing(self) -> None:
        batches = plan_test_batches(make_graph(), ["core", "api", "web", "docs", "cli"], 7)
        self.assertEqual(
            batches,
            [
                TestBatch(("cli", "core"), ("pytest tests/core", "pytest tests/cli"), 7),
                TestBatch(("api", "web"), ("npm test", "pytest tests/api"), 7),
                TestBatch(("docs",), ("make docs",), 1),
            ],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["core", "api", "web", "docs", "cli"]
        self.assertEqual(
            plan_test_batches(graph, names, 6),
            plan_test_batches(graph, list(reversed(names)), 6),
        )

    def test_shared_command_runs_once(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "pytest", weight=2),
                Target("b", ("b/**",), "pytest", weight=3),
                Target("c", ("c/**",), "make c", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "c", "a"], 10)
        self.assertEqual(batches, [TestBatch(("a", "b", "c"), ("pytest", "make c"), 4)])

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(make_graph(), ["core", "docs"], 2)
        self.assertEqual([b.targets for b in batches], [("core",), ("docs",)])
        self.assertEqual(batches[0].weight, 5)

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(plan_test_batches(make_graph(), [], 5), [])
        with self.assertRaises(TargetGraphError):
            plan_test_batches(make_graph(), ["core"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(make_graph(), ["nope"], 5)

    def test_plan_from_diff(self) -> None:
        affected, batches = plan_from_diff(ADD_DELETE_DIFF, make_graph(), 100)
        self.assertEqual(affected.direct, ("api", "docs"))
        self.assertEqual(
            batches,
            [TestBatch(("api", "docs", "web"), ("npm test", "pytest tests/api", "make docs"), 8)],
        )


if __name__ == "__main__":
    unittest.main()
