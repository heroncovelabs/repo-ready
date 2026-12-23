import unittest

from repo_ready.affected_targets_l23_c05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    compute_affected,
    match_path,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    ADDED,
    COPIED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    DiffPathError,
    FileChange,
    LineRange,
    parse_unified_diff,
    validate_path,
)

MODIFY_DIFF = """\
diff --git a/lib/core/util.py b/lib/core/util.py
index 1111111..2222222 100644
--- a/lib/core/util.py
+++ b/lib/core/util.py
@@ -10,6 +10,7 @@ def helper():
 context
-old line
+new line
+extra line
 context
 context
 context
 context
@@ -40,3 +41,2 @@ class Foo:
 keep
-gone
 keep
"""

ADD_DIFF = """\
diff --git a/app/new.py b/app/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/app/new.py
@@ -0,0 +1,3 @@
+a
+b
+c
"""

DELETE_DIFF = """\
diff --git a/lib/api/old.py b/lib/api/old.py
deleted file mode 100644
index 4444444..0000000
--- a/lib/api/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
"""

RENAME_DIFF = """\
diff --git a/lib/core/a.py b/lib/api/b.py
similarity index 90%
rename from lib/core/a.py
rename to lib/api/b.py
index 5555555..6666666 100644
--- a/lib/core/a.py
+++ b/lib/api/b.py
@@ -3,1 +3,1 @@
-before
+after
"""

PURE_RENAME_DIFF = """\
diff --git a/docs/old name.md b/docs/new name.md
similarity index 100%
rename from docs/old name.md
rename to docs/new name.md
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
LcmZ?wbhEa0

literal 0
HcmV?d00001

"""


def make_graph() -> TargetGraph:
    return TargetGraph([
        Target("core", ("lib/core/**",), "pytest tests/core", weight=3),
        Target("api", ("lib/api/**",), "pytest tests/api", deps=("core",), weight=2),
        Target("app", ("app/*.py",), "pytest tests/app", deps=("api",), weight=4),
        Target("cli", ("cli/**",), "pytest tests/cli", deps=("core",), weight=1),
        Target("docs", ("docs/**/*.md",), "mkdocs build", weight=1),
    ])


class ParserTests(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual((change.old_path, change.new_path), ("lib/core/util.py", "lib/core/util.py"))
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count),
                         (10, 6, 10, 7))
        self.assertEqual(first.section, "def helper():")
        self.assertEqual(first.removed_lines, (11,))
        self.assertEqual(first.added_lines, (11, 12))
        self.assertEqual(second.removed_lines, (41,))
        self.assertEqual(second.added_lines, ())
        self.assertEqual(change.added_ranges, (LineRange(11, 12),))
        self.assertEqual(change.added_ranges[0].count, 2)
        self.assertEqual(change.removed_ranges, (LineRange(11, 11), LineRange(41, 41)))

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADD_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.path, "app/new.py")
        self.assertEqual(change.added_ranges, (LineRange(1, 3),))

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETE_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "lib/api/old.py")
        self.assertEqual(change.removed_ranges, (LineRange(1, 2),))
        self.assertEqual(change.added_ranges, ())

    def test_rename_with_edit(self) -> None:
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.paths, ("lib/core/a.py", "lib/api/b.py"))
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.added_ranges, (LineRange(3, 3),))

    def test_pure_rename_with_spaces_and_no_hunks(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("docs/old name.md", "docs/new name.md"))
        self.assertEqual(change.hunks, ())

    def test_copy(self) -> None:
        diff = ("diff --git a/lib/a.py b/lib/c.py\nsimilarity index 100%\n"
                "copy from lib/a.py\ncopy to lib/c.py\n")
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, COPIED)
        self.assertEqual(change.paths, ("lib/a.py", "lib/c.py"))

    def test_binary_files(self) -> None:
        modified, added = parse_unified_diff(BINARY_DIFF)
        self.assertTrue(modified.is_binary)
        self.assertEqual(modified.status, MODIFIED)
        self.assertEqual(modified.path, "assets/logo.png")
        self.assertTrue(added.is_binary)
        self.assertEqual(added.status, ADDED)
        self.assertEqual(added.hunks, ())

    def test_mode_change_only(self) -> None:
        diff = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "run.sh")

    def test_multiple_sections_preamble_and_no_newline_marker(self) -> None:
        diff = ("commit abc\nAuthor: someone\n\n" + MODIFY_DIFF
                + "diff --git a/x.txt b/x.txt\n--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n-a\n"
                "\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
                + DELETE_DIFF)
        changes = parse_unified_diff(diff)
        self.assertEqual([c.path for c in changes], ["lib/core/util.py", "x.txt", "lib/api/old.py"])
        self.assertEqual(changes[1].hunks[0].added_lines, (1,))

    def test_plain_unified_diff_without_git_header(self) -> None:
        diff = ("--- a/src/m.py\t2024-01-01 00:00:00\n+++ b/src/m.py\t2024-01-02 00:00:00\n"
                "@@ -2,2 +2,2 @@\n-a\n+b\n c\n")
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.path, "src/m.py")
        self.assertEqual(change.hunks[0].added_lines, (2,))

    def test_quoted_path(self) -> None:
        diff = ('diff --git "a/dir/caf\\303\\251.txt" "b/dir/caf\\303\\251.txt"\n'
                '--- "a/dir/caf\\303\\251.txt"\n+++ "b/dir/caf\\303\\251.txt"\n'
                "@@ -1 +1 @@\n-a\n+b\n")
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.path, "dir/caf\u00e9.txt")

    def test_truncated_hunk_fails_closed(self) -> None:
        diff = "--- a/f.py\n+++ b/f.py\n@@ -1,3 +1,3 @@\n a\n-b\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(diff)

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class PathTraversalTests(unittest.TestCase):
    def test_validate_path_rejects_unsafe(self) -> None:
        for bad in ("../etc/passwd", "lib/../../x", "/etc/passwd", "C:/win.ini",
                    "..\\evil", "\\\\server\\share", "", ".", "a/\x00b"):
            with self.subTest(path=bad), self.assertRaises(DiffPathError):
                validate_path(bad)

    def test_validate_path_normalises_safe(self) -> None:
        self.assertEqual(validate_path("./lib//core/x.py"), "lib/core/x.py")
        self.assertEqual(validate_path("lib/..hidden/x"), "lib/..hidden/x")

    def test_parser_rejects_traversal_in_headers(self) -> None:
        diffs = [
            "--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/ok.py b/ok.py\nrename from ok.py\nrename to ../../outside.py\n",
            "--- /dev/null\n+++ /etc/cron.d/job\n@@ -0,0 +1 @@\n+x\n",
            "diff --git a/x b/x\nBinary files a/../x and b/x differ\n",
        ]
        for diff in diffs:
            with self.subTest(diff=diff), self.assertRaises(DiffPathError):
                parse_unified_diff(diff)

    def test_compute_affected_rejects_hand_built_traversal(self) -> None:
        change = FileChange(MODIFIED, "../escape.py", "../escape.py")
        with self.assertRaises(DiffPathError):
            compute_affected([change], make_graph())


class GlobTests(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(match_path("lib/core/x.py", "lib/**"))
        self.assertTrue(match_path("docs/a.md", "docs/**/*.md"))
        self.assertTrue(match_path("docs/a/b/c.md", "docs/**/*.md"))
        self.assertTrue(match_path("app/x.py", "app/*.py"))
        self.assertFalse(match_path("app/sub/x.py", "app/*.py"))
        self.assertTrue(match_path("f1.txt", "f?.txt"))
        self.assertTrue(match_path("fa.txt", "f[a-c].txt"))
        self.assertFalse(match_path("fd.txt", "f[a-c].txt"))
        self.assertTrue(match_path("fd.txt", "f[!a-c].txt"))
        self.assertFalse(match_path("pkg/pyproject.toml", "pyproject.toml"))


class AffectedTargetsTests(unittest.TestCase):
    def test_direct_and_transitive_propagation(self) -> None:
        result = compute_affected(parse_unified_diff(MODIFY_DIFF), make_graph())
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "app", "cli"))
        self.assertEqual(result.all_targets, ("api", "app", "cli", "core"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        result = compute_affected(parse_unified_diff(ADD_DIFF), make_graph())
        self.assertEqual(result.direct, ("app",))
        self.assertEqual(result.transitive, ())

    def test_deletion_affects_old_path_owner(self) -> None:
        result = compute_affected(parse_unified_diff(DELETE_DIFF), make_graph())
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("app",))

    def test_rename_affects_both_sides(self) -> None:
        result = compute_affected(parse_unified_diff(RENAME_DIFF), make_graph())
        self.assertEqual(result.direct, ("api", "core"))
        self.assertEqual(result.transitive, ("app", "cli"))

    def test_unowned_paths_reported(self) -> None:
        result = compute_affected(parse_unified_diff(BINARY_DIFF), make_graph())
        self.assertEqual(result.all_targets, ())
        self.assertEqual(result.unowned_paths, ("assets/icon.png", "assets/logo.png"))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        diff = ("diff --git a/requirements.lock b/requirements.lock\n--- a/requirements.lock\n"
                "+++ b/requirements.lock\n@@ -1 +1 @@\n-a==1\n+a==2\n")
        result = compute_affected(parse_unified_diff(diff), make_graph())
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.all_targets, ("api", "app", "cli", "core", "docs"))
        self.assertEqual(result.unowned_paths, ())

    def test_nested_config_is_not_root_and_custom_rules(self) -> None:
        change = FileChange(MODIFIED, "lib/core/pyproject.toml", "lib/core/pyproject.toml")
        result = compute_affected([change], make_graph())
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("core",))
        custom = FileChange(MODIFIED, "build/global.bzl", "build/global.bzl")
        result = compute_affected([custom], make_graph(), root_configs=("build/*.bzl",))
        self.assertEqual(result.root_triggers, ("build/global.bzl",))
        self.assertEqual(len(result.all_targets), 5)

    def test_graph_validation(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaisesRegex(TargetGraphError, "cycle"):
            TargetGraph([Target("a", (), "t", deps=("b",)), Target("b", (), "t", deps=("a",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])


class BatchingTests(unittest.TestCase):
    def test_first_fit_decreasing_batches(self) -> None:
        batches = plan_test_batches(["core", "api", "app", "cli", "docs"], make_graph(), 5)
        self.assertEqual(batches, (
            TestBatch(("app", "docs"), ("pytest tests/app", "mkdocs build"), 5),
            TestBatch(("api", "core"), ("pytest tests/core", "pytest tests/api"), 5),
            TestBatch(("cli",), ("pytest tests/cli",), 1),
        ))

    def test_batching_is_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["docs", "cli", "app", "api", "core"]
        self.assertEqual(plan_test_batches(names, graph, 6),
                         plan_test_batches(list(reversed(names)), graph, 6))

    def test_shared_command_runs_once_and_oversized_gets_own_batch(self) -> None:
        graph = TargetGraph([
            Target("a", ("a/**",), "make test", weight=2),
            Target("b", ("b/**",), "make test", weight=3),
            Target("big", ("big/**",), "make big", weight=10),
        ])
        batches = plan_test_batches(["a", "b", "big"], graph, 4)
        self.assertEqual(batches, (
            TestBatch(("big",), ("make big",), 10),
            TestBatch(("a", "b"), ("make test",), 3),
        ))

    def test_batching_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(["core"], make_graph(), 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(["nope"], make_graph(), 5)
        self.assertEqual(plan_test_batches([], make_graph(), 5), ())

    def test_end_to_end_plan_from_diff(self) -> None:
        graph = make_graph()
        result = compute_affected(parse_unified_diff(DELETE_DIFF), graph)
        batches = plan_test_batches(result.all_targets, graph, 10)
        self.assertEqual(batches, (
            TestBatch(("api", "app"), ("pytest tests/app", "pytest tests/api"), 6),
        ))


if __name__ == "__main__":
    unittest.main()
