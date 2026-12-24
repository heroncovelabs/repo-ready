import unittest

from repo_ready.affected_targets_l23_c05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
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

MODIFIED_DIFF = """\
diff --git a/src/core/engine.py b/src/core/engine.py
index 1111111..2222222 100644
--- a/src/core/engine.py
+++ b/src/core/engine.py
@@ -10,6 +10,7 @@ def run():
     a = 1
     b = 2
-    c = 3
+    c = 4
+    d = 5
     return a
     # end
     # tail
@@ -40,3 +41,2 @@
 x
--- removed line starting with dashes
 y
"""

ADDED_DIFF = """\
diff --git a/src/api/new.py b/src/api/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/api/new.py
@@ -0,0 +1,3 @@
+one
+two
+three
\\ No newline at end of file
"""

DELETED_DIFF = """\
diff --git a/src/api/old.py b/src/api/old.py
deleted file mode 100644
index 4444444..0000000
--- a/src/api/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-gone
-too
"""

RENAMED_DIFF = """\
diff --git a/src/core/util.py b/src/web/util.py
similarity index 90%
rename from src/core/util.py
rename to src/web/util.py
index 5555555..6666666 100644
--- a/src/core/util.py
+++ b/src/web/util.py
@@ -3 +3 @@
-old
+new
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
diff --git a/assets/new.bin b/assets/new.bin
new file mode 100644
index 0000000..9999999
GIT binary patch
literal 4
LcmZ?wbYK7g0Hpx@

literal 0
HcmV?d00001

"""

PLAIN_DIFF = """\
--- a/one.txt\t2024-01-01 00:00:00
+++ b/one.txt\t2024-01-02 00:00:00
@@ -1 +1 @@
-a
+b
--- a/two.txt
+++ b/two.txt
@@ -5,0 +6,2 @@
+c
+d
"""


def _graph(**kwargs) -> TargetGraph:
    targets = [
        Target("core", ("src/core/**",), test_command="pytest tests/core", weight=5),
        Target("api", ("src/api/**",), deps=("core",), test_command="pytest tests/api", weight=3),
        Target("web", ("src/web/**", "templates/*.html"), deps=("api",),
               test_command="pytest tests/web", weight=2),
        Target("docs", ("docs/**/*.md",), test_command="make docs", weight=1),
    ]
    return TargetGraph(targets, **kwargs)


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFIED_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/engine.py")
        self.assertEqual(change.old_path, "src/core/engine.py")
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count),
                         (10, 6, 10, 7))
        self.assertEqual(first.added_lines, (12, 13))
        self.assertEqual(first.removed_lines, (12,))
        # A removed line that begins with "--" must not be read as a header.
        self.assertEqual(second.removed_lines, (41,))
        self.assertEqual(change.added_ranges, ((12, 13),))
        self.assertEqual(change.removed_ranges, ((12, 12), (41, 41)))

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADDED_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.added_ranges, ((1, 3),))
        self.assertEqual(change.removed_ranges, ())

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETED_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "src/api/old.py")
        self.assertEqual(change.removed_ranges, ((1, 2),))
        self.assertEqual(change.touched_paths, ("src/api/old.py",))

    def test_renamed_file_with_edits(self) -> None:
        (change,) = parse_unified_diff(RENAMED_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "src/core/util.py")
        self.assertEqual(change.path, "src/web/util.py")
        self.assertEqual(change.touched_paths, ("src/core/util.py", "src/web/util.py"))
        self.assertEqual(change.added_ranges, ((3, 3),))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.path), ("docs/a.md", "docs/b.md"))
        self.assertEqual(change.hunks, ())

    def test_binary_files(self) -> None:
        modified, added = parse_unified_diff(BINARY_DIFF)
        self.assertTrue(modified.is_binary)
        self.assertEqual((modified.status, modified.path), (MODIFIED, "assets/logo.png"))
        self.assertTrue(added.is_binary)
        self.assertEqual((added.status, added.path), (ADDED, "assets/new.bin"))
        self.assertEqual(added.hunks, ())

    def test_plain_diff_u_with_timestamps(self) -> None:
        one, two = parse_unified_diff(PLAIN_DIFF)
        self.assertEqual((one.path, one.status), ("one.txt", MODIFIED))
        self.assertEqual((two.path, two.added_ranges), ("two.txt", ((6, 7),)))

    def test_quoted_paths(self) -> None:
        diff = (
            'diff --git "a/dir/sp ace.txt" "b/dir/sp ace.txt"\n'
            '--- "a/dir/sp ace.txt"\n'
            '+++ "b/dir/sp ace.txt"\n'
            "@@ -1 +1 @@\n-x\n+y\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.path, "dir/sp ace.txt")

    def test_preamble_ignored_and_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])
        changes = parse_unified_diff("commit abc\nAuthor: x\n\n" + DELETED_DIFF)
        self.assertEqual([c.status for c in changes], [DELETED])

    def test_multi_file_order_preserved(self) -> None:
        changes = parse_unified_diff(MODIFIED_DIFF + ADDED_DIFF + DELETED_DIFF + RENAMED_DIFF)
        self.assertEqual([c.status for c in changes], [MODIFIED, ADDED, DELETED, RENAMED])

    def test_truncated_hunk_raises(self) -> None:
        diff = "--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(diff)


class TestPathTraversal(unittest.TestCase):
    def test_validate_path(self) -> None:
        self.assertEqual(validate_path("src/a..b/c.py"), "src/a..b/c.py")
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/win.ini",
                    "src\\..\\x", ""):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)

    def test_parser_rejects_dotdot_segment(self) -> None:
        diff = (
            "diff --git a/../secret b/../secret\n"
            "--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_parser_rejects_absolute_path(self) -> None:
        diff = "--- /dev/null\n+++ /etc/cron.d/job\n@@ -0,0 +1 @@\n+x\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_parser_rejects_traversal_in_rename(self) -> None:
        diff = (
            "diff --git a/ok.txt b/ok.txt\n"
            "rename from ok.txt\nrename to ../../outside.txt\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_impact_rejects_hand_built_change(self) -> None:
        change = FileChange(path="src/core/../../x.py", status=MODIFIED)
        with self.assertRaises(PathTraversalError):
            _graph().impact([change])

    def test_path_traversal_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathTraversalError, ValueError))
        self.assertFalse(issubclass(PathTraversalError, DiffParseError))


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/**", "src/a/b/c.py", True),
            ("src/**", "srcx/a.py", False),
            ("docs/**/*.md", "docs/a.md", True),
            ("docs/**/*.md", "docs/x/y/a.md", True),
            ("docs/**/*.md", "docs/a.txt", False),
            ("templates/*.html", "templates/a.html", True),
            ("templates/*.html", "templates/sub/a.html", False),
            ("file?.txt", "file1.txt", True),
            ("file?.txt", "file/.txt", False),
            ("requirements.lock", "sub/requirements.lock", False),
            ("**/package.json", "package.json", True),
            ("a.b", "axb", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertEqual(glob_match(pattern, path), expected)


class TestTargetGraph(unittest.TestCase):
    def test_direct_and_transitive_propagation(self) -> None:
        impact = _graph().impact(parse_unified_diff(MODIFIED_DIFF))
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.affected, ("api", "core", "web"))
        self.assertFalse(impact.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        impact = _graph().impact([FileChange(path="templates/index.html", status=MODIFIED)])
        self.assertEqual(impact.direct, ("web",))
        self.assertEqual(impact.affected, ("web",))

    def test_rename_affects_both_sides(self) -> None:
        impact = _graph().impact(parse_unified_diff(RENAMED_DIFF))
        self.assertEqual(impact.direct, ("core", "web"))
        self.assertEqual(impact.affected, ("api", "core", "web"))

    def test_deletion_affects_owner_of_old_path(self) -> None:
        impact = _graph().impact(parse_unified_diff(DELETED_DIFF))
        self.assertEqual(impact.direct, ("api",))
        self.assertEqual(impact.affected, ("api", "web"))

    def test_unmatched_paths_reported(self) -> None:
        impact = _graph().impact([FileChange(path="README.md", status=MODIFIED)])
        self.assertEqual(impact.affected, ())
        self.assertEqual(impact.unmatched_paths, ("README.md",))

    def test_root_lockfile_invalidates_all(self) -> None:
        diff = "--- a/requirements.lock\n+++ b/requirements.lock\n@@ -1 +1 @@\n-a==1\n+a==2\n"
        impact = _graph().impact(parse_unified_diff(diff))
        self.assertTrue(impact.root_invalidated)
        self.assertEqual(impact.root_triggers, ("requirements.lock",))
        self.assertEqual(impact.affected, ("api", "core", "docs", "web"))
        self.assertEqual(impact.unmatched_paths, ())

    def test_nested_lockfile_is_not_root(self) -> None:
        impact = _graph().impact([FileChange(path="vendor/poetry.lock", status=MODIFIED)])
        self.assertFalse(impact.root_invalidated)

    def test_custom_root_configs(self) -> None:
        graph = _graph(root_configs=(".github/workflows/*.yml",))
        impact = graph.impact([FileChange(path=".github/workflows/ci.yml", status=MODIFIED)])
        self.assertTrue(impact.root_invalidated)
        self.assertEqual(len(impact.affected), 4)
        lock = graph.impact([FileChange(path="requirements.lock", status=MODIFIED)])
        self.assertFalse(lock.root_invalidated)

    def test_deleted_root_config_still_invalidates(self) -> None:
        impact = _graph().impact([FileChange(path="pyproject.toml", status=DELETED,
                                             old_path="pyproject.toml")])
        self.assertTrue(impact.root_invalidated)

    def test_invalid_graphs_rejected(self) -> None:
        with self.assertRaisesRegex(TargetGraphError, "unknown"):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])
        with self.assertRaisesRegex(TargetGraphError, "duplicate"):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaisesRegex(TargetGraphError, "weight"):
            TargetGraph([Target("a", (), weight=0)])
        with self.assertRaisesRegex(TargetGraphError, "cycle"):
            TargetGraph([Target("a", (), deps=("b",)), Target("b", (), deps=("a",))])


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing(self) -> None:
        graph = _graph()
        batches = plan_test_batches(graph, ["docs", "web", "api", "core"], max_batch_weight=6)
        self.assertEqual(batches, [
            TestBatch(("core", "docs"), ("pytest tests/core", "make docs"), 6),
            TestBatch(("api", "web"), ("pytest tests/api", "pytest tests/web"), 5),
        ])

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = _graph()
        first = plan_test_batches(graph, ["api", "core", "web", "docs"], 5)
        second = plan_test_batches(graph, ("docs", "web", "core", "api"), 5)
        self.assertEqual(first, second)
        self.assertTrue(all(b.weight <= 5 for b in first))

    def test_ties_broken_by_name(self) -> None:
        targets = {n: Target(n, (), test_command=f"t {n}", weight=2) for n in ("b", "a", "c")}
        batches = plan_test_batches(targets, ["c", "b", "a"], 4)
        self.assertEqual([b.targets for b in batches], [("a", "b"), ("c",)])

    def test_overweight_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(_graph(), ["core", "docs"], 2)
        self.assertEqual([b.targets for b in batches], [("core",), ("docs",)])
        self.assertEqual(batches[0].weight, 5)

    def test_duplicate_commands_merged(self) -> None:
        targets = {
            "x": Target("x", (), test_command="pytest", weight=1),
            "y": Target("y", (), test_command="pytest", weight=1),
        }
        (batch,) = plan_test_batches(targets, ["x", "y"], 10)
        self.assertEqual(batch.commands, ("pytest",))

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(plan_test_batches(_graph(), [], 3), [])
        with self.assertRaises(ValueError):
            plan_test_batches(_graph(), ["core"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(_graph(), ["nope"], 3)

    def test_end_to_end_root_invalidation_plan(self) -> None:
        graph = _graph()
        impact = graph.impact(parse_unified_diff(
            "--- a/pyproject.toml\n+++ b/pyproject.toml\n@@ -1 +1 @@\n-a\n+b\n"
        ))
        batches = plan_test_batches(graph, impact.affected, 100)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].targets, ("core", "api", "web", "docs"))
        self.assertEqual(batches[0].weight, 11)


if __name__ == "__main__":
    unittest.main()
