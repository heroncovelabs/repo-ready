import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    match_glob,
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
+--- not a header
 context
 context
@@ -40 +41,0 @@
-removed
"""

ADD_DELETE_DIFF = """\
diff --git a/app/new.py b/app/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/app/new.py
@@ -0,0 +1,2 @@
+one
+two
diff --git a/svc/gone.py b/svc/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/svc/gone.py
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
"""

RENAME_DIFF = """\
diff --git a/lib/old_name.py b/app/new_name.py
similarity index 90%
rename from lib/old_name.py
rename to app/new_name.py
index 5555555..6666666 100644
--- a/lib/old_name.py
+++ b/app/new_name.py
@@ -1 +1 @@
-x = 1
+x = 2
\\ No newline at end of file
"""

PURE_RENAME_DIFF = """\
diff --git a/docs/a b.md b/docs/c d.md
similarity index 100%
rename from docs/a b.md
rename to docs/c d.md
"""

BINARY_DIFF = """\
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..7777777
Binary files /dev/null and b/assets/logo.png differ
diff --git a/assets/icon.png b/assets/icon.png
index 8888888..9999999 100644
GIT binary patch
literal 4
LcmZQzWMT#Y01f~L

"""


def _graph(**kwargs):
    targets = [
        Target("core", ("lib/core/**",), "pytest tests/core", weight=3),
        Target("lib", ("lib/*.py",), "pytest tests/lib", deps=("core",), weight=2),
        Target("svc", ("svc/**",), "pytest tests/svc", deps=("lib",), weight=4),
        Target("app", ("app/**",), "pytest tests/app", deps=("svc",), weight=1),
        Target("docs", ("docs/**/*.md",), "make docs", weight=1),
    ]
    return TargetGraph(targets, **kwargs)


def _change(path):
    return FileChange(status=MODIFIED, old_path=path, new_path=path)


class TestDiffParser(unittest.TestCase):
    def test_modified_file_has_exact_line_ranges(self):
        (change,) = parse_unified_diff(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "lib/core/util.py")
        first, second = change.hunks
        self.assertEqual((first.old_range, first.new_range), ((10, 13), (10, 14)))
        self.assertEqual(first.section, "def helper():")
        self.assertEqual(first.removed_lines, (11,))
        self.assertEqual(first.added_lines, (11, 12))
        self.assertEqual((second.old_start, second.old_count), (40, 1))
        self.assertIsNone(second.new_range)
        self.assertEqual(second.removed_lines, (40,))

    def test_added_and_deleted_files(self):
        added, deleted = parse_unified_diff(ADD_DELETE_DIFF)
        self.assertEqual((added.status, added.old_path, added.new_path), (ADDED, None, "app/new.py"))
        self.assertIsNone(added.hunks[0].old_range)
        self.assertEqual(added.hunks[0].added_lines, (1, 2))
        self.assertEqual((deleted.status, deleted.old_path, deleted.new_path), (DELETED, "svc/gone.py", None))
        self.assertEqual(deleted.path, "svc/gone.py")
        self.assertEqual(deleted.hunks[0].removed_lines, (1, 2, 3))

    def test_rename_with_edits(self):
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("lib/old_name.py", "app/new_name.py"))
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.touched_paths, ("lib/old_name.py", "app/new_name.py"))
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_pure_rename_with_spaces(self):
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("docs/a b.md", "docs/c d.md"))
        self.assertEqual(change.hunks, ())

    def test_binary_files(self):
        new_bin, mod_bin = parse_unified_diff(BINARY_DIFF)
        self.assertTrue(new_bin.is_binary and mod_bin.is_binary)
        self.assertEqual((new_bin.status, new_bin.new_path), (ADDED, "assets/logo.png"))
        self.assertEqual((mod_bin.status, mod_bin.path), (MODIFIED, "assets/icon.png"))

    def test_quoted_header_and_plain_unified_diff(self):
        quoted = 'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\nindex 1..2 100644\n'
        self.assertEqual(parse_unified_diff(quoted)[0].path, "caf\u00e9.txt")
        plain = "--- a.txt\t2024-01-01\n+++ a.txt\t2024-01-02\n@@ -1 +1 @@\n-x\n+y\n"
        (change,) = parse_unified_diff(plain)
        self.assertEqual((change.status, change.path), (MODIFIED, "a.txt"))

    def test_preamble_ignored_and_empty_diff(self):
        self.assertEqual(parse_unified_diff(""), [])
        text = "commit abc\nAuthor: someone\n\n" + MODIFY_DIFF
        self.assertEqual(len(parse_unified_diff(text)), 1)

    def test_truncated_hunk_is_rejected(self):
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n x\n")

    def test_path_traversal_rejected(self):
        bad_diffs = [
            "diff --git a/../etc/passwd b/../etc/passwd\nindex 1..2 100644\n",
            "--- a/ok.txt\n+++ b/lib/../../escape.txt\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/x b/y\nrename from x\nrename to /abs/y\n",
            "--- /etc/hosts\n+++ /etc/hosts\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/C:/win.txt b/C:/win.txt\nindex 1..2 100644\n",
        ]
        for text in bad_diffs:
            with self.subTest(text=text), self.assertRaises(PathTraversalError):
                parse_unified_diff(text)

    def test_path_traversal_error_is_dedicated(self):
        self.assertTrue(issubclass(PathTraversalError, DiffParseError))
        self.assertIsNot(PathTraversalError, DiffParseError)


class TestGlobMatcher(unittest.TestCase):
    def test_glob_semantics(self):
        self.assertTrue(match_glob("lib/core/a/b.py", "lib/core/**"))
        self.assertTrue(match_glob("docs/x.md", "docs/**/*.md"))
        self.assertTrue(match_glob("docs/a/b/x.md", "docs/**/*.md"))
        self.assertTrue(match_glob("lib/x.py", "lib/*.py"))
        self.assertFalse(match_glob("lib/core/x.py", "lib/*.py"))
        self.assertFalse(match_glob("sub/poetry.lock", "poetry.lock"))
        self.assertTrue(match_glob("requirements-dev.txt", "requirements*.txt"))
        self.assertFalse(match_glob("libXpy", "lib.py"))


class TestAffectedTargets(unittest.TestCase):
    def test_direct_and_transitive_propagation(self):
        result = _graph().affected([_change("lib/core/util.py")])
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("app", "lib", "svc"))
        self.assertEqual(result.affected, ("app", "core", "lib", "svc"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_transitive(self):
        result = _graph().affected([_change("app/main.py")])
        self.assertEqual((result.direct, result.transitive), (("app",), ()))

    def test_rename_affects_both_sides(self):
        result = _graph().affected(parse_unified_diff(RENAME_DIFF))
        self.assertEqual(result.direct, ("app", "lib"))
        self.assertEqual(result.transitive, ("svc",))

    def test_deletion_affects_old_owner(self):
        result = _graph().affected(parse_unified_diff(ADD_DELETE_DIFF))
        self.assertEqual(result.direct, ("app", "svc"))
        self.assertEqual(result.transitive, ())

    def test_unowned_path_affects_nothing(self):
        result = _graph().affected([_change("README.md")])
        self.assertEqual(result.affected, ())

    def test_root_config_invalidates_all_targets(self):
        for root in ("poetry.lock", "pyproject.toml", "requirements-dev.txt"):
            with self.subTest(root=root):
                result = _graph().affected([_change("app/main.py"), _change(root)])
                self.assertTrue(result.root_invalidated)
                self.assertEqual(result.root_triggers, (root,))
                self.assertEqual(result.direct, ("app",))
                self.assertEqual(result.affected, ("app", "core", "docs", "lib", "svc"))

    def test_nested_lockfile_is_not_root(self):
        result = _graph().affected([_change("svc/poetry.lock")])
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.affected, ("app", "svc"))

    def test_custom_root_globs(self):
        graph = _graph(root_globs=("build/config/**",))
        self.assertTrue(graph.affected([_change("build/config/x.yml")]).root_invalidated)
        self.assertFalse(graph.affected([_change("poetry.lock")]).root_invalidated)

    def test_unsafe_change_objects_rejected(self):
        for path in ("../secrets", "/abs/path", "lib/../../x"):
            with self.subTest(path=path), self.assertRaises(PathTraversalError):
                _graph().affected([_change(path)])

    def test_invalid_graphs_rejected(self):
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])

    def test_dependency_cycle_terminates(self):
        graph = TargetGraph([
            Target("a", ("a/**",), "ta", deps=("b",)),
            Target("b", ("b/**",), "tb", deps=("a",)),
        ])
        result = graph.affected([_change("a/x")])
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_batches(self):
        graph = _graph()
        batches = plan_test_batches(graph, ["app", "core", "lib", "svc", "docs"], max_batch_weight=5)
        self.assertEqual(
            batches,
            [
                TestBatch(("svc", "app"), 5, ("pytest tests/svc", "pytest tests/app")),
                TestBatch(("core", "lib"), 5, ("pytest tests/core", "pytest tests/lib")),
                TestBatch(("docs",), 1, ("make docs",)),
            ],
        )

    def test_batching_is_order_independent(self):
        graph = _graph()
        names = ["docs", "svc", "lib", "core", "app"]
        expected = plan_test_batches(graph, names, 6)
        self.assertEqual(plan_test_batches(graph, reversed(names), 6), expected)
        self.assertEqual(sum(batch.weight for batch in expected), 11)
        self.assertTrue(all(batch.weight <= 6 for batch in expected))

    def test_oversized_target_gets_own_batch(self):
        batches = plan_test_batches(_graph(), ["svc", "app"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("svc",), ("app",)])
        self.assertEqual(batches[0].weight, 4)

    def test_duplicate_commands_collapsed(self):
        graph = TargetGraph([
            Target("a", (), "pytest", weight=1),
            Target("b", (), "pytest", weight=1),
        ])
        (batch,) = plan_test_batches(graph, ["a", "b"], 10)
        self.assertEqual((batch.targets, batch.commands), (("a", "b"), ("pytest",)))

    def test_end_to_end_plan(self):
        graph = _graph()
        result = graph.affected(parse_unified_diff(MODIFY_DIFF))
        batches = plan_test_batches(graph, result.affected, max_batch_weight=10)
        self.assertEqual([b.targets for b in batches], [("svc", "core", "lib", "app")])

    def test_invalid_batch_parameters(self):
        with self.assertRaises(TargetGraphError):
            plan_test_batches(_graph(), ["app"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(_graph(), ["nope"], 5)
        self.assertEqual(plan_test_batches(_graph(), [], 5), [])


if __name__ == "__main__":
    unittest.main()
