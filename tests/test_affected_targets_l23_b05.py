import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    compute_test_plan,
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
    LineRange,
    PathTraversalError,
    parse_unified_diff,
    validate_path,
)

MODIFIED_DIFF = """\
diff --git a/libs/core/util.py b/libs/core/util.py
index 1111111..2222222 100644
--- a/libs/core/util.py
+++ b/libs/core/util.py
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

ADDED_DIFF = """\
diff --git a/apps/web/new.py b/apps/web/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/apps/web/new.py
@@ -0,0 +1,3 @@
+a
+b
+c
"""

DELETED_DIFF = """\
diff --git a/libs/core/gone.py b/libs/core/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/libs/core/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-a
-b
"""

RENAME_DIFF = """\
diff --git a/libs/core/old_name.py b/apps/web/new_name.py
similarity index 90%
rename from libs/core/old_name.py
rename to apps/web/new_name.py
index 5555555..6666666 100644
--- a/libs/core/old_name.py
+++ b/apps/web/new_name.py
@@ -3,3 +3,3 @@
 keep
-before
+after
 keep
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
LcmZ?wbhEHbP0l+XkK
"""


class DiffParserTests(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFIED_DIFF)
        self.assertEqual(change.path, "libs/core/util.py")
        self.assertEqual(change.status, MODIFIED)
        self.assertIsNone(change.old_path)
        first, second = change.hunks
        self.assertEqual(
            (first.old_start, first.old_count, first.new_start, first.new_count),
            (10, 4, 10, 5),
        )
        self.assertEqual(first.removed, (LineRange(11, 11),))
        self.assertEqual(first.added, (LineRange(11, 12),))
        self.assertEqual((second.old_count, second.new_count), (1, 1))
        self.assertEqual(change.added_lines, (LineRange(11, 12), LineRange(41, 41)))
        self.assertEqual(change.removed_lines, (LineRange(11, 11), LineRange(40, 40)))

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADDED_DIFF)
        self.assertEqual((change.path, change.status), ("apps/web/new.py", ADDED))
        self.assertEqual(change.added_lines, (LineRange(1, 3),))
        self.assertEqual(change.removed_lines, ())

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETED_DIFF)
        self.assertEqual((change.path, change.status), ("libs/core/gone.py", DELETED))
        self.assertEqual(change.removed_lines, (LineRange(1, 2),))
        self.assertEqual(change.paths, ("libs/core/gone.py",))

    def test_renamed_file_with_edits(self) -> None:
        (change,) = parse_unified_diff(RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "libs/core/old_name.py")
        self.assertEqual(change.path, "apps/web/new_name.py")
        self.assertEqual(change.paths, ("libs/core/old_name.py", "apps/web/new_name.py"))
        self.assertEqual(change.added_lines, (LineRange(4, 4),))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse_unified_diff(PURE_RENAME_DIFF)
        self.assertEqual((change.old_path, change.path, change.status), ("docs/a.md", "docs/b.md", RENAMED))
        self.assertEqual(change.hunks, ())

    def test_binary_files(self) -> None:
        modified, added = parse_unified_diff(BINARY_DIFF)
        self.assertTrue(modified.is_binary)
        self.assertEqual((modified.path, modified.status), ("assets/logo.png", MODIFIED))
        self.assertTrue(added.is_binary)
        self.assertEqual((added.path, added.status), ("assets/icon.png", ADDED))
        self.assertEqual(added.hunks, ())

    def test_multiple_files_and_preamble(self) -> None:
        text = "commit abc\nAuthor: someone\n\n" + MODIFIED_DIFF + DELETED_DIFF + ADDED_DIFF
        statuses = [(c.path, c.status) for c in parse_unified_diff(text)]
        self.assertEqual(
            statuses,
            [
                ("libs/core/util.py", MODIFIED),
                ("libs/core/gone.py", DELETED),
                ("apps/web/new.py", ADDED),
            ],
        )

    def test_plain_diff_without_git_header(self) -> None:
        text = "--- a/x.txt\t2024-01-01\n+++ b/x.txt\t2024-01-02\n@@ -1 +1 @@\n-a\n+b\n"
        (change,) = parse_unified_diff(text)
        self.assertEqual((change.path, change.status), ("x.txt", MODIFIED))

    def test_quoted_path_and_no_newline_marker(self) -> None:
        text = (
            'diff --git "a/dir/sp ace.txt" "b/dir/sp ace.txt"\n'
            '--- "a/dir/sp ace.txt"\n'
            '+++ "b/dir/sp ace.txt"\n'
            "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        )
        (change,) = parse_unified_diff(text)
        self.assertEqual(change.path, "dir/sp ace.txt")
        self.assertEqual(change.added_lines, (LineRange(1, 1),))

    def test_truncated_hunk_raises(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(text)


class PathTraversalTests(unittest.TestCase):
    def test_validate_path_rejects_unsafe(self) -> None:
        for bad in ("../etc/passwd", "a/../../b", "/etc/passwd", "C:/x", "\\\\server\\x", "a\\..\\b", ""):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)

    def test_validate_path_accepts_dotted_names(self) -> None:
        self.assertEqual(validate_path("a/..b/c..d/.x"), "a/..b/c..d/.x")

    def test_diff_with_dotdot_segment_fails_closed(self) -> None:
        text = MODIFIED_DIFF + "--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(text)

    def test_absolute_rename_target_rejected(self) -> None:
        text = "diff --git a/x b/y\nrename from x\nrename to /tmp/y\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(text)

    def test_error_is_a_diff_parse_error(self) -> None:
        self.assertTrue(issubclass(PathTraversalError, DiffParseError))

    def test_graph_rejects_unsafe_change_paths(self) -> None:
        graph = TargetGraph([Target("a", ("**",), "pytest")])
        with self.assertRaises(PathTraversalError):
            graph.affected([FileChange("../x", MODIFIED)])


def build_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("libs/core/**",), "pytest tests/core", weight=3),
            Target("api", ("services/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("web", ("apps/web/**",), "pytest tests/web", deps=("api",), weight=4),
            Target("cli", ("apps/cli/**", "bin/*.sh"), "pytest tests/cli", deps=("core",), weight=1),
            Target("docs", ("docs/**/*.md",), "make docs", weight=1),
        ]
    )


class GlobTests(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(glob_match("libs/core/a/b.py", "libs/core/**"))
        self.assertTrue(glob_match("docs/x.md", "docs/**/*.md"))
        self.assertTrue(glob_match("docs/a/b/x.md", "docs/**/*.md"))
        self.assertFalse(glob_match("docs/a/x.txt", "docs/**/*.md"))
        self.assertTrue(glob_match("bin/run.sh", "bin/*.sh"))
        self.assertFalse(glob_match("bin/sub/run.sh", "bin/*.sh"))
        self.assertTrue(glob_match("a1.txt", "a?.txt"))
        self.assertFalse(glob_match("a/b", "a?b"))
        self.assertFalse(glob_match("libs/core.py", "libs/core/**"))


class AffectedTargetsTests(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        result = build_graph().affected(parse_unified_diff(MODIFIED_DIFF))
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli", "web"))
        self.assertEqual(result.all, ("api", "cli", "core", "web"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        result = build_graph().affected(parse_unified_diff(ADDED_DIFF))
        self.assertEqual((result.direct, result.transitive), (("web",), ()))

    def test_deletion_affects_owner(self) -> None:
        result = build_graph().affected(parse_unified_diff(DELETED_DIFF))
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli", "web"))

    def test_rename_affects_source_and_destination(self) -> None:
        result = build_graph().affected(parse_unified_diff(RENAME_DIFF))
        self.assertEqual(result.direct, ("core", "web"))
        self.assertEqual(result.transitive, ("api", "cli"))

    def test_unowned_path_affects_nothing(self) -> None:
        result = build_graph().affected([FileChange("README.txt", MODIFIED)])
        self.assertEqual(result.all, ())

    def test_root_lockfile_invalidates_all(self) -> None:
        text = "--- a/requirements.lock\n+++ b/requirements.lock\n@@ -1 +1 @@\n-a==1\n+a==2\n"
        result = build_graph().affected(parse_unified_diff(text))
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.all, ("api", "cli", "core", "docs", "web"))

    def test_nested_lockfile_is_not_root(self) -> None:
        result = build_graph().affected([FileChange("libs/core/poetry.lock", MODIFIED)])
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("core",))

    def test_custom_root_configs(self) -> None:
        graph = TargetGraph(build_graph().targets.values(), root_configs=(".github/workflows/*.yml",))
        self.assertTrue(graph.affected([FileChange(".github/workflows/ci.yml", MODIFIED)]).root_invalidated)
        self.assertFalse(graph.affected([FileChange("pyproject.toml", MODIFIED)]).root_invalidated)

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "ta", deps=("b",)),
                Target("b", ("b/**",), "tb", deps=("a",)),
            ]
        )
        result = graph.affected([FileChange("a/x", MODIFIED)])
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))

    def test_invalid_graphs_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])


class BatchingTests(unittest.TestCase):
    def test_first_fit_decreasing_batches(self) -> None:
        graph = build_graph()
        batches = plan_test_batches(graph, ["core", "api", "web", "cli", "docs"], max_batch_weight=5)
        self.assertEqual([b.targets for b in batches], [("cli", "web"), ("api", "core"), ("docs",)])
        self.assertEqual([b.weight for b in batches], [5, 5, 1])
        self.assertEqual(batches[0].commands, ("pytest tests/cli", "pytest tests/web"))

    def test_batching_is_order_independent(self) -> None:
        graph = build_graph()
        names = ["core", "api", "web", "cli", "docs"]
        self.assertEqual(
            plan_test_batches(graph, names, 6),
            plan_test_batches(graph, list(reversed(names)) + ["core"], 6),
        )

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(build_graph(), ["web", "cli"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("web",), ("cli",)])

    def test_duplicate_commands_collapsed(self) -> None:
        graph = TargetGraph([Target("a", (), "pytest", weight=1), Target("b", (), "pytest", weight=1)])
        (batch,) = plan_test_batches(graph, ["a", "b"], 10)
        self.assertEqual(batch.commands, ("pytest",))

    def test_empty_and_invalid_limits(self) -> None:
        self.assertEqual(plan_test_batches(build_graph(), [], 3), [])
        with self.assertRaises(ValueError):
            plan_test_batches(build_graph(), ["core"], 0)

    def test_compute_test_plan_end_to_end(self) -> None:
        affected, batches = compute_test_plan(DELETED_DIFF + ADDED_DIFF, build_graph(), 10)
        self.assertEqual(affected.direct, ("core", "web"))
        self.assertEqual([b.targets for b in batches], [("api", "cli", "core", "web")])
        self.assertEqual(batches[0].weight, 10)


if __name__ == "__main__":
    unittest.main()
