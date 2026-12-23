import unittest

from repo_ready.affected_targets_l23_a05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    glob_match,
    plan_from_diff,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_a05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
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
@@ -40 +41,0 @@
-gone
"""

ADDED_DIFF = """\
diff --git a/src/api/new.py b/src/api/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/api/new.py
@@ -0,0 +1,3 @@
+a
+b
+c
"""

DELETED_DIFF = """\
diff --git a/src/web/old.js b/src/web/old.js
deleted file mode 100644
index 4444444..0000000
--- a/src/web/old.js
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
"""

RENAMED_DIFF = """\
diff --git a/src/core/a.py b/src/api/b.py
similarity index 90%
rename from src/core/a.py
rename to src/api/b.py
index 5555555..6666666 100644
--- a/src/core/a.py
+++ b/src/api/b.py
@@ -3,3 +3,3 @@
 keep
-before
+after
 keep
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
LcmZQzWMT&Z0DJ%f

literal 0
HcmV?d00001

"""


def single(diff: str):
    changes = parse_unified_diff(diff)
    assert len(changes) == 1, changes
    return changes[0]


class DiffParserTests(unittest.TestCase):
    def test_modified_file_records_exact_line_numbers(self) -> None:
        change = single(MODIFIED_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual((change.old_path, change.new_path), ("src/core/util.py", "src/core/util.py"))
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (10, 4, 10, 5))
        self.assertEqual(first.removed_lines, (11,))
        self.assertEqual(first.added_lines, (11, 12))
        self.assertEqual((second.old_count, second.new_count), (1, 0))
        self.assertEqual(second.removed_lines, (40,))
        self.assertEqual(change.added_ranges, ((11, 12),))
        self.assertEqual(change.removed_ranges, ((11, 11), (40, 40)))

    def test_added_file(self) -> None:
        change = single(ADDED_DIFF)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertEqual(change.added_ranges, ((1, 3),))

    def test_deleted_file(self) -> None:
        change = single(DELETED_DIFF)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/web/old.js")
        self.assertEqual(change.removed_ranges, ((1, 2),))
        self.assertEqual(change.added_ranges, ())

    def test_renamed_file_with_edits(self) -> None:
        change = single(RENAMED_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.paths, ("src/core/a.py", "src/api/b.py"))
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.hunks[0].removed_lines, (4,))
        self.assertEqual(change.hunks[0].added_lines, (4,))

    def test_pure_rename_with_spaces_has_no_hunks(self) -> None:
        change = single(PURE_RENAME_DIFF)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("docs/old name.md", "docs/new name.md"))
        self.assertEqual(change.hunks, ())

    def test_binary_files(self) -> None:
        modified, added = parse_unified_diff(BINARY_DIFF)
        self.assertEqual((modified.status, modified.path, modified.is_binary), (MODIFIED, "assets/logo.png", True))
        self.assertEqual((added.status, added.path, added.is_binary), (ADDED, "assets/icon.png", True))
        self.assertEqual(added.hunks, ())

    def test_multi_file_diff_keeps_order(self) -> None:
        changes = parse_unified_diff(MODIFIED_DIFF + ADDED_DIFF + DELETED_DIFF + RENAMED_DIFF)
        self.assertEqual([c.status for c in changes], [MODIFIED, ADDED, DELETED, RENAMED])

    def test_plain_unified_diff_without_git_header(self) -> None:
        diff = "--- a/lib/x.c\t2024-01-01\n+++ b/lib/x.c\t2024-01-02\n@@ -1 +1 @@\n-a\n+b\n\\ No newline at end of file\n"
        change = single(diff)
        self.assertEqual((change.status, change.path), (MODIFIED, "lib/x.c"))
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_hunk_lines_that_look_like_headers(self) -> None:
        diff = (
            "diff --git a/notes.txt b/notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n--- not a header\n+++ also not a header\n-x\n+y\n"
        )
        change = single(diff)
        self.assertEqual(change.hunks[0].removed_lines, (1, 2))
        self.assertEqual(change.hunks[0].added_lines, (1, 2))

    def test_quoted_paths_are_decoded(self) -> None:
        diff = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            '--- "a/caf\\303\\251.txt"\n+++ "b/caf\\303\\251.txt"\n@@ -1 +1 @@\n-a\n+b\n'
        )
        self.assertEqual(single(diff).path, "caf\u00e9.txt")

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n-b\n")

    def test_hunk_without_file_header_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])


class PathTraversalTests(unittest.TestCase):
    def test_validate_repo_path_rejects_unsafe_paths(self) -> None:
        for path in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/Windows/x", "src\\..\\x", "", "a/\x00b"):
            with self.subTest(path=path), self.assertRaises(PathTraversalError):
                validate_repo_path(path)

    def test_validate_repo_path_accepts_dotted_names(self) -> None:
        for path in ("src/..hidden/x", "a/b..c", ".github/workflows/ci.yml"):
            self.assertEqual(validate_repo_path(path), path)

    def test_parser_rejects_traversal_in_file_headers(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff("--- a/../secret\n+++ b/../secret\n@@ -1 +1 @@\n-a\n+b\n")

    def test_parser_rejects_absolute_rename_target(self) -> None:
        diff = (
            "diff --git a/src/a.py b/src/a.py\nsimilarity index 100%\n"
            "rename from src/a.py\nrename to /etc/cron.d/evil\n"
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_parser_rejects_traversal_in_added_file(self) -> None:
        diff = "--- /dev/null\n+++ b/src/../../outside.py\n@@ -0,0 +1 @@\n+x\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_graph_rejects_traversal_paths(self) -> None:
        graph = TargetGraph([Target("core", ("src/core/**",), "pytest core")])
        with self.assertRaises(PathTraversalError):
            graph.affected_by_paths(["src/core/../../../etc/passwd"])


class GlobMatchTests(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(glob_match("src/core/util.py", "src/core/**"))
        self.assertTrue(glob_match("src/core/deep/x.py", "src/**/*.py"))
        self.assertTrue(glob_match("src/x.py", "src/**/*.py"))
        self.assertTrue(glob_match("docs/a/b.md", "docs/"))
        self.assertTrue(glob_match("src/core", "src/core/**"))
        self.assertFalse(glob_match("src/core/deep/x.py", "src/core/*.py"))
        self.assertFalse(glob_match("src/corex/a.py", "src/core/**"))
        self.assertTrue(glob_match("a1.txt", "a?.txt"))
        self.assertFalse(glob_match("a/b.txt", "a?b.txt"))
        self.assertFalse(glob_match("lib/yarn.lock", "yarn.lock"))


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=3),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("web", ("src/web/**",), "npm test", deps=("api",), weight=4),
            Target("cli", ("src/cli/**",), "pytest tests/cli", deps=("core",), weight=1),
            Target("docs", ("docs/**", "*.md"), "make docs", weight=1),
        ]
    )


class TargetGraphTests(unittest.TestCase):
    def test_transitive_propagation_through_dependents(self) -> None:
        affected = make_graph().affected(parse_unified_diff(MODIFIED_DIFF))
        self.assertEqual(affected.direct, ("core",))
        self.assertEqual(affected.transitive, ("api", "cli", "web"))
        self.assertEqual(affected.all, ("api", "cli", "core", "web"))
        self.assertFalse(affected.invalidated_all)

    def test_leaf_change_only_affects_leaf(self) -> None:
        affected = make_graph().affected_by_paths(["src/web/app.js"])
        self.assertEqual((affected.direct, affected.transitive), (("web",), ()))

    def test_rename_affects_both_old_and_new_owners(self) -> None:
        affected = make_graph().affected(parse_unified_diff(RENAMED_DIFF))
        self.assertEqual(affected.direct, ("api", "core"))
        self.assertEqual(affected.transitive, ("cli", "web"))

    def test_deletion_affects_owner_of_old_path(self) -> None:
        affected = make_graph().affected(parse_unified_diff(DELETED_DIFF))
        self.assertEqual((affected.direct, affected.transitive), (("web",), ()))

    def test_unowned_path_affects_nothing(self) -> None:
        affected = make_graph().affected_by_paths(["scripts/tool.sh"])
        self.assertEqual(affected.all, ())

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        affected = make_graph().affected_by_paths(["poetry.lock", "src/api/x.py"])
        self.assertTrue(affected.invalidated_all)
        self.assertEqual(affected.root_triggers, ("poetry.lock",))
        self.assertEqual(affected.direct, ("api",))
        self.assertEqual(affected.all, ("api", "cli", "core", "docs", "web"))

    def test_nested_lockfile_is_not_a_root_trigger(self) -> None:
        affected = make_graph().affected_by_paths(["src/web/package-lock.json"])
        self.assertFalse(affected.invalidated_all)
        self.assertEqual(affected.all, ("web",))

    def test_custom_root_invalidation_patterns(self) -> None:
        graph = TargetGraph(make_graph().targets.values(), root_invalidation_patterns=(".ci/**",))
        self.assertTrue(graph.affected_by_paths([".ci/config.yml"]).invalidated_all)
        self.assertFalse(graph.affected_by_paths(["pyproject.toml"]).invalidated_all)

    def test_invalid_graphs_are_rejected(self) -> None:
        with self.assertRaisesRegex(TargetGraphError, "unknown"):
            TargetGraph([Target("a", ("a/**",), "t", deps=("missing",))])
        with self.assertRaisesRegex(TargetGraphError, "duplicate"):
            TargetGraph([Target("a", ("a/**",), "t"), Target("a", ("b/**",), "t")])
        with self.assertRaisesRegex(TargetGraphError, "cycle"):
            TargetGraph(
                [
                    Target("a", ("a/**",), "t", deps=("b",)),
                    Target("b", ("b/**",), "t", deps=("a",)),
                ]
            )
        with self.assertRaisesRegex(TargetGraphError, "weight"):
            TargetGraph([Target("a", ("a/**",), "t", weight=0)])


class BatchingTests(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        graph = make_graph()
        batches = plan_test_batches(graph, ["core", "api", "web", "cli", "docs"], max_batch_weight=5)
        self.assertEqual(
            [(b.commands, b.weight) for b in batches],
            [
                (("npm test", "make docs"), 5),
                (("pytest tests/core", "pytest tests/api"), 5),
                (("pytest tests/cli",), 1),
            ],
        )
        self.assertEqual(batches[0].targets, ("docs", "web"))

    def test_batching_is_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["core", "api", "web", "cli", "docs"]
        self.assertEqual(
            plan_test_batches(graph, names, 6),
            plan_test_batches(graph, list(reversed(names)) + ["core"], 6),
        )

    def test_shared_command_runs_once(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "pytest", weight=2),
                Target("b", ("b/**",), "pytest", weight=3),
                Target("c", ("c/**",), "go test ./...", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "c"], max_batch_weight=10)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest", "go test ./..."))
        self.assertEqual(batches[0].targets, ("a", "b", "c"))
        self.assertEqual(batches[0].weight, 4)

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(make_graph(), ["web", "cli"], max_batch_weight=2)
        self.assertEqual([b.commands for b in batches], [("npm test",), ("pytest tests/cli",)])
        self.assertEqual(batches[0].weight, 4)

    def test_empty_plan_and_invalid_inputs(self) -> None:
        graph = make_graph()
        self.assertEqual(plan_test_batches(graph, [], 5), [])
        with self.assertRaises(ValueError):
            plan_test_batches(graph, ["core"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(graph, ["nope"], 5)

    def test_plan_from_diff_end_to_end(self) -> None:
        affected, batches = plan_from_diff(make_graph(), DELETED_DIFF + ADDED_DIFF, max_batch_weight=10)
        self.assertEqual(affected.direct, ("api", "web"))
        self.assertEqual(affected.transitive, ())
        self.assertEqual(batches[0].commands, ("npm test", "pytest tests/api"))


if __name__ == "__main__":
    unittest.main()
