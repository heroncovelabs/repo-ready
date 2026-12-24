import itertools
import unittest

from repo_ready.affected_targets_l23_c05 import (
    DependencyCycleError,
    Target,
    TargetGraph,
    compute_affected_targets,
    glob_matches,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_c05 import (
    DiffParseError,
    FileChange,
    PathTraversalError,
    compress_line_ranges,
    parse_unified_diff,
    validate_repo_path,
)

MODIFIED = """\
diff --git a/src/core/engine.py b/src/core/engine.py
index 1111111..2222222 100644
--- a/src/core/engine.py
+++ b/src/core/engine.py
@@ -10,4 +10,5 @@ def run():
     a = 1
-    b = 2
+    b = 3
+    c = 4
     d = 5
     e = 6
@@ -40,3 +41,2 @@ class Engine:
     x = 1
-    y = 2
     z = 3
"""

ADDED = """\
diff --git a/src/api/new_route.py b/src/api/new_route.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/api/new_route.py
@@ -0,0 +1,3 @@
+import os
+
+ROUTE = "/x"
"""

DELETED = """\
diff --git a/src/web/old.py b/src/web/old.py
deleted file mode 100644
index 4444444..0000000
--- a/src/web/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-OLD = 1
-OLDER = 2
"""

RENAMED_PURE = """\
diff --git a/src/core/util.py b/src/api/util.py
similarity index 100%
rename from src/core/util.py
rename to src/api/util.py
"""

RENAMED_EDITED = """\
diff --git a/docs/a.md b/docs/b.md
similarity index 80%
rename from docs/a.md
rename to docs/b.md
index 5555555..6666666 100644
--- a/docs/a.md
+++ b/docs/b.md
@@ -3 +3 @@
-old title
+new title
"""

BINARY = """\
diff --git a/assets/logo.png b/assets/logo.png
index 7777777..8888888 100644
Binary files a/assets/logo.png and b/assets/logo.png differ
diff --git a/assets/new.bin b/assets/new.bin
new file mode 100644
index 0000000..9999999
GIT binary patch
literal 4
LcmZQzWMT#Y01f~L

literal 0
HcmV?d00001

"""

MODE_ONLY = """\
diff --git a/scripts/run.sh b/scripts/run.sh
old mode 100644
new mode 100755
"""

PLAIN = """\
--- lib/a.c\t2024-01-01 00:00:00.000000000 +0000
+++ lib/a.c\t2024-01-02 00:00:00.000000000 +0000
@@ -1,2 +1,2 @@
-int a;
+long a;
 int b;
"""


class TestValidateRepoPath(unittest.TestCase):
    def test_normalizes_relative_paths(self) -> None:
        self.assertEqual(validate_repo_path("./src//a.py"), "src/a.py")
        self.assertEqual(validate_repo_path("src\\b.py"), "src/b.py")

    def test_rejects_traversal_and_absolute_paths(self) -> None:
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/win", "\\\\host\\share", "a/\x00b", "", "./"):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                validate_repo_path(bad)

    def test_error_is_value_error_with_details(self) -> None:
        with self.assertRaises(ValueError) as caught:
            validate_repo_path("a/../b")
        self.assertIsInstance(caught.exception, PathTraversalError)
        self.assertEqual(caught.exception.path, "a/../b")


class TestParseUnifiedDiff(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFIED)
        self.assertEqual(change.status, "modified")
        self.assertEqual((change.old_path, change.new_path), ("src/core/engine.py", "src/core/engine.py"))
        self.assertEqual(len(change.hunks), 2)
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (10, 4, 10, 5))
        self.assertEqual(first.section, "def run():")
        self.assertEqual(first.removed_lines, (11,))
        self.assertEqual(first.added_lines, (11, 12))
        self.assertEqual(first.new_range, (10, 14))
        self.assertEqual(second.removed_lines, (41,))
        self.assertEqual(second.added_lines, ())
        self.assertEqual(change.added_ranges, ((11, 12),))
        self.assertEqual(change.removed_ranges, ((11, 11), (41, 41)))
        self.assertFalse(change.is_binary)

    def test_added_file(self) -> None:
        (change,) = parse_unified_diff(ADDED)
        self.assertEqual(change.status, "added")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.new_path, "src/api/new_route.py")
        self.assertEqual(change.new_mode, "100644")
        self.assertEqual(change.added_ranges, ((1, 3),))
        self.assertIsNone(change.hunks[0].old_range)

    def test_deleted_file(self) -> None:
        (change,) = parse_unified_diff(DELETED)
        self.assertEqual(change.status, "deleted")
        self.assertEqual(change.old_path, "src/web/old.py")
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/web/old.py")
        self.assertEqual(change.removed_ranges, ((1, 2),))
        self.assertEqual(change.added_lines, ())

    def test_pure_rename(self) -> None:
        (change,) = parse_unified_diff(RENAMED_PURE)
        self.assertEqual(change.status, "renamed")
        self.assertEqual((change.old_path, change.new_path), ("src/core/util.py", "src/api/util.py"))
        self.assertEqual(change.similarity, 100)
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.paths, ("src/core/util.py", "src/api/util.py"))

    def test_rename_with_edit_and_single_line_hunk_header(self) -> None:
        (change,) = parse_unified_diff(RENAMED_EDITED)
        self.assertEqual(change.status, "renamed")
        self.assertEqual(change.similarity, 80)
        hunk = change.hunks[0]
        self.assertEqual((hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count), (3, 1, 3, 1))
        self.assertEqual(change.added_lines, (3,))
        self.assertEqual(change.removed_lines, (3,))

    def test_binary_sections(self) -> None:
        modified, added = parse_unified_diff(BINARY)
        self.assertTrue(modified.is_binary)
        self.assertEqual(modified.status, "modified")
        self.assertEqual(modified.hunks, ())
        self.assertTrue(added.is_binary)
        self.assertEqual(added.status, "added")
        self.assertEqual(added.new_path, "assets/new.bin")

    def test_binary_deleted_via_dev_null(self) -> None:
        text = "diff --git a/x.bin b/x.bin\nBinary files a/x.bin and /dev/null differ\n"
        (change,) = parse_unified_diff(text)
        self.assertEqual(change.status, "deleted")
        self.assertTrue(change.is_binary)

    def test_mode_change_only(self) -> None:
        (change,) = parse_unified_diff(MODE_ONLY)
        self.assertEqual(change.status, "modified")
        self.assertEqual((change.old_mode, change.new_mode), ("100644", "100755"))

    def test_plain_diff_with_timestamps(self) -> None:
        (change,) = parse_unified_diff(PLAIN)
        self.assertEqual(change.status, "modified")
        self.assertEqual(change.path, "lib/a.c")
        self.assertEqual(change.added_lines, (1,))

    def test_multi_file_diff_preserves_order(self) -> None:
        changes = parse_unified_diff(MODIFIED + ADDED + DELETED + RENAMED_PURE)
        self.assertEqual([c.status for c in changes], ["modified", "added", "deleted", "renamed"])

    def test_quoted_paths(self) -> None:
        text = (
            'diff --git "a/sp ace/caf\\303\\251.txt" "b/sp ace/caf\\303\\251.txt"\n'
            'index 1..2 100644\n'
            '--- "a/sp ace/caf\\303\\251.txt"\n'
            '+++ "b/sp ace/caf\\303\\251.txt"\n'
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        (change,) = parse_unified_diff(text)
        self.assertEqual(change.path, "sp ace/caf\u00e9.txt")

    def test_no_newline_marker_is_ignored(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-x\n\\ No newline at end of file\n+y\n\\ No newline at end of file\n"
        (change,) = parse_unified_diff(text)
        self.assertEqual((change.removed_lines, change.added_lines), ((1,), (1,)))

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_malformed_hunks_raise(self) -> None:
        short = "--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n"
        extra = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n+c\n"
        orphan = "@@ -1 +1 @@\n-a\n+b\n"
        bad_header = "--- a/f\n+++ b/f\n@@ -x +1 @@\n"
        for text in (short, extra, orphan, bad_header):
            with self.subTest(text=text), self.assertRaises(DiffParseError):
                parse_unified_diff(text)

    def test_path_traversal_rejected_in_every_header(self) -> None:
        diffs = (
            "diff --git a/../evil b/../evil\n",
            "--- a/ok\n+++ b/../../etc/passwd\n@@ -1 +1 @@\n-a\n+b\n",
            "--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/x b/y\nrename from x\nrename to ../y\n",
            "diff --git a/x b/y\ncopy from /abs/x\ncopy to y\n",
        )
        for text in diffs:
            with self.subTest(text=text), self.assertRaises(PathTraversalError):
                parse_unified_diff(text)

    def test_compress_line_ranges(self) -> None:
        self.assertEqual(compress_line_ranges([5, 1, 2, 3, 7, 6, 10]), ((1, 3), (5, 7), (10, 10)))
        self.assertEqual(compress_line_ranges([]), ())


class TestGlobMatches(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/**", "src/a/b/c.py", True),
            ("src/**", "srcx/a.py", False),
            ("src/*.py", "src/a.py", True),
            ("src/*.py", "src/a/b.py", False),
            ("**/*.md", "README.md", True),
            ("**/*.md", "docs/x/y.md", True),
            ("src/**/test_*.py", "src/test_a.py", True),
            ("src/**/test_*.py", "src/x/y/test_a.py", True),
            ("file?.txt", "file1.txt", True),
            ("file?.txt", "file10.txt", False),
            ("lib/[ab].c", "lib/a.c", True),
            ("lib/[!ab].c", "lib/a.c", False),
            ("lib/[!ab].c", "lib/c.c", True),
            ("docs/", "docs/guide/x.md", True),
            ("a.b", "axb", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(glob_matches(pattern, path), expected)

    def test_unsafe_glob_or_path_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            glob_matches("../**", "a")
        with self.assertRaises(PathTraversalError):
            glob_matches("**", "/etc/passwd")


def t(name, globs, deps=(), command=None, weight=1):
    return Target(
        name=name,
        globs=tuple(globs),
        dependencies=tuple(deps),
        test_command=f"pytest tests/{name}" if command is None else command,
        weight=weight,
    )


# core <- api <- web, core <- cli; docs standalone.
TARGETS = (
    t("core", ["src/core/**"], weight=5),
    t("api", ["src/api/**"], ["core"], weight=3),
    t("web", ["src/web/**"], ["api"], weight=4),
    t("cli", ["src/cli/**"], ["core"], weight=2),
    t("docs", ["docs/**", "**/*.md"], weight=1),
)
GRAPH = TargetGraph(TARGETS)


class TestTargetGraph(unittest.TestCase):
    def test_rejects_bad_graphs(self) -> None:
        with self.assertRaises(ValueError):
            TargetGraph((t("a", ["a/**"]), t("a", ["b/**"])))
        with self.assertRaises(ValueError):
            TargetGraph((t("a", ["a/**"], ["missing"]),))
        with self.assertRaises(ValueError):
            TargetGraph((t("a", ["a/**"], weight=0),))
        with self.assertRaises(ValueError):
            TargetGraph((t("a", []),))
        with self.assertRaises(PathTraversalError):
            TargetGraph((t("a", ["../a/**"]),))
        with self.assertRaises(PathTraversalError):
            TargetGraph((t("a", ["a/**"]),), root_invalidation_globs=("/etc/*",))

    def test_cycle_detected(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            TargetGraph((t("a", ["a/**"], ["b"]), t("b", ["b/**"], ["c"]), t("c", ["c/**"], ["a"])))
        self.assertEqual(caught.exception.cycle, ("a", "b", "c", "a"))
        with self.assertRaises(DependencyCycleError):
            TargetGraph((t("a", ["a/**"], ["a"]),))


class TestComputeAffectedTargets(unittest.TestCase):
    def test_leaf_change_is_direct_only(self) -> None:
        result = compute_affected_targets(GRAPH, ["src/web/page.py"])
        self.assertEqual(result.direct, ("web",))
        self.assertEqual(result.transitive, ())
        self.assertFalse(result.root_invalidated)

    def test_transitive_propagation(self) -> None:
        result = compute_affected_targets(GRAPH, parse_unified_diff(MODIFIED))
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli", "web"))
        self.assertEqual(result.all, ("api", "cli", "core", "web"))

    def test_mid_graph_change(self) -> None:
        result = compute_affected_targets(GRAPH, parse_unified_diff(ADDED))
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("web",))

    def test_deletion_uses_old_path(self) -> None:
        result = compute_affected_targets(GRAPH, parse_unified_diff(DELETED))
        self.assertEqual(result.direct, ("web",))

    def test_rename_affects_both_sides(self) -> None:
        result = compute_affected_targets(GRAPH, parse_unified_diff(RENAMED_PURE))
        self.assertEqual(result.direct, ("api", "core"))
        self.assertEqual(result.transitive, ("cli", "web"))

    def test_multiple_owners_and_unmatched(self) -> None:
        result = compute_affected_targets(GRAPH, ["src/cli/README.md", "tools/x.sh"])
        self.assertEqual(result.direct, ("cli", "docs"))
        self.assertEqual(result.unmatched_paths, ("tools/x.sh",))
        self.assertIn(("src/cli/README.md", ("cli", "docs")), result.owners)

    def test_root_invalidation(self) -> None:
        for path in ("requirements.lock", "pyproject.toml", "package-lock.json"):
            with self.subTest(path=path):
                result = compute_affected_targets(GRAPH, ["src/web/a.py", path])
                self.assertTrue(result.root_invalidated)
                self.assertEqual(result.root_triggers, (path,))
                self.assertEqual(result.all, GRAPH.names)
                self.assertEqual(result.unmatched_paths, ())

    def test_nested_lockfile_is_not_root(self) -> None:
        result = compute_affected_targets(GRAPH, ["src/web/package-lock.json"])
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("web",))

    def test_custom_root_globs(self) -> None:
        graph = TargetGraph(TARGETS, root_invalidation_globs=("config/**",))
        self.assertTrue(compute_affected_targets(graph, ["config/ci.yml"]).root_invalidated)
        self.assertFalse(compute_affected_targets(graph, ["pyproject.toml"]).root_invalidated)

    def test_no_changes(self) -> None:
        result = compute_affected_targets(GRAPH, [])
        self.assertEqual((result.direct, result.transitive, result.root_invalidated), ((), (), False))

    def test_deterministic_regardless_of_order(self) -> None:
        paths = ["src/core/a.py", "docs/x.md", "src/cli/b.py"]
        expected = compute_affected_targets(GRAPH, paths)
        for perm in itertools.permutations(paths):
            reordered = TargetGraph(tuple(reversed(TARGETS)))
            self.assertEqual(compute_affected_targets(reordered, perm).all, expected.all)
            self.assertEqual(compute_affected_targets(GRAPH, perm), expected)

    def test_path_traversal_rejected(self) -> None:
        for bad in ("../outside.py", "/abs/path.py", "src/../../x"):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                compute_affected_targets(GRAPH, [bad])
        forged = FileChange(status="modified", old_path="../x", new_path="../x")
        with self.assertRaises(PathTraversalError):
            compute_affected_targets(GRAPH, [forged])

    def test_rejects_unknown_change_types(self) -> None:
        with self.assertRaises(TypeError):
            compute_affected_targets(GRAPH, [42])  # type: ignore[list-item]


class TestPlanTestBatches(unittest.TestCase):
    def test_first_fit_decreasing(self) -> None:
        affected = compute_affected_targets(GRAPH, ["pyproject.toml"])
        batches = plan_test_batches(GRAPH, affected, max_batch_weight=6)
        # weights: core 5, web 4, api 3, cli 2, docs 1
        self.assertEqual([b.targets for b in batches], [("core", "docs"), ("cli", "web"), ("api",)])
        self.assertEqual([b.weight for b in batches], [6, 6, 3])
        self.assertEqual([b.index for b in batches], [0, 1, 2])
        self.assertEqual(batches[0].commands, ("pytest tests/core", "pytest tests/docs"))
        self.assertTrue(all(b.weight <= 6 for b in batches))

    def test_heavy_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(GRAPH, ["core", "docs"], max_batch_weight=3)
        self.assertEqual([(b.targets, b.weight) for b in batches], [(("core",), 5), (("docs",), 1)])

    def test_single_batch_when_capacity_allows(self) -> None:
        batches = plan_test_batches(GRAPH, ["api", "web"], max_batch_weight=100)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest tests/web", "pytest tests/api"))

    def test_shared_commands_run_once(self) -> None:
        graph = TargetGraph((
            t("a", ["a/**"], command="pytest tests/unit", weight=2),
            t("b", ["b/**"], command="pytest tests/unit", weight=3),
            t("c", ["c/**"], command="", weight=9),
        ))
        batches = plan_test_batches(graph, ["a", "b", "c"], max_batch_weight=10)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest tests/unit",))
        self.assertEqual(batches[0].targets, ("a", "b"))
        self.assertEqual(batches[0].weight, 3)

    def test_ties_broken_by_command(self) -> None:
        graph = TargetGraph(tuple(t(n, [f"{n}/**"], weight=2) for n in ("z", "m", "a")))
        batches = plan_test_batches(graph, ["z", "m", "a"], max_batch_weight=4)
        self.assertEqual([b.targets for b in batches], [("a", "m"), ("z",)])

    def test_deterministic_and_empty(self) -> None:
        names = ["web", "cli", "api", "core"]
        expected = plan_test_batches(GRAPH, names, 7)
        for perm in itertools.permutations(names):
            self.assertEqual(plan_test_batches(GRAPH, perm, 7), expected)
        self.assertEqual(plan_test_batches(GRAPH, [], 5), ())

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(GRAPH, ["core"], 0)
        with self.assertRaises(ValueError):
            plan_test_batches(GRAPH, ["nope"], 5)


if __name__ == "__main__":
    unittest.main()
