"""Tests for repo_ready.diff_hunk_parser_l23_d05 and repo_ready.affected_targets_l23_d05."""

from __future__ import annotations

import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    affected_from_diff,
    compute_affected,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    DiffParseError,
    PathTraversalError,
    parse_unified_diff,
    validate_path,
)

MODIFY = """\
diff --git a/src/core/a.py b/src/core/a.py
index 1111111..2222222 100644
--- a/src/core/a.py
+++ b/src/core/a.py
@@ -10,4 +10,5 @@ def f():
 keep
-old
+new1
+new2
 keep
 keep
"""

ADD = """\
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

DELETE = """\
diff --git a/src/web/gone.py b/src/web/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/src/web/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
"""

RENAME = """\
diff --git a/src/core/old_name.py b/src/web/new_name.py
similarity index 90%
rename from src/core/old_name.py
rename to src/web/new_name.py
index 5555555..6666666 100644
--- a/src/core/old_name.py
+++ b/src/web/new_name.py
@@ -3 +3 @@
-before
+after
"""

PURE_RENAME = """\
diff --git a/docs/a.md b/docs/b.md
similarity index 100%
rename from docs/a.md
rename to docs/b.md
"""

BINARY = """\
diff --git a/assets/logo.png b/assets/logo.png
index 7777777..8888888 100644
Binary files a/assets/logo.png and b/assets/logo.png differ
"""

GIT_BINARY_PATCH = """\
diff --git a/assets/icon.bin b/assets/icon.bin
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


def _graph() -> TargetGraph:
    return TargetGraph([
        Target("core", ("src/core/**",), weight=5, test_command="pytest tests/core"),
        Target("api", ("src/api/**",), deps=("core",), weight=3, test_command="pytest tests/api"),
        Target("web", ("src/web/**",), deps=("api",), weight=2, test_command="pytest tests/web"),
        Target("docs", ("docs/**", "*.md"), weight=1, test_command="mkdocs build"),
        Target("tools", ("scripts/*.sh",), weight=1),
    ])


class TestDiffParser(unittest.TestCase):
    def test_modified_exact_lines(self) -> None:
        (c,) = parse_unified_diff(MODIFY)
        self.assertEqual(c.status, "modified")
        self.assertEqual((c.old_path, c.new_path), ("src/core/a.py", "src/core/a.py"))
        (h,) = c.hunks
        self.assertEqual((h.old_start, h.old_count, h.new_start, h.new_count), (10, 4, 10, 5))
        self.assertEqual(h.old_range, (10, 13))
        self.assertEqual(h.new_range, (10, 14))
        self.assertEqual(h.deleted_lines, (11,))
        self.assertEqual(h.added_lines, (11, 12))
        self.assertEqual(h.section, "def f():")
        self.assertFalse(c.is_binary)

    def test_added_file(self) -> None:
        (c,) = parse_unified_diff(ADD)
        self.assertEqual(c.status, "added")
        self.assertIsNone(c.old_path)
        self.assertEqual(c.path, "src/api/new.py")
        self.assertEqual(c.new_mode, "100644")
        self.assertIsNone(c.hunks[0].old_range)
        self.assertEqual(c.hunks[0].new_range, (1, 3))
        self.assertEqual(c.added_lines, (1, 2, 3))

    def test_deleted_file(self) -> None:
        (c,) = parse_unified_diff(DELETE)
        self.assertEqual(c.status, "deleted")
        self.assertIsNone(c.new_path)
        self.assertEqual(c.path, "src/web/gone.py")
        self.assertEqual(c.deleted_lines, (1, 2))
        self.assertIsNone(c.hunks[0].new_range)

    def test_renamed_with_edit(self) -> None:
        (c,) = parse_unified_diff(RENAME)
        self.assertEqual(c.status, "renamed")
        self.assertEqual(c.old_path, "src/core/old_name.py")
        self.assertEqual(c.new_path, "src/web/new_name.py")
        self.assertEqual(c.similarity, 90)
        self.assertEqual(c.paths, ("src/core/old_name.py", "src/web/new_name.py"))
        self.assertEqual(c.hunks[0].old_range, (3, 3))
        self.assertEqual(c.added_lines, (3,))

    def test_pure_rename_without_hunks(self) -> None:
        (c,) = parse_unified_diff(PURE_RENAME)
        self.assertEqual(c.status, "renamed")
        self.assertEqual(c.similarity, 100)
        self.assertEqual(c.hunks, ())

    def test_binary_markers(self) -> None:
        (c,) = parse_unified_diff(BINARY)
        self.assertTrue(c.is_binary)
        self.assertEqual(c.status, "modified")
        (b,) = parse_unified_diff(GIT_BINARY_PATCH)
        self.assertTrue(b.is_binary)
        self.assertEqual(b.status, "added")
        self.assertEqual(b.hunks, ())

    def test_mode_only_change(self) -> None:
        (c,) = parse_unified_diff(MODE_ONLY)
        self.assertEqual(c.status, "modified")
        self.assertEqual((c.old_mode, c.new_mode), ("100644", "100755"))

    def test_multi_file_order_and_binary_followed_by_text(self) -> None:
        changes = parse_unified_diff(MODIFY + GIT_BINARY_PATCH + ADD + DELETE + RENAME)
        self.assertEqual([c.status for c in changes],
                         ["modified", "added", "added", "deleted", "renamed"])

    def test_plain_unified_diff_without_git_header(self) -> None:
        text = "--- a/x.txt\t2024-01-01\n+++ b/x.txt\t2024-01-02\n@@ -1 +1,2 @@\n x\n+y\n"
        (c,) = parse_unified_diff(text)
        self.assertEqual(c.path, "x.txt")
        self.assertEqual(c.added_lines, (2,))

    def test_no_newline_marker_and_crlf(self) -> None:
        text = MODIFY.replace("+new2\n", "+new2\n\\ No newline at end of file\n").replace("\n", "\r\n")
        (c,) = parse_unified_diff(text)
        self.assertEqual(c.added_lines, (11, 12))

    def test_quoted_paths(self) -> None:
        text = ('diff --git "a/sp ace.txt" "b/sp ace.txt"\n'
                '--- "a/sp ace.txt"\n+++ "b/sp ace.txt"\n@@ -1 +1 @@\n-a\n+b\n')
        (c,) = parse_unified_diff(text)
        self.assertEqual(c.path, "sp ace.txt")

    def test_hunk_count_mismatch_raises(self) -> None:
        bad = MODIFY.replace("@@ -10,4 +10,5 @@", "@@ -10,9 +10,9 @@")
        with self.assertRaises(DiffParseError):
            parse_unified_diff(bad)

    def test_hunk_outside_file_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_unified_diff(None)  # type: ignore[arg-type]


class TestPathTraversal(unittest.TestCase):
    def test_validate_path(self) -> None:
        self.assertEqual(validate_path("src/a..b/c.py"), "src/a..b/c.py")
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "\\x", "C:/x", "a\\..\\b", "", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)

    def test_traversal_in_diff_header(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(MODIFY.replace("src/core/a.py", "../outside.py"))

    def test_absolute_in_plus_line(self) -> None:
        text = "--- /dev/null\n+++ /etc/shadow\n@@ -0,0 +1 @@\n+x\n"
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(text)

    def test_traversal_in_rename_to(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(PURE_RENAME.replace("rename to docs/b.md", "rename to ../b.md"))

    def test_compute_affected_rejects_raw_paths(self) -> None:
        with self.assertRaises(PathTraversalError):
            compute_affected(["src/core/../../etc"], _graph())

    def test_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(PathTraversalError, ValueError))


class TestGlob(unittest.TestCase):
    def test_semantics(self) -> None:
        self.assertTrue(glob_match("src/**", "src/a/b/c.py"))
        self.assertTrue(glob_match("src/**/*.py", "src/c.py"))
        self.assertTrue(glob_match("src/**/*.py", "src/x/y/c.py"))
        self.assertFalse(glob_match("src/*.py", "src/x/c.py"))
        self.assertTrue(glob_match("*.md", "docs/deep/readme.md"))
        self.assertFalse(glob_match("/pyproject.toml", "pkg/pyproject.toml"))
        self.assertTrue(glob_match("/pyproject.toml", "pyproject.toml"))
        self.assertTrue(glob_match("file?.[ch]", "file1.c"))
        self.assertFalse(glob_match("file?.[!ch]", "file1.c"))


class TestAffected(unittest.TestCase):
    def test_direct_and_transitive(self) -> None:
        r = compute_affected(parse_unified_diff(MODIFY), _graph())
        self.assertEqual(r.direct, ("core",))
        self.assertEqual(r.transitive, ("api", "web"))
        self.assertEqual(r.all, ("api", "core", "web"))
        self.assertFalse(r.root_invalidated)

    def test_leaf_change_has_no_dependents(self) -> None:
        r = compute_affected(["src/web/x.py"], _graph())
        self.assertEqual((r.direct, r.transitive), (("web",), ()))

    def test_rename_affects_both_sides(self) -> None:
        r = compute_affected(parse_unified_diff(RENAME), _graph())
        self.assertEqual(r.direct, ("core", "web"))
        self.assertEqual(r.transitive, ("api",))

    def test_deletion_uses_old_path(self) -> None:
        r = compute_affected(parse_unified_diff(DELETE), _graph())
        self.assertEqual(r.direct, ("web",))

    def test_root_invalidation(self) -> None:
        for path in ("requirements.lock", "pyproject.toml", "frontend/yarn.lock",
                     ".github/workflows/ci.yml"):
            with self.subTest(path=path):
                r = compute_affected(["docs/x.md", path], _graph())
                self.assertTrue(r.root_invalidated)
                self.assertEqual(r.root_triggers, (path,))
                self.assertEqual(r.all, _graph().names)
                self.assertEqual(r.direct, ("docs",))
                self.assertNotIn(path, r.unowned_paths)

    def test_nested_pyproject_is_not_root(self) -> None:
        r = compute_affected(["pkg/pyproject.toml"], _graph())
        self.assertFalse(r.root_invalidated)
        self.assertEqual(r.unowned_paths, ("pkg/pyproject.toml",))

    def test_custom_root_globs(self) -> None:
        r = compute_affected(["BUILD.root"], _graph(), root_globs=("BUILD.root",))
        self.assertTrue(r.root_invalidated)
        r = compute_affected(["requirements.lock"], _graph(), root_globs=())
        self.assertFalse(r.root_invalidated)

    def test_reasons(self) -> None:
        r = compute_affected(["src/core/a.py"], _graph())
        self.assertEqual(r.reasons["core"], ("src/core/a.py",))
        self.assertEqual(r.reasons["web"], ("dependency",))

    def test_cycle_tolerated(self) -> None:
        g = TargetGraph([Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))])
        r = compute_affected(["a/x"], g)
        self.assertEqual((r.direct, r.transitive), (("a",), ("b",)))

    def test_graph_validation(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("x",)), Target("a", ("y",))])
        with self.assertRaises(TargetGraphError):
            Target("a", ("x",), weight=0)
        with self.assertRaises(TypeError):
            Target("a", "x")  # type: ignore[arg-type]

    def test_from_mapping(self) -> None:
        g = TargetGraph.from_mapping({"lib": {"globs": ["lib/**"], "weight": 2, "test": "t lib"},
                                      "app": {"globs": ["app/**"], "deps": ["lib"]}})
        r = compute_affected(["lib/a.c"], g)
        self.assertEqual(r.all, ("app", "lib"))
        self.assertEqual(g["app"].command, "test app")


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing(self) -> None:
        g = _graph()
        batches = plan_test_batches(g.names, g, max_batch_weight=6)
        self.assertEqual([b.targets for b in batches],
                         [("core", "docs"), ("api", "web", "tools")])
        self.assertEqual([b.weight for b in batches], [6, 6])
        self.assertEqual(batches[0].commands, ("pytest tests/core", "mkdocs build"))
        self.assertEqual(batches[1].commands[-1], "test tools")

    def test_deterministic_regardless_of_input_order(self) -> None:
        g = _graph()
        a = plan_test_batches(["web", "core", "api", "web"], g, 5)
        b = plan_test_batches(["api", "web", "core"], g, 5)
        self.assertEqual(a, b)
        self.assertEqual([x.targets for x in a], [("core",), ("api", "web")])

    def test_overweight_target_gets_own_batch(self) -> None:
        g = _graph()
        batches = plan_test_batches(["core", "docs"], g, 2)
        self.assertEqual([b.targets for b in batches], [("core",), ("docs",)])

    def test_dedupes_identical_commands(self) -> None:
        g = TargetGraph([Target("a", ("a/**",), test_command="make test"),
                         Target("b", ("b/**",), test_command="make test")])
        (batch,) = plan_test_batches(["a", "b"], g, 10)
        self.assertEqual(batch.commands, ("make test",))

    def test_errors(self) -> None:
        g = _graph()
        with self.assertRaises(ValueError):
            plan_test_batches(["core"], g, 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(["nope"], g, 5)
        with self.assertRaises(TypeError):
            plan_test_batches("core", g, 5)  # type: ignore[arg-type]
        self.assertEqual(plan_test_batches([], g, 5), [])

    def test_end_to_end(self) -> None:
        result, batches = affected_from_diff(MODIFY + BINARY, _graph(), 5)
        self.assertEqual(result.all, ("api", "core", "web"))
        self.assertEqual(result.unowned_paths, ("assets/logo.png",))
        self.assertEqual([b.targets for b in batches], [("core",), ("api", "web")])


if __name__ == "__main__":
    unittest.main()
