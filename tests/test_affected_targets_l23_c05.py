import textwrap
import unittest

from repo_ready.affected_targets_l23_c05 import (
    CommandBatch,
    Target,
    TargetGraph,
    TargetGraphError,
    affected_from_diff,
    compute_impact,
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
    validate_repo_path,
)


def parse(text: str) -> tuple[FileChange, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("libs/core/**",), test_command="pytest libs/core", weight=3),
            Target("api", ("services/api/**",), deps=("core",), test_command="pytest services/api", weight=5),
            Target("web", ("apps/web/**", "*.md"), deps=("api",), test_command="npm test", weight=2),
            Target("docs", ("docs/**",), weight=1),
        ],
        root_globs=("requirements.lock", "pyproject.toml"),
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -3,4 +3,5 @@ def main():
             keep
            -old one
            -old two
            +new one
            +new two
            +new three
             keep
            @@ -20 +21 @@
            -x
            +y
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/app.py")
        self.assertIsNone(change.old_path)
        first, second = change.hunks
        self.assertEqual((first.old_range, first.new_range), ((3, 6), (3, 7)))
        self.assertEqual(first.removed_lines, (4, 5))
        self.assertEqual(first.added_lines, (4, 5, 6))
        self.assertEqual((second.old_range, second.new_range), ((20, 20), (21, 21)))
        self.assertEqual(change.added_ranges, ((4, 6), (21, 21)))
        self.assertEqual(change.removed_ranges, ((4, 5), (20, 20)))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            \\ No newline at end of file
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "new.py")
        self.assertIsNone(change.hunks[0].old_range)
        self.assertEqual(change.added_lines, (1, 2))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -a
            -b
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "gone.py")
        self.assertEqual(change.removed_lines, (1, 2))
        self.assertIsNone(change.hunks[0].new_range)

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/old/name.py b/new/name.py
            similarity index 100%
            rename from old/name.py
            rename to new/name.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.path), ("old/name.py", "new/name.py"))
        self.assertEqual(change.similarity, 100)
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.touched_paths, ("new/name.py", "old/name.py"))

    def test_rename_with_edits(self) -> None:
        (change,) = parse(
            """
            diff --git a/a.py b/b.py
            similarity index 80%
            rename from a.py
            rename to b.py
            --- a/a.py
            +++ b/b.py
            @@ -1 +1 @@
            -x
            +y
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "a.py")
        self.assertEqual(change.added_lines, (1,))

    def test_binary_and_quoted_paths(self) -> None:
        changes = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            new file mode 100644
            index 0000000..1234567
            Binary files /dev/null and b/img/logo.png differ
            diff --git "a/dir/caf\\303\\251 x.txt" "b/dir/caf\\303\\251 x.txt"
            index 1..2 100644
            --- "a/dir/caf\\303\\251 x.txt"
            +++ "b/dir/caf\\303\\251 x.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        binary, quoted = changes
        self.assertEqual((binary.status, binary.path, binary.is_binary), (ADDED, "img/logo.png", True))
        self.assertEqual(binary.hunks, ())
        self.assertEqual((quoted.status, quoted.path), (MODIFIED, "dir/café x.txt"))

    def test_hunk_body_lines_resembling_headers(self) -> None:
        (change,) = parse(
            """
            --- a/notes.txt
            +++ b/notes.txt
            @@ -1 +1 @@
            --- a/fake
            ++++ b/fake
            """
        )
        self.assertEqual(change.path, "notes.txt")
        self.assertEqual((change.removed_lines, change.added_lines), ((1,), (1,)))

    def test_preamble_ignored_and_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("commit message only\n"), ())

    def test_truncated_or_malformed_hunk_fails(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1,3 +1,3 @@
                 a
                """
            )
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1 +1 @@
                *garbage
                """
            )


class TestPathTraversal(unittest.TestCase):
    def test_validate_repo_path(self) -> None:
        self.assertEqual(validate_repo_path("./src//a.py"), "src/a.py")
        for bad in ("", "../etc/passwd", "src/../../x", "/etc/passwd", "C:/win.ini", "a\\..\\b", "a\x00b"):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_repo_path(bad)

    def test_diff_with_traversal_paths_fails_closed(self) -> None:
        diffs = (
            """
            --- a/../outside.py
            +++ b/../outside.py
            @@ -1 +1 @@
            -a
            +b
            """,
            """
            --- /etc/passwd
            +++ /etc/passwd
            @@ -1 +1 @@
            -a
            +b
            """,
            """
            diff --git a/safe.py b/safe.py
            similarity index 100%
            rename from safe.py
            rename to ../../escape.py
            """,
        )
        for diff in diffs:
            with self.subTest(diff=diff), self.assertRaises(PathTraversalError):
                parse(diff)

    def test_compute_impact_revalidates_hand_built_changes(self) -> None:
        with self.assertRaises(PathTraversalError):
            compute_impact([FileChange(status=MODIFIED, path="../x.py")], make_graph())


class TestGlobAndGraph(unittest.TestCase):
    def test_glob_match(self) -> None:
        self.assertTrue(glob_match("libs/core/**", "libs/core/a/b.py"))
        self.assertTrue(glob_match("**/*.py", "a.py"))
        self.assertTrue(glob_match("**/*.py", "x/y/a.py"))
        self.assertTrue(glob_match("src/?.py", "src/a.py"))
        self.assertFalse(glob_match("*.md", "docs/readme.md"))
        self.assertFalse(glob_match("src/*.py", "src/sub/a.py"))
        self.assertFalse(glob_match("a.py", "a.pyc"))

    def test_invalid_graphs_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), deps=("b",)), Target("b", (), deps=("a",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), weight=0)])

    def test_direct_and_transitive_propagation(self) -> None:
        report = compute_impact([FileChange(status=MODIFIED, path="libs/core/util.py")], make_graph())
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "web"))
        self.assertEqual(report.invalidated, ())
        self.assertFalse(report.root_invalidated)
        self.assertEqual(report.affected, ("api", "core", "web"))

    def test_leaf_change_has_no_transitive_targets(self) -> None:
        report = compute_impact([FileChange(status=ADDED, path="apps/web/x.ts")], make_graph())
        self.assertEqual((report.direct, report.transitive), (("web",), ()))

    def test_rename_affects_both_sides(self) -> None:
        change = FileChange(status=RENAMED, path="docs/moved.py", old_path="services/api/h.py")
        report = compute_impact([change], make_graph())
        self.assertEqual(report.direct, ("api", "docs"))
        self.assertEqual(report.transitive, ("web",))

    def test_deletion_affects_owner(self) -> None:
        report = affected_from_diff(
            textwrap.dedent(
                """\
                diff --git a/libs/core/old.py b/libs/core/old.py
                deleted file mode 100644
                --- a/libs/core/old.py
                +++ /dev/null
                @@ -1 +0,0 @@
                -x
                """
            ),
            make_graph(),
        )
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.affected, ("api", "core", "web"))

    def test_root_config_invalidates_all_targets(self) -> None:
        changes = [
            FileChange(status=MODIFIED, path="requirements.lock"),
            FileChange(status=MODIFIED, path="apps/web/a.ts"),
        ]
        report = compute_impact(changes, make_graph())
        self.assertTrue(report.root_invalidated)
        self.assertEqual(report.root_triggers, ("requirements.lock",))
        self.assertEqual(report.direct, ("web",))
        self.assertEqual(report.invalidated, ("api", "core", "docs"))
        self.assertEqual(report.affected, ("api", "core", "docs", "web"))

    def test_nested_lockfile_is_not_root_config(self) -> None:
        report = compute_impact([FileChange(status=MODIFIED, path="vendor/requirements.lock")], make_graph())
        self.assertFalse(report.root_invalidated)
        self.assertEqual(report.unmatched_paths, ("vendor/requirements.lock",))
        self.assertEqual(report.affected, ())


class TestPlanBatches(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = TargetGraph(
            [
                Target("a", ("a/**",), test_command="test a", weight=6),
                Target("b", ("b/**",), test_command="test b", weight=4),
                Target("c", ("c/**",), test_command="test c", weight=3),
                Target("d", ("d/**",), test_command="test d", weight=3),
                Target("e", ("e/**",), test_command="test shared", weight=2),
                Target("f", ("f/**",), test_command="test shared", weight=1),
                Target("huge", ("h/**",), test_command="test huge", weight=50),
                Target("lib", ("lib/**",)),
            ]
        )

    def test_first_fit_decreasing_is_deterministic(self) -> None:
        names = ["f", "d", "c", "b", "a", "e", "lib"]
        plan = plan_test_batches(names, self.graph, max_batch_weight=10)
        self.assertEqual(
            plan,
            (
                CommandBatch(commands=("test a", "test b"), targets=("a", "b"), weight=10),
                CommandBatch(
                    commands=("test c", "test d", "test shared"), targets=("c", "d", "e", "f"), weight=8
                ),
            ),
        )
        self.assertEqual(plan_test_batches(reversed(names), self.graph, 10), plan)

    def test_shared_command_runs_once(self) -> None:
        (batch,) = plan_test_batches(["e", "f"], self.graph, max_batch_weight=10)
        self.assertEqual((batch.commands, batch.targets, batch.weight), (("test shared",), ("e", "f"), 2))

    def test_oversized_target_gets_own_batch(self) -> None:
        plan = plan_test_batches(["huge", "c"], self.graph, max_batch_weight=10)
        self.assertEqual([batch.commands for batch in plan], [("test huge",), ("test c",)])
        self.assertEqual(plan[0].weight, 50)

    def test_empty_and_invalid_inputs(self) -> None:
        self.assertEqual(plan_test_batches([], self.graph, 5), ())
        self.assertEqual(plan_test_batches(["lib"], self.graph, 5), ())
        with self.assertRaises(ValueError):
            plan_test_batches(["a"], self.graph, 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(["nope"], self.graph, 5)

    def test_end_to_end_plan_from_diff(self) -> None:
        report = affected_from_diff(
            "--- a/libs/core/x.py\n+++ b/libs/core/x.py\n@@ -1 +1 @@\n-a\n+b\n", make_graph()
        )
        plan = plan_test_batches(report.affected, make_graph(), max_batch_weight=8)
        self.assertEqual(
            [batch.commands for batch in plan],
            [("pytest services/api", "pytest libs/core"), ("npm test",)],
        )


if __name__ == "__main__":
    unittest.main()
