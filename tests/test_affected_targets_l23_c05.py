import textwrap
import unittest

from repo_ready.affected_targets_l23_c05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    match_glob,
    plan_from_diff,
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


def parse(text: str) -> tuple[FileChange, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=3),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("cli", ("src/cli/*.py",), "pytest tests/cli", deps=("api",)),
            Target("docs", ("docs/**/*.md",), "make docs", weight=1),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/x.py b/src/core/x.py
            index 1111111..2222222 100644
            --- a/src/core/x.py
            +++ b/src/core/x.py
            @@ -10,4 +10,5 @@ def f():
             keep
            -old one
            +new one
            +new two
             keep
            -- looks like a header but is a removed line
            +++ looks like a header but is an added line
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.old_path, "src/core/x.py")
        self.assertEqual(change.new_path, "src/core/x.py")
        (hunk,) = change.hunks
        self.assertEqual((hunk.old_start, hunk.old_count), (10, 4))
        self.assertEqual((hunk.new_start, hunk.new_count), (10, 5))
        self.assertEqual(hunk.old_range, range(10, 14))
        self.assertEqual(hunk.new_range, range(10, 15))
        self.assertEqual(hunk.removed_lines, (11, 13))
        self.assertEqual(hunk.added_lines, (11, 12, 14))
        self.assertFalse(change.is_binary)

    def test_multiple_hunks_and_implicit_counts(self) -> None:
        (change,) = parse(
            """
            --- a/a.txt
            +++ b/a.txt
            @@ -1 +1 @@
            -a
            +b
            \\ No newline at end of file
            @@ -20,0 +21,2 @@
            +c
            +d
            """
        )
        first, second = change.hunks
        self.assertEqual((first.removed_lines, first.added_lines), ((1,), (1,)))
        self.assertEqual(second.old_range, range(20, 20))
        self.assertEqual(second.added_lines, (21, 22))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            index 0000000..1111111
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.paths, ("new.py",))
        self.assertEqual(change.hunks[0].added_lines, (1, 2))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/gone.py b/src/api/gone.py
            deleted file mode 100644
            index 1111111..0000000
            --- a/src/api/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -one
            -two
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/api/gone.py")
        self.assertEqual(change.hunks[0].removed_lines, (1, 2))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/old.py b/src/cli/new.py
            similarity index 100%
            rename from src/core/old.py
            rename to src/cli/new.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "src/core/old.py")
        self.assertEqual(change.new_path, "src/cli/new.py")
        self.assertEqual(change.paths, ("src/core/old.py", "src/cli/new.py"))
        self.assertEqual(change.hunks, ())

    def test_rename_with_edits_and_quoted_paths(self) -> None:
        (change,) = parse(
            r"""
            diff --git "a/docs/old name.md" "b/docs/new\303\251.md"
            similarity index 90%
            rename from "docs/old name.md"
            rename to "docs/new\303\251.md"
            --- "a/docs/old name.md"
            +++ "b/docs/new\303\251.md"
            @@ -3 +3 @@
            -x
            +y
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "docs/old name.md")
        self.assertEqual(change.new_path, "docs/new\u00e9.md")
        self.assertEqual(change.hunks[0].added_lines, (3,))

    def test_binary_files(self) -> None:
        added, modified = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            new file mode 100644
            index 0000000..1111111
            Binary files /dev/null and b/img/logo.png differ
            diff --git a/img/icon.png b/img/icon.png
            index 1111111..2222222 100644
            GIT binary patch
            literal 4
            LcmZQzWMT#Y01f~L
            """
        )
        self.assertEqual((added.status, added.is_binary), (ADDED, True))
        self.assertEqual(added.new_path, "img/logo.png")
        self.assertEqual((modified.status, modified.is_binary), (MODIFIED, True))
        self.assertEqual(modified.hunks, ())

    def test_mode_change_and_plain_diff_timestamps(self) -> None:
        plain, mode_only = parse(
            """
            --- a/x.txt\t2024-01-01 00:00:00
            +++ b/x.txt\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -a
            +b
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual((mode_only.status, mode_only.path), (MODIFIED, "run.sh"))
        self.assertEqual((plain.status, plain.path), (MODIFIED, "x.txt"))

    def test_malformed_hunks_raise(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x
                +++ b/x
                @@ -1,3 +1,3 @@
                 only one line
                """
            )
        with self.assertRaises(DiffParseError):
            parse("--- a/x\n+++ b/x\n@@ bogus @@\n")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class TestPathTraversal(unittest.TestCase):
    def test_validate_path(self) -> None:
        self.assertEqual(validate_path("src/a..b/c.py"), "src/a..b/c.py")
        for bad in ("", "../x", "a/../../x", "a\\..\\x", "/etc/passwd", "\\x", "C:/x"):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)

    def test_parser_rejects_dotdot_segments(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/../secret b/../secret
                --- a/../secret
                +++ b/../secret
                @@ -1 +1 @@
                -a
                +b
                """
            )

    def test_parser_rejects_absolute_paths(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                --- /etc/passwd
                +++ /etc/passwd
                @@ -1 +1 @@
                -a
                +b
                """
            )

    def test_parser_rejects_traversal_in_rename_target(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/ok.py b/x.py
                similarity index 100%
                rename from ok.py
                rename to src/../../x.py
                """
            )

    def test_graph_rejects_handcrafted_traversal(self) -> None:
        change = FileChange(MODIFIED, "../x", "../x")
        with self.assertRaises(PathTraversalError):
            make_graph().affected([change])


class TestGlobMatching(unittest.TestCase):
    def test_segment_aware_globs(self) -> None:
        self.assertTrue(match_glob("src/cli/*.py", "src/cli/main.py"))
        self.assertFalse(match_glob("src/cli/*.py", "src/cli/sub/main.py"))
        self.assertTrue(match_glob("src/core/**", "src/core/a/b/c.py"))
        self.assertTrue(match_glob("docs/**/*.md", "docs/index.md"))
        self.assertTrue(match_glob("docs/**/*.md", "docs/a/b/index.md"))
        self.assertTrue(match_glob("file?.txt", "file1.txt"))
        self.assertFalse(match_glob("file?.txt", "file/.txt"))
        self.assertFalse(match_glob("a.py", "axpy"))


class TestTargetGraph(unittest.TestCase):
    def modified(self, path: str) -> FileChange:
        return FileChange(MODIFIED, path, path)

    def test_direct_and_transitive_propagation(self) -> None:
        impact = make_graph().affected([self.modified("src/core/model.py")])
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.transitive, ("api", "cli"))
        self.assertEqual(impact.all, ("api", "cli", "core"))
        self.assertFalse(impact.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        impact = make_graph().affected([self.modified("src/cli/main.py")])
        self.assertEqual((impact.direct, impact.transitive), (("cli",), ()))

    def test_unowned_paths_affect_nothing(self) -> None:
        impact = make_graph().affected([self.modified("README.md")])
        self.assertEqual(impact.all, ())

    def test_rename_affects_old_and_new_owners(self) -> None:
        (change,) = parse(
            """
            diff --git a/docs/guide.md b/src/cli/guide.py
            similarity index 100%
            rename from docs/guide.md
            rename to src/cli/guide.py
            """
        )
        impact = make_graph().affected([change])
        self.assertEqual(impact.direct, ("cli", "docs"))

    def test_deletion_affects_owner_of_old_path(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/routes.py b/src/api/routes.py
            deleted file mode 100644
            --- a/src/api/routes.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            """
        )
        impact = make_graph().affected([change])
        self.assertEqual((impact.direct, impact.transitive), (("api",), ("cli",)))

    def test_root_config_invalidates_all_targets(self) -> None:
        for path in ("requirements.lock", "pyproject.toml", "yarn.lock"):
            with self.subTest(path=path):
                impact = make_graph().affected(
                    [self.modified("src/cli/main.py"), self.modified(path)]
                )
                self.assertTrue(impact.root_invalidated)
                self.assertEqual(impact.root_triggers, (path,))
                self.assertEqual(impact.all, ("api", "cli", "core", "docs"))

    def test_nested_lockfile_is_not_a_root_config(self) -> None:
        impact = make_graph().affected([self.modified("src/core/poetry.lock")])
        self.assertFalse(impact.root_invalidated)
        self.assertEqual(impact.direct, ("core",))

    def test_custom_root_configs(self) -> None:
        graph = TargetGraph(make_graph().targets.values(), root_configs=("ci/**",))
        self.assertTrue(graph.affected([self.modified("ci/build.yml")]).root_invalidated)
        self.assertFalse(
            graph.affected([self.modified("pyproject.toml")]).root_invalidated
        )

    def test_invalid_graphs_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("b",)), Target("b", (), "t", deps=("a",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        graph = TargetGraph(
            [
                Target("a", (), "test a", weight=5),
                Target("b", (), "test b", weight=4),
                Target("c", (), "test c", weight=3),
                Target("d", (), "test d", weight=2),
                Target("e", (), "test e", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["e", "d", "c", "b", "a"], max_batch_weight=6)
        self.assertEqual(
            batches,
            (
                TestBatch(("test a", "test e"), ("a", "e"), 6),
                TestBatch(("test b", "test d"), ("b", "d"), 6),
                TestBatch(("test c",), ("c",), 3),
            ),
        )

    def test_batching_is_order_independent(self) -> None:
        graph = make_graph()
        names = ["docs", "cli", "core", "api"]
        expected = plan_test_batches(graph, names, max_batch_weight=4)
        self.assertEqual(plan_test_batches(graph, reversed(names), 4), expected)
        self.assertEqual(plan_test_batches(graph, sorted(names), 4), expected)

    def test_equal_weights_tie_break_by_command(self) -> None:
        graph = TargetGraph([Target("z", (), "cmd-a"), Target("y", (), "cmd-b")])
        (batch,) = plan_test_batches(graph, ["z", "y"], max_batch_weight=2)
        self.assertEqual(batch.commands, ("cmd-a", "cmd-b"))

    def test_shared_command_runs_once(self) -> None:
        graph = TargetGraph(
            [
                Target("x", (), "pytest", weight=2),
                Target("y", (), "pytest", weight=3),
                Target("z", (), "lint", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["x", "y", "z"], max_batch_weight=10)
        self.assertEqual(batches, (TestBatch(("pytest", "lint"), ("x", "y", "z"), 4),))

    def test_oversized_target_gets_own_batch(self) -> None:
        graph = TargetGraph([Target("big", (), "big", weight=9), Target("s", (), "s")])
        batches = plan_test_batches(graph, ["big", "s"], max_batch_weight=3)
        self.assertEqual([b.commands for b in batches], [("big",), ("s",)])

    def test_empty_and_invalid_input(self) -> None:
        graph = make_graph()
        self.assertEqual(plan_test_batches(graph, [], 5), ())
        with self.assertRaises(ValueError):
            plan_test_batches(graph, ["core"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(graph, ["nope"], 5)


class TestPlanFromDiff(unittest.TestCase):
    def test_end_to_end(self) -> None:
        diff = textwrap.dedent(
            """
            diff --git a/src/api/v1.py b/src/api/v1.py
            --- a/src/api/v1.py
            +++ b/src/api/v1.py
            @@ -1 +1 @@
            -a
            +b
            """
        ).lstrip("\n")
        impact, batches = plan_from_diff(diff, make_graph(), max_batch_weight=3)
        self.assertEqual(impact.all, ("api", "cli"))
        self.assertEqual(
            batches, (TestBatch(("pytest tests/api", "pytest tests/cli"), ("api", "cli"), 3),)
        )

    def test_traversal_fails_closed(self) -> None:
        diff = "--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            plan_from_diff(diff, make_graph(), max_batch_weight=3)


if __name__ == "__main__":
    unittest.main()
