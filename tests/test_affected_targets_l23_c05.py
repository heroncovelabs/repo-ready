import textwrap
import unittest

from repo_ready.affected_targets_l23_c05 import (
    Target,
    TargetGraph,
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
    validate_repo_path,
)


def parse(text: str) -> tuple[FileChange, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=5),
            Target("api", ("src/api/**",), "pytest tests/api", weight=3, deps=("core",)),
            Target("cli", ("src/cli/*.py",), "pytest tests/cli", weight=2, deps=("api",)),
            Target("docs", ("docs/**/*.md",), "make docs", weight=1),
        ]
    )


MODIFIED_DIFF = """
    diff --git a/src/core/engine.py b/src/core/engine.py
    index 1111111..2222222 100644
    --- a/src/core/engine.py
    +++ b/src/core/engine.py
    @@ -10,4 +10,5 @@ def run():
     keep
    -old one
    -old two
    +new one
    +new two
    +new three
     keep
    @@ -40 +41,0 @@
    -gone
"""


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse(MODIFIED_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/engine.py")
        self.assertEqual(change.old_path, "src/core/engine.py")
        first, second = change.hunks
        self.assertEqual((first.old_range, first.new_range), ((10, 13), (10, 14)))
        self.assertEqual(first.removed_lines, (11, 12))
        self.assertEqual(first.added_lines, (11, 12, 13))
        self.assertEqual((second.old_start, second.old_count), (40, 1))
        self.assertEqual((second.new_start, second.new_count), (41, 0))
        self.assertEqual(second.removed_lines, (40,))
        self.assertEqual(second.added_lines, ())

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/new.py b/src/api/new.py
            new file mode 100644
            index 0000000..3333333
            --- /dev/null
            +++ b/src/api/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.hunks[0].added_lines, (1, 2))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/cli/old.py b/src/cli/old.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/src/cli/old.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -x
            --- looks like a header but is content
            -z
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "src/cli/old.py")
        self.assertEqual(change.hunks[0].removed_lines, (1, 2, 3))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/a.py b/src/api/b.py
            similarity index 100%
            rename from src/core/a.py
            rename to src/api/b.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.path), ("src/core/a.py", "src/api/b.py"))
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.paths, ("src/api/b.py", "src/core/a.py"))

    def test_rename_with_edits(self) -> None:
        (change,) = parse(
            """
            diff --git a/docs/old.md b/docs/guide/new.md
            similarity index 90%
            rename from docs/old.md
            rename to docs/guide/new.md
            index 5555555..6666666 100644
            --- a/docs/old.md
            +++ b/docs/guide/new.md
            @@ -2 +2 @@
            -before
            +after
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.hunks[0].removed_lines, (2,))
        self.assertEqual(change.hunks[0].added_lines, (2,))

    def test_binary_files(self) -> None:
        changes = parse(
            """
            diff --git a/assets/logo.png b/assets/logo.png
            index 7777777..8888888 100644
            Binary files a/assets/logo.png and b/assets/logo.png differ
            diff --git a/assets/new.bin b/assets/new.bin
            new file mode 100644
            index 0000000..9999999
            Binary files /dev/null and b/assets/new.bin differ
            diff --git a/assets/old.bin b/assets/old.bin
            deleted file mode 100644
            index 9999999..0000000
            GIT binary patch
            literal 0
            HcmV?d00001
            """
        )
        self.assertEqual([c.status for c in changes], [MODIFIED, ADDED, DELETED])
        self.assertTrue(all(c.is_binary and not c.hunks for c in changes))

    def test_plain_unified_diff_with_timestamps_and_no_newline_marker(self) -> None:
        (change,) = parse(
            """
            --- src/core/x.py\t2024-01-01 00:00:00
            +++ src/core/x.py\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -a
            \\ No newline at end of file
            +b
            \\ No newline at end of file
            """
        )
        self.assertEqual((change.status, change.path), (MODIFIED, "src/core/x.py"))
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_multiple_files_in_order(self) -> None:
        changes = parse(
            MODIFIED_DIFF
            + """
    diff --git a/README.md b/README.md
    --- a/README.md
    +++ b/README.md
    @@ -1 +1 @@
    -x
    +y
"""
        )
        self.assertEqual([c.path for c in changes], ["src/core/engine.py", "README.md"])

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_truncated_hunk_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/f.py
                +++ b/f.py
                @@ -1,3 +1,3 @@
                 a
                """
            )

    def test_malformed_hunk_header_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse("--- a/f.py\n+++ b/f.py\n@@ -x +1 @@\n")


class TestPathTraversal(unittest.TestCase):
    def test_validate_repo_path(self) -> None:
        self.assertEqual(validate_repo_path("src/a..b/c.py"), "src/a..b/c.py")
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/x", "a\\..\\b", ""):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                validate_repo_path(bad)

    def test_parser_rejects_dotdot_in_headers(self) -> None:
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

    def test_parser_rejects_absolute_plain_paths(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse("--- /etc/passwd\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n")

    def test_parser_rejects_traversal_in_rename_target(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/src/a.py b/src/b.py
                rename from src/a.py
                rename to src/../../b.py
                """
            )

    def test_graph_rejects_hand_built_unsafe_change(self) -> None:
        change = FileChange(status=MODIFIED, path="/abs/x.py", old_path="/abs/x.py")
        with self.assertRaises(PathTraversalError):
            make_graph().affected([change])

    def test_error_type_is_dedicated(self) -> None:
        self.assertTrue(issubclass(PathTraversalError, ValueError))
        self.assertFalse(issubclass(PathTraversalError, DiffParseError))


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        self.assertTrue(glob_match("src/core/a.py", "src/core/**"))
        self.assertTrue(glob_match("src/core/deep/a.py", "src/core/**"))
        self.assertTrue(glob_match("docs/a.md", "docs/**/*.md"))
        self.assertTrue(glob_match("docs/x/y/a.md", "docs/**/*.md"))
        self.assertTrue(glob_match("a.py", "?.py"))
        self.assertFalse(glob_match("src/cli/sub/a.py", "src/cli/*.py"))
        self.assertFalse(glob_match("src/core2/a.py", "src/core/**"))
        self.assertFalse(glob_match("sub/pyproject.toml", "pyproject.toml"))
        self.assertFalse(glob_match("a+b.py", "a.b.py"))


class TestAffectedTargets(unittest.TestCase):
    def test_direct_and_transitive_propagation(self) -> None:
        report = make_graph().affected(parse(MODIFIED_DIFF))
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "cli"))
        self.assertEqual(report.all_targets, ("api", "cli", "core"))
        self.assertFalse(report.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        change = FileChange(MODIFIED, "src/cli/main.py", "src/cli/main.py")
        report = make_graph().affected([change])
        self.assertEqual((report.direct, report.transitive), (("cli",), ()))

    def test_rename_affects_both_sides(self) -> None:
        change = FileChange(RENAMED, "docs/guide/x.md", "src/api/x.py")
        report = make_graph().affected([change])
        self.assertEqual(report.direct, ("api", "docs"))
        self.assertEqual(report.transitive, ("cli",))

    def test_deletion_affects_owner(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/gone.py b/src/api/gone.py
            deleted file mode 100644
            --- a/src/api/gone.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            """
        )
        report = make_graph().affected([change])
        self.assertEqual((report.direct, report.transitive), (("api",), ("cli",)))

    def test_unowned_paths_affect_nothing(self) -> None:
        report = make_graph().affected([FileChange(ADDED, "scripts/tool.sh", None)])
        self.assertEqual(report.all_targets, ())

    def test_root_lockfile_invalidates_everything(self) -> None:
        changes = [
            FileChange(MODIFIED, "requirements.lock", "requirements.lock"),
            FileChange(MODIFIED, "src/cli/main.py", "src/cli/main.py"),
        ]
        report = make_graph().affected(changes)
        self.assertTrue(report.root_invalidated)
        self.assertEqual(report.root_triggers, ("requirements.lock",))
        self.assertEqual(report.all_targets, ("api", "cli", "core", "docs"))

    def test_root_config_deleted_or_renamed_away_invalidates(self) -> None:
        report = make_graph().affected([FileChange(RENAMED, "old.toml", "pyproject.toml")])
        self.assertTrue(report.root_invalidated)

    def test_custom_root_globs(self) -> None:
        graph = TargetGraph(make_graph().targets.values(), root_globs=("ci/**",))
        self.assertTrue(graph.affected([FileChange(ADDED, "ci/x.yml", None)]).root_invalidated)
        report = graph.affected([FileChange(MODIFIED, "pyproject.toml", "pyproject.toml")])
        self.assertFalse(report.root_invalidated)

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "t a", deps=("b",)),
                Target("b", ("b/**",), "t b", deps=("a",)),
            ]
        )
        report = graph.affected([FileChange(MODIFIED, "a/x", "a/x")])
        self.assertEqual((report.direct, report.transitive), (("a",), ("b",)))

    def test_graph_validation(self) -> None:
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(ValueError):
            TargetGraph([Target("a", (), "t", weight=0)])


class TestPlanBatches(unittest.TestCase):
    def test_first_fit_decreasing(self) -> None:
        graph = make_graph()
        batches = plan_test_batches(graph, ["docs", "cli", "api", "core"], max_batch_weight=6)
        self.assertEqual(
            batches,
            (
                TestBatch(("core", "docs"), 6, ("pytest tests/core", "make docs")),
                TestBatch(("api", "cli"), 5, ("pytest tests/api", "pytest tests/cli")),
            ),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        first = plan_test_batches(graph, ["core", "api", "cli", "docs"], 4)
        second = plan_test_batches(graph, ("docs", "cli", "core", "api", "api"), 4)
        self.assertEqual(first, second)

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(make_graph(), ["core", "docs"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("core",), ("docs",)])
        self.assertEqual(batches[0].weight, 5)

    def test_shared_commands_are_deduplicated(self) -> None:
        graph = TargetGraph(
            [
                Target("x", ("x/**",), "pytest", weight=1),
                Target("y", ("y/**",), "pytest", weight=1),
            ]
        )
        (batch,) = plan_test_batches(graph, ["x", "y"], 10)
        self.assertEqual(batch.commands, ("pytest",))

    def test_empty_and_invalid_inputs(self) -> None:
        self.assertEqual(plan_test_batches(make_graph(), [], 5), ())
        with self.assertRaises(ValueError):
            plan_test_batches(make_graph(), ["nope"], 5)
        with self.assertRaises(ValueError):
            plan_test_batches(make_graph(), ["core"], 0)

    def test_end_to_end_plan_from_diff(self) -> None:
        graph = make_graph()
        report = graph.affected(parse(MODIFIED_DIFF))
        batches = plan_test_batches(graph, report.all_targets, max_batch_weight=10)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].targets, ("api", "cli", "core"))
        self.assertEqual(batches[0].weight, 10)


if __name__ == "__main__":
    unittest.main()
