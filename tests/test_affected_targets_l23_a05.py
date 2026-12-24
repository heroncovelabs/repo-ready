import textwrap
import unittest

from repo_ready.affected_targets_l23_a05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    compute_impact,
    glob_match,
    impact_test_plan,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_a05 import (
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
            Target("core", ("src/core/**",), test_command="pytest tests/core", weight=3),
            Target("api", ("src/api/**",), deps=("core",), test_command="pytest tests/api", weight=2),
            Target("cli", ("src/cli/*.py",), deps=("api",), test_command="pytest tests/cli", weight=1),
            Target("docs", ("docs/", "*.md"), test_command="make docs", weight=1),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_with_exact_line_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -10,4 +10,5 @@ def main():
             keep
            -old one
            -old two
            +new one
            +new two
            +new three
             keep
            @@ -40 +41 @@
            -x
            +y
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/app.py")
        self.assertIsNone(change.old_path)
        first, second = change.hunks
        self.assertEqual((first.old_range, first.new_range), ((10, 13), (10, 14)))
        self.assertEqual(first.removed_lines, (11, 12))
        self.assertEqual(first.added_lines, (11, 12, 13))
        self.assertEqual((second.old_count, second.new_count), (1, 1))
        self.assertEqual((second.removed_lines, second.added_lines), ((40,), (41,)))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            index 0000000..1111111
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            """
        )
        self.assertEqual((change.status, change.path), (ADDED, "new.py"))
        self.assertIsNone(change.hunks[0].old_range)
        self.assertEqual(change.hunks[0].added_lines, (1, 2))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            index 1111111..0000000
            --- a/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -a
            -b
            """
        )
        self.assertEqual((change.status, change.path), (DELETED, "gone.py"))
        self.assertEqual(change.paths, ("gone.py",))
        self.assertEqual(change.hunks[0].removed_lines, (1, 2))
        self.assertIsNone(change.hunks[0].new_range)

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/old.py b/src/new.py
            similarity index 100%
            rename from src/old.py
            rename to src/new.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.path), ("src/old.py", "src/new.py"))
        self.assertEqual(change.paths, ("src/old.py", "src/new.py"))
        self.assertEqual(change.hunks, ())

    def test_rename_with_edits(self) -> None:
        (change,) = parse(
            """
            diff --git a/a/x.py b/b/y.py
            similarity index 90%
            rename from a/x.py
            rename to b/y.py
            --- a/a/x.py
            +++ b/b/y.py
            @@ -3 +3 @@
            -old
            +new
            """
        )
        self.assertEqual((change.status, change.old_path, change.path), (RENAMED, "a/x.py", "b/y.py"))
        self.assertEqual(change.hunks[0].added_lines, (3,))

    def test_binary_files(self) -> None:
        changes = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            index 1111111..2222222 100644
            Binary files a/img/logo.png and b/img/logo.png differ
            diff --git a/img/new.png b/img/new.png
            new file mode 100644
            index 0000000..3333333
            Binary files /dev/null and b/img/new.png differ
            diff --git a/blob.bin b/blob.bin
            deleted file mode 100644
            index 3333333..0000000
            GIT binary patch
            literal 0
            HcmV?d00001
            """
        )
        self.assertEqual(
            [(c.status, c.path, c.is_binary, c.hunks) for c in changes],
            [
                (MODIFIED, "img/logo.png", True, ()),
                (ADDED, "img/new.png", True, ()),
                (DELETED, "blob.bin", True, ()),
            ],
        )

    def test_header_lookalike_lines_inside_hunk_are_content(self) -> None:
        changes = parse(
            """
            diff --git a/notes.txt b/notes.txt
            --- a/notes.txt
            +++ b/notes.txt
            @@ -1 +1 @@
            --- a/fake
            +++ b/fake
            \\ No newline at end of file
            """
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].hunks[0].removed_lines, (1,))
        self.assertEqual(changes[0].hunks[0].added_lines, (1,))

    def test_hunk_with_missing_lines_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1,3 +1,3 @@
                 a
                """
            )

    def test_mode_change_and_plain_diff_without_git_header(self) -> None:
        changes = parse(
            """
            --- one.txt\t2024-01-01 00:00:00
            +++ one.txt\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -a
            +b
            --- two.txt
            +++ two.txt
            @@ -5,0 +6 @@
            +c
            """
        )
        self.assertEqual(
            [(c.status, c.path) for c in changes], [(MODIFIED, "one.txt"), (MODIFIED, "two.txt")]
        )
        self.assertEqual(changes[1].hunks[0].added_lines, (6,))
        (mode_only,) = parse(
            """
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual((mode_only.status, mode_only.path), (MODIFIED, "run.sh"))


class TestPathTraversal(unittest.TestCase):
    def test_validate_repo_path(self) -> None:
        self.assertEqual(validate_repo_path("src/a..b/c.py"), "src/a..b/c.py")
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/x", "\\\\host\\share", "a\\..\\b", ""):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_repo_path(bad)

    def test_parser_rejects_traversal_in_file_headers(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                --- a/../secret
                +++ b/../secret
                @@ -1 +1 @@
                -a
                +b
                """
            )

    def test_parser_rejects_absolute_rename_target(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/ok.py b/ok.py
                rename from ok.py
                rename to /etc/cron.d/evil
                """
            )

    def test_parser_rejects_traversal_in_git_header_only(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/../x b/../x
                old mode 100644
                new mode 100755
                """
            )

    def test_one_bad_file_fails_whole_diff(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/ok.py b/ok.py
                --- a/ok.py
                +++ b/ok.py
                @@ -1 +1 @@
                -a
                +b
                diff --git a/x b/x
                --- /dev/null
                +++ b/src/../../x
                @@ -0,0 +1 @@
                +a
                """
            )

    def test_compute_impact_revalidates_hand_built_changes(self) -> None:
        with self.assertRaises(PathTraversalError):
            compute_impact(make_graph(), [FileChange(MODIFIED, "../outside.py")])


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/core/a.py", "src/core/**", True),
            ("src/core/deep/a.py", "src/core/**", True),
            ("src/cli/a.py", "src/cli/*.py", True),
            ("src/cli/sub/a.py", "src/cli/*.py", False),
            ("docs/x/y.rst", "docs/", True),
            ("README.md", "*.md", True),
            ("pkg/README.md", "*.md", False),
            ("pkg/README.md", "**/*.md", True),
            ("a/b/c/d.py", "a/**/d.py", True),
            ("a/d.py", "a/**/d.py", True),
        ]
        for path, pattern, expected in cases:
            with self.subTest(path=path, pattern=pattern):
                self.assertIs(glob_match(path, pattern), expected)


class TestImpact(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        report = compute_impact(make_graph(), [FileChange(MODIFIED, "src/core/model.py")])
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "cli"))
        self.assertEqual(report.affected, ("api", "cli", "core"))
        self.assertFalse(report.root_invalidated)

    def test_leaf_change_does_not_propagate_upward(self) -> None:
        report = compute_impact(make_graph(), [FileChange(MODIFIED, "src/cli/main.py")])
        self.assertEqual((report.direct, report.transitive), (("cli",), ()))

    def test_rename_affects_both_source_and_destination_owners(self) -> None:
        (change,) = parse(
            """
            diff --git a/docs/guide.rst b/src/api/guide.py
            similarity index 100%
            rename from docs/guide.rst
            rename to src/api/guide.py
            """
        )
        report = compute_impact(make_graph(), [change])
        self.assertEqual(report.direct, ("api", "docs"))
        self.assertEqual(report.transitive, ("cli",))

    def test_deletion_affects_owner(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/old.py b/src/core/old.py
            deleted file mode 100644
            --- a/src/core/old.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            """
        )
        report = compute_impact(make_graph(), [change])
        self.assertEqual(report.affected, ("api", "cli", "core"))

    def test_unowned_paths_are_reported(self) -> None:
        report = compute_impact(make_graph(), [FileChange(ADDED, "scripts/tool.sh")])
        self.assertEqual(report.affected, ())
        self.assertEqual(report.unowned_paths, ("scripts/tool.sh",))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        changes = [FileChange(MODIFIED, "requirements.lock"), FileChange(MODIFIED, "src/cli/a.py")]
        report = compute_impact(make_graph(), changes)
        self.assertTrue(report.root_invalidated)
        self.assertEqual(report.root_triggers, ("requirements.lock",))
        self.assertEqual(report.direct, ("cli",))
        self.assertEqual(report.affected, ("api", "cli", "core", "docs"))
        self.assertEqual(report.unowned_paths, ())

    def test_nested_lockfile_is_not_root_config(self) -> None:
        report = compute_impact(make_graph(), [FileChange(MODIFIED, "vendor/pyproject.toml")])
        self.assertFalse(report.root_invalidated)

    def test_custom_root_globs(self) -> None:
        graph = TargetGraph(make_graph().targets.values(), root_invalidation_globs=(".github/**",))
        self.assertTrue(compute_impact(graph, [FileChange(MODIFIED, ".github/workflows/ci.yml")]).root_invalidated)
        self.assertFalse(compute_impact(graph, [FileChange(MODIFIED, "pyproject.toml")]).root_invalidated)

    def test_dependency_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))]
        )
        report = compute_impact(graph, [FileChange(MODIFIED, "a/x")])
        self.assertEqual((report.direct, report.transitive), (("a",), ("b",)))

    def test_graph_validation(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), weight=0)])

    def test_from_mapping(self) -> None:
        graph = TargetGraph.from_mapping(
            {"lib": {"globs": ["lib/**"]}, "app": {"globs": ["app/**"], "deps": ["lib"], "weight": 4}}
        )
        self.assertEqual(graph.targets["app"].weight, 4)
        self.assertEqual(compute_impact(graph, [FileChange(MODIFIED, "lib/x")]).affected, ("app", "lib"))


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        batches = plan_test_batches(make_graph(), ["cli", "core", "api", "docs"], max_batch_weight=4)
        self.assertEqual(
            batches,
            (
                TestBatch(("pytest tests/core", "make docs"), ("core", "docs"), 4),
                TestBatch(("pytest tests/api", "pytest tests/cli"), ("api", "cli"), 3),
            ),
        )

    def test_batching_is_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        first = plan_test_batches(graph, ["docs", "api", "cli", "core"], 3)
        second = plan_test_batches(graph, ("core", "cli", "api", "docs", "api"), 3)
        self.assertEqual(first, second)

    def test_oversized_target_gets_own_batch(self) -> None:
        graph = TargetGraph(
            [Target("big", ("b/**",), test_command="t big", weight=10), Target("s", ("s/**",), test_command="t s")]
        )
        batches = plan_test_batches(graph, ["big", "s"], max_batch_weight=5)
        self.assertEqual([b.targets for b in batches], [("big",), ("s",)])

    def test_shared_commands_run_once_and_untested_targets_skipped(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), test_command="pytest", weight=2),
                Target("b", ("b/**",), test_command="pytest", weight=3),
                Target("lib", ("lib/**",)),
            ]
        )
        (batch,) = plan_test_batches(graph, ["a", "b", "lib"], max_batch_weight=10)
        self.assertEqual(batch, TestBatch(("pytest",), ("a", "b"), 3))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(make_graph(), ["core"], max_batch_weight=0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(make_graph(), ["nope"], max_batch_weight=5)

    def test_impact_test_plan_end_to_end(self) -> None:
        changes = parse(
            """
            diff --git a/src/api/routes.py b/src/api/routes.py
            --- a/src/api/routes.py
            +++ b/src/api/routes.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        report, batches = impact_test_plan(make_graph(), changes, max_batch_weight=5)
        self.assertEqual(report.affected, ("api", "cli"))
        self.assertEqual(batches, (TestBatch(("pytest tests/api", "pytest tests/cli"), ("api", "cli"), 3),))
        self.assertEqual(plan_test_batches(make_graph(), [], 5), ())


if __name__ == "__main__":
    unittest.main()
