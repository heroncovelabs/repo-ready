import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    compute_affected,
    glob_match,
    plan_from_diff,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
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
            Target("core", ("src/core/**",), "pytest tests/core", weight=5),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=3),
            Target("cli", ("src/cli/*.py",), "pytest tests/cli", deps=("api",), weight=2),
            Target("docs", ("docs/**", "*.md"), "make docs", weight=1),
        ]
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
            -old
            +new
            +extra
             keep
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
        self.assertEqual(first.deleted_lines, (4,))
        self.assertEqual(first.added_lines, (4, 5))
        self.assertEqual((second.old_start, second.old_count), (20, 1))
        self.assertEqual(second.added_lines, (21,))
        self.assertEqual(second.deleted_lines, (20,))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/new.py b/src/new.py
            new file mode 100644
            index 0000000..3333333
            --- /dev/null
            +++ b/src/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "src/new.py")
        self.assertEqual(change.hunks[0].added_lines, (1, 2))
        self.assertEqual(change.hunks[0].old_range, (0, -1))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/gone.py b/src/core/gone.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/src/core/gone.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            -b
            -c
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "src/core/gone.py")
        self.assertEqual(change.hunks[0].deleted_lines, (1, 2, 3))
        self.assertEqual(change.touched_paths, ("src/core/gone.py",))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/old.py b/src/api/new.py
            similarity index 100%
            rename from src/core/old.py
            rename to src/api/new.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "src/core/old.py")
        self.assertEqual(change.path, "src/api/new.py")
        self.assertEqual(change.similarity, 100)
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.touched_paths, ("src/core/old.py", "src/api/new.py"))

    def test_rename_with_edits(self) -> None:
        (change,) = parse(
            """
            diff --git a/a.py b/b.py
            similarity index 90%
            rename from a.py
            rename to b.py
            index 1111111..2222222 100644
            --- a/a.py
            +++ b/b.py
            @@ -1 +1 @@
            -x
            +y
            """
        )
        self.assertEqual((change.status, change.old_path, change.path), (RENAMED, "a.py", "b.py"))
        self.assertEqual(len(change.hunks), 1)

    def test_binary_file(self) -> None:
        changes = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            index 1111111..2222222 100644
            Binary files a/img/logo.png and b/img/logo.png differ
            diff --git a/img/new.bin b/img/new.bin
            new file mode 100644
            index 0000000..5555555
            GIT binary patch
            literal 4
            LcmZQzWMT#Y01f~L
            """
        )
        self.assertEqual([(c.path, c.status, c.is_binary) for c in changes], [
            ("img/logo.png", MODIFIED, True),
            ("img/new.bin", ADDED, True),
        ])
        self.assertTrue(all(c.hunks == () for c in changes))

    def test_mode_only_change_uses_git_header(self) -> None:
        (change,) = parse(
            """
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual((change.path, change.status), ("run.sh", MODIFIED))

    def test_hunk_body_lines_resembling_headers(self) -> None:
        (change,) = parse(
            """
            diff --git a/notes.txt b/notes.txt
            --- a/notes.txt
            +++ b/notes.txt
            @@ -1,2 +1,2 @@
            --- old heading
            +++ new heading
             same
            """
        )
        self.assertEqual(change.hunks[0].deleted_lines, (1,))
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_no_newline_marker_and_quoted_path(self) -> None:
        (change,) = parse(
            r"""
            diff --git "a/dir/sp ace.txt" "b/dir/sp ace.txt"
            --- "a/dir/sp ace.txt"
            +++ "b/dir/sp ace.txt"
            @@ -1 +1 @@
            -old
            \ No newline at end of file
            +new
            \ No newline at end of file
            """
        )
        self.assertEqual(change.path, "dir/sp ace.txt")
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_plain_unified_diff_without_git_headers(self) -> None:
        changes = parse(
            """
            --- a/one.txt\t2024-01-01 00:00:00
            +++ b/one.txt\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -a
            +b
            --- a/two.txt
            +++ b/two.txt
            @@ -5,0 +6 @@
            +c
            """
        )
        self.assertEqual([c.path for c in changes], ["one.txt", "two.txt"])
        self.assertEqual(changes[1].hunks[0].added_lines, (6,))

    def test_truncated_hunk_fails_closed(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1,3 +1,3 @@
                 a
                """
            )

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class TestPathTraversal(unittest.TestCase):
    def test_validate_path_rejects_unsafe_paths(self) -> None:
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/x", "..", "a\\..\\b", ""):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)
        self.assertEqual(validate_path("src/a..b/c.py"), "src/a..b/c.py")

    def test_dot_dot_in_file_header_rejected(self) -> None:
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

    def test_absolute_path_in_git_header_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a//etc/hosts b//etc/hosts
                old mode 100644
                new mode 100755
                """
            )

    def test_rename_target_traversal_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/ok.py b/ok2.py
                similarity index 100%
                rename from ok.py
                rename to ../../outside.py
                """
            )

    def test_compute_affected_rejects_hand_built_unsafe_change(self) -> None:
        change = FileChange(path="/abs/file.py", status=MODIFIED)
        with self.assertRaises(PathTraversalError):
            compute_affected([change], make_graph())

    def test_path_traversal_error_is_dedicated(self) -> None:
        self.assertTrue(issubclass(PathTraversalError, ValueError))
        self.assertFalse(issubclass(PathTraversalError, DiffParseError))


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        self.assertTrue(glob_match("src/core/a.py", "src/core/**"))
        self.assertTrue(glob_match("src/core/deep/a.py", "src/core/**"))
        self.assertTrue(glob_match("a.py", "**/*.py"))
        self.assertTrue(glob_match("x/y/a.py", "**/*.py"))
        self.assertTrue(glob_match("src/cli/main.py", "src/cli/*.py"))
        self.assertFalse(glob_match("src/cli/sub/main.py", "src/cli/*.py"))
        self.assertTrue(glob_match("requirements-dev.txt", "requirements*.txt"))
        self.assertFalse(glob_match("docs/requirements.txt", "requirements*.txt"))
        self.assertTrue(glob_match("a1.md", "a?.md"))
        self.assertFalse(glob_match("src/coreX/a.py", "src/core/**"))


class TestTargetGraph(unittest.TestCase):
    def test_unknown_dependency_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), "t", deps=("missing",))])

    def test_duplicate_and_bad_weight_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])

    def test_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "ta", deps=("b",)),
                Target("b", ("b/**",), "tb", deps=("a",)),
            ]
        )
        result = compute_affected([FileChange("a/x.py", MODIFIED)], graph)
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))


class TestComputeAffected(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        result = compute_affected([FileChange("src/core/x.py", MODIFIED)], make_graph())
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli"))
        self.assertEqual(result.affected, ("api", "cli", "core"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        result = compute_affected([FileChange("src/cli/main.py", MODIFIED)], make_graph())
        self.assertEqual((result.direct, result.transitive), (("cli",), ()))

    def test_direct_targets_excluded_from_transitive(self) -> None:
        changes = [FileChange("src/core/x.py", MODIFIED), FileChange("src/api/y.py", MODIFIED)]
        result = compute_affected(changes, make_graph())
        self.assertEqual(result.direct, ("api", "core"))
        self.assertEqual(result.transitive, ("cli",))

    def test_rename_affects_both_sides(self) -> None:
        changes = parse(
            """
            diff --git a/docs/guide.txt b/src/api/guide.txt
            similarity index 100%
            rename from docs/guide.txt
            rename to src/api/guide.txt
            """
        )
        result = compute_affected(changes, make_graph())
        self.assertEqual(result.direct, ("api", "docs"))
        self.assertEqual(result.transitive, ("cli",))

    def test_deletion_affects_owner_of_removed_path(self) -> None:
        changes = parse(
            """
            diff --git a/src/api/old.py b/src/api/old.py
            deleted file mode 100644
            --- a/src/api/old.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            """
        )
        result = compute_affected(changes, make_graph())
        self.assertEqual((result.direct, result.transitive), (("api",), ("cli",)))

    def test_unmatched_paths_reported(self) -> None:
        result = compute_affected([FileChange("scripts/tool.sh", ADDED)], make_graph())
        self.assertEqual(result.affected, ())
        self.assertEqual(result.unmatched_paths, ("scripts/tool.sh",))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        changes = [FileChange("requirements.lock", MODIFIED), FileChange("src/cli/a.py", MODIFIED)]
        result = compute_affected(changes, make_graph())
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.affected, ("api", "cli", "core", "docs"))

    def test_nested_lockfile_is_not_root(self) -> None:
        result = compute_affected([FileChange("docs/package.json", MODIFIED)], make_graph())
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("docs",))

    def test_custom_root_globs(self) -> None:
        graph = make_graph()
        change = [FileChange("ci/config.yml", MODIFIED)]
        self.assertFalse(compute_affected(change, graph).root_invalidated)
        result = compute_affected(change, graph, root_globs=("ci/**",))
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("ci/config.yml",))

    def test_rename_of_root_config_invalidates(self) -> None:
        change = FileChange("old/setup.cfg", RENAMED, old_path="setup.cfg")
        self.assertTrue(compute_affected([change], make_graph()).root_invalidated)


class TestPlanBatches(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        graph = make_graph()
        batches = plan_test_batches(graph, ["docs", "cli", "api", "core"], max_batch_weight=6)
        self.assertEqual(
            [(b.commands, b.weight) for b in batches],
            [
                (("pytest tests/core", "make docs"), 6),
                (("pytest tests/api", "pytest tests/cli"), 5),
            ],
        )
        self.assertEqual(batches[0].targets, ("core", "docs"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["docs", "cli", "api", "core"]
        expected = plan_test_batches(graph, names, 6)
        self.assertEqual(plan_test_batches(graph, list(reversed(names)), 6), expected)
        self.assertEqual(plan_test_batches(graph, names + names, 6), expected)

    def test_equal_weights_tie_break_by_command(self) -> None:
        graph = TargetGraph(
            [Target(n, (), f"test {n}", weight=2) for n in ("c", "a", "b")]
        )
        batches = plan_test_batches(graph, ["c", "a", "b"], 4)
        self.assertEqual([b.commands for b in batches], [("test a", "test b"), ("test c",)])

    def test_shared_command_runs_once(self) -> None:
        graph = TargetGraph(
            [
                Target("a", (), "pytest", weight=2),
                Target("b", (), "pytest", weight=4),
                Target("c", (), "make c", weight=1),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "c"], 10)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest", "make c"))
        self.assertEqual(batches[0].targets, ("a", "b", "c"))
        self.assertEqual(batches[0].weight, 5)

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(make_graph(), ["core", "docs"], 2)
        self.assertEqual([(b.targets, b.weight) for b in batches], [(("core",), 5), (("docs",), 1)])

    def test_empty_and_invalid_inputs(self) -> None:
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
            diff --git a/src/api/h.py b/src/api/h.py
            --- a/src/api/h.py
            +++ b/src/api/h.py
            @@ -1 +1 @@
            -a
            +b
            """
        ).lstrip("\n")
        impact, batches = plan_from_diff(diff, make_graph(), max_batch_weight=10)
        self.assertEqual(impact.affected, ("api", "cli"))
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest tests/api", "pytest tests/cli"))

    def test_traversal_in_diff_fails_closed(self) -> None:
        diff = "--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PathTraversalError):
            plan_from_diff(diff, make_graph(), max_batch_weight=10)


if __name__ == "__main__":
    unittest.main()
