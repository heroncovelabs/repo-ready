import textwrap
import unittest

from repo_ready.affected_targets_l23_a05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    compute_affected,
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
    FileChange,
    LineRange,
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
            Target("docs", ("docs/**", "*.md"), test_command="make docs", weight=1),
        ]
    )


MODIFY_DIFF = """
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
"""


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse(MODIFY_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/util.py")
        self.assertIsNone(change.old_path)
        (hunk,) = change.hunks
        self.assertEqual((hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count), (10, 4, 10, 5))
        self.assertEqual(change.added_lines, (LineRange(11, 12),))
        self.assertEqual(change.removed_lines, (LineRange(11, 11),))
        self.assertEqual(change.added_lines[0].count, 2)

    def test_added_file(self) -> None:
        (change,) = parse(
            """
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
        )
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertEqual(change.added_lines, (LineRange(1, 3),))
        self.assertEqual(change.removed_lines, ())

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/gone.py b/src/core/gone.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/src/core/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -x
            -y
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "src/core/gone.py")
        self.assertEqual(change.removed_lines, (LineRange(1, 2),))
        self.assertEqual(change.touched_paths, ("src/core/gone.py",))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/old.py b/src/cli/new.py
            similarity index 100%
            rename from src/api/old.py
            rename to src/cli/new.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "src/api/old.py")
        self.assertEqual(change.path, "src/cli/new.py")
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.touched_paths, ("src/api/old.py", "src/cli/new.py"))

    def test_rename_with_edit(self) -> None:
        (change,) = parse(
            """
            diff --git a/a.txt b/b.txt
            similarity index 80%
            rename from a.txt
            rename to b.txt
            --- a/a.txt
            +++ b/b.txt
            @@ -3 +3 @@
            -one
            +uno
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.path), ("a.txt", "b.txt"))
        self.assertEqual(change.added_lines, (LineRange(3, 3),))
        self.assertEqual(change.removed_lines, (LineRange(3, 3),))

    def test_binary_files(self) -> None:
        changes = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            index 5555555..6666666 100644
            Binary files a/img/logo.png and b/img/logo.png differ
            diff --git a/img/new.bin b/img/new.bin
            new file mode 100644
            index 0000000..7777777
            GIT binary patch
            literal 4
            LcmZQzU|;|M00aO5
            """
        )
        self.assertEqual([(c.path, c.status, c.binary) for c in changes], [
            ("img/logo.png", MODIFIED, True),
            ("img/new.bin", ADDED, True),
        ])
        self.assertTrue(all(c.hunks == () for c in changes))

    def test_multiple_files_and_hunks_with_no_newline_marker(self) -> None:
        changes = parse(
            MODIFY_DIFF
            + """
    diff --git a/README.md b/README.md
    --- a/README.md
    +++ b/README.md
    @@ -1,2 +1,2 @@
    --- dashes are content
    +++ also content
     same
    \\ No newline at end of file
    @@ -20,0 +21,1 @@
    +tail
"""
        )
        self.assertEqual([c.path for c in changes], ["src/core/util.py", "README.md"])
        readme = changes[1]
        self.assertEqual(len(readme.hunks), 2)
        self.assertEqual(readme.added_lines, (LineRange(1, 1), LineRange(21, 21)))
        self.assertEqual(readme.removed_lines, (LineRange(1, 1),))

    def test_plain_unified_diff_without_git_header(self) -> None:
        changes = parse(
            """
            --- a/one.txt\t2024-01-01 00:00:00
            +++ b/one.txt\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -a
            +b
            --- a/two.txt
            +++ b/two.txt
            @@ -5,0 +6,2 @@
            +c
            +d
            """
        )
        self.assertEqual([c.path for c in changes], ["one.txt", "two.txt"])
        self.assertEqual(changes[1].added_lines, (LineRange(6, 7),))

    def test_quoted_paths(self) -> None:
        (change,) = parse(
            """
            diff --git "a/dir/sp ace.txt" "b/dir/sp ace.txt"
            --- "a/dir/sp ace.txt"
            +++ "b/dir/sp ace.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(change.path, "dir/sp ace.txt")

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.txt
                +++ b/x.txt
                @@ -1,3 +1,3 @@
                 a
                """
            )

    def test_hunk_without_file_header_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class TestPathTraversal(unittest.TestCase):
    def test_validate_repo_path(self) -> None:
        self.assertEqual(validate_repo_path("./src//a.py"), "src/a.py")
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/x", "..\\x", "", "."):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                validate_repo_path(bad)

    def test_parser_rejects_traversal_in_file_headers(self) -> None:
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

    def test_parser_rejects_absolute_rename_target(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/ok.txt b/ok.txt
                rename from ok.txt
                rename to /etc/cron.d/evil
                """
            )

    def test_file_change_rejects_traversal(self) -> None:
        with self.assertRaises(PathTraversalError):
            FileChange("src/a.py", RENAMED, old_path="src/../../a.py")

    def test_plan_from_diff_fails_closed(self) -> None:
        diff = "--- /dev/null\n+++ b/src/core/../../../x\n@@ -0,0 +1 @@\n+a\n"
        with self.assertRaises(PathTraversalError):
            plan_from_diff(diff, make_graph(), max_batch_weight=5)


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/core/a.py", "src/core/**", True),
            ("src/core/deep/b.py", "src/core/**", True),
            ("src/core", "src/core/**", True),
            ("src/cli/main.py", "src/cli/*.py", True),
            ("src/cli/sub/main.py", "src/cli/*.py", False),
            ("README.md", "*.md", True),
            ("docs/README.md", "*.md", False),
            ("docs/README.md", "**/*.md", True),
            ("a/b/c/test_x.py", "a/**/test_?.py", True),
            ("src/coreX/a.py", "src/core/**", False),
        ]
        for path, pattern, expected in cases:
            with self.subTest(path=path, pattern=pattern):
                self.assertEqual(glob_match(path, pattern), expected)


class TestTargetGraph(unittest.TestCase):
    def test_unknown_dependency_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])

    def test_duplicate_target_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",)), Target("a", ("b/**",))])

    def test_invalid_weight_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            Target("a", ("a/**",), weight=0)

    def test_cycles_terminate(self) -> None:
        graph = TargetGraph(
            [Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))]
        )
        impact = compute_affected([FileChange("a/x.py", MODIFIED)], graph)
        self.assertEqual((impact.direct, impact.transitive), (("a",), ("b",)))


class TestComputeAffected(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        impact = compute_affected(parse(MODIFY_DIFF), make_graph())
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.transitive, ("api", "cli"))
        self.assertEqual(impact.affected, ("api", "cli", "core"))
        self.assertFalse(impact.root_invalidated)

    def test_leaf_change_does_not_propagate_upwards(self) -> None:
        impact = compute_affected([FileChange("src/cli/main.py", MODIFIED)], make_graph())
        self.assertEqual((impact.direct, impact.transitive), (("cli",), ()))

    def test_rename_affects_both_owners(self) -> None:
        change = FileChange("src/cli/moved.py", RENAMED, old_path="docs/moved.py")
        impact = compute_affected([change], make_graph())
        self.assertEqual(impact.direct, ("cli", "docs"))

    def test_deletion_affects_owner(self) -> None:
        change = FileChange("src/api/routes.py", DELETED)
        impact = compute_affected([change], make_graph())
        self.assertEqual((impact.direct, impact.transitive), (("api",), ("cli",)))

    def test_unowned_paths_reported(self) -> None:
        impact = compute_affected([FileChange("scripts/tool.sh", MODIFIED)], make_graph())
        self.assertEqual(impact.affected, ())
        self.assertEqual(impact.unowned_paths, ("scripts/tool.sh",))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        changes = [FileChange("requirements.lock", MODIFIED), FileChange("src/cli/main.py", MODIFIED)]
        impact = compute_affected(changes, make_graph())
        self.assertTrue(impact.root_invalidated)
        self.assertEqual(impact.root_triggers, ("requirements.lock",))
        self.assertEqual(impact.affected, ("api", "cli", "core", "docs"))
        self.assertEqual(impact.unowned_paths, ())

    def test_nested_lockfile_is_not_a_root_trigger(self) -> None:
        impact = compute_affected([FileChange("vendor/pkg/poetry.lock", MODIFIED)], make_graph())
        self.assertFalse(impact.root_invalidated)

    def test_custom_root_globs(self) -> None:
        changes = [FileChange(".github/workflows/ci.yml", MODIFIED)]
        self.assertFalse(compute_affected(changes, make_graph()).root_invalidated)
        impact = compute_affected(changes, make_graph(), root_globs=(".github/**",))
        self.assertTrue(impact.root_invalidated)
        self.assertEqual(len(impact.affected), 4)


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        batches = plan_test_batches(["docs", "cli", "api", "core"], make_graph(), max_batch_weight=4)
        self.assertEqual(
            batches,
            (
                TestBatch(("core", "cli"), 4, ("pytest tests/core", "pytest tests/cli")),
                TestBatch(("api", "docs"), 3, ("pytest tests/api", "make docs")),
            ),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        first = plan_test_batches(["core", "api", "cli", "docs"], graph, 3)
        second = plan_test_batches(["docs", "cli", "core", "api", "cli"], graph, 3)
        self.assertEqual(first, second)
        self.assertEqual([b.targets for b in first], [("core",), ("api", "cli"), ("docs",)])

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(["core", "cli"], make_graph(), max_batch_weight=2)
        self.assertEqual([(b.targets, b.weight) for b in batches], [(("core",), 3), (("cli",), 1)])

    def test_targets_without_command_skipped_and_commands_deduplicated(self) -> None:
        graph = TargetGraph(
            [
                Target("lib", ("lib/**",)),
                Target("a", ("a/**",), test_command="pytest"),
                Target("b", ("b/**",), test_command="pytest"),
            ]
        )
        (batch,) = plan_test_batches(["lib", "a", "b"], graph, max_batch_weight=10)
        self.assertEqual(batch.targets, ("a", "b"))
        self.assertEqual(batch.commands, ("pytest",))

    def test_invalid_batch_weight(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(["core"], make_graph(), max_batch_weight=0)

    def test_plan_from_diff_end_to_end(self) -> None:
        impact, batches = plan_from_diff(textwrap.dedent(MODIFY_DIFF).lstrip("\n"), make_graph(), 3)
        self.assertEqual(impact.affected, ("api", "cli", "core"))
        self.assertEqual([b.targets for b in batches], [("core",), ("api", "cli")])
        self.assertEqual(batches[1].commands, ("pytest tests/api", "pytest tests/cli"))


if __name__ == "__main__":
    unittest.main()
