import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    compute_affected,
    match_glob,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    Hunk,
    PathTraversalError,
    parse_unified_diff,
    validate_repo_path,
)


def parse(text: str) -> tuple[FileChange, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=3),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("cli", ("src/cli/*.py",), "pytest tests/cli", deps=("api",), weight=1),
            Target("docs", ("docs/**/*.md",), "make docs", weight=1),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_with_exact_line_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/a.py b/src/core/a.py
            index 1111111..2222222 100644
            --- a/src/core/a.py
            +++ b/src/core/a.py
            @@ -3,4 +3,5 @@ def f():
             keep
            -old
            +new
            +extra
             keep
             keep
            @@ -20 +21,0 @@
            -gone
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/a.py")
        self.assertEqual(change.old_path, "src/core/a.py")
        self.assertFalse(change.is_binary)
        first, second = change.hunks
        self.assertEqual(first, Hunk(3, 4, 3, 5, removed_lines=(4,), added_lines=(4, 5)))
        self.assertEqual(first.old_range, (3, 6))
        self.assertEqual(first.new_range, (3, 7))
        self.assertEqual(second, Hunk(20, 1, 21, 0, removed_lines=(20,), added_lines=()))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/new.py b/src/api/new.py
            new file mode 100644
            index 0000000..3333333
            --- /dev/null
            +++ b/src/api/new.py
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(change.hunks[0].added_lines, (1, 2))
        self.assertEqual(change.paths, ("src/api/new.py",))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/cli/old.py b/src/cli/old.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/src/cli/old.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            -b
            -c
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "src/cli/old.py")
        self.assertEqual(change.old_path, "src/cli/old.py")
        self.assertEqual(change.hunks[0].removed_lines, (1, 2, 3))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/old name.py b/src/api/new name.py
            similarity index 100%
            rename from src/core/old name.py
            rename to src/api/new name.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "src/core/old name.py")
        self.assertEqual(change.path, "src/api/new name.py")
        self.assertEqual(change.similarity, 100)
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.paths, ("src/api/new name.py", "src/core/old name.py"))

    def test_rename_with_edits(self) -> None:
        (change,) = parse(
            """
            diff --git a/a.py b/b.py
            similarity index 90%
            rename from a.py
            rename to b.py
            index 5555555..6666666 100644
            --- a/a.py
            +++ b/b.py
            @@ -1 +1 @@
            -x
            +y
            """
        )
        self.assertEqual((change.status, change.old_path, change.path), (RENAMED, "a.py", "b.py"))
        self.assertEqual(change.similarity, 90)
        self.assertEqual(change.hunks, (Hunk(1, 1, 1, 1, (1,), (1,)),))

    def test_binary_files(self) -> None:
        changes = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            new file mode 100644
            index 0000000..7777777
            Binary files /dev/null and b/img/logo.png differ
            diff --git a/img/icon.png b/img/icon.png
            index 8888888..9999999 100644
            GIT binary patch
            literal 5
            Mcmb=p

            """
        )
        self.assertEqual([c.status for c in changes], [ADDED, MODIFIED])
        self.assertEqual([c.path for c in changes], ["img/logo.png", "img/icon.png"])
        self.assertTrue(all(c.is_binary and not c.hunks for c in changes))

    def test_removed_line_resembling_header_stays_in_hunk(self) -> None:
        changes = parse(
            """
            diff --git a/notes.txt b/notes.txt
            --- a/notes.txt
            +++ b/notes.txt
            @@ -1,2 +1,2 @@
            --- not a header
            ++++ not a header
             tail
            \\ No newline at end of file
            diff --git a/other.txt b/other.txt
            --- a/other.txt
            +++ b/other.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual([c.path for c in changes], ["notes.txt", "other.txt"])
        self.assertEqual(changes[0].hunks[0].removed_lines, (1,))
        self.assertEqual(changes[0].hunks[0].added_lines, (1,))

    def test_plain_unified_diff_with_timestamps(self) -> None:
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

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1,3 +1,3 @@
                 a
                """
            )


class TestPathTraversal(unittest.TestCase):
    def test_validate_repo_path(self) -> None:
        self.assertEqual(validate_repo_path("./src//a.py"), "src/a.py")
        for bad in ("", "/etc/passwd", "../x", "src/../../x", "C:/x", "\\\\host\\x", "a\\..\\b", "."):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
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
                diff --git a/ok.py b/ok2.py
                rename from ok.py
                rename to /etc/cron.d/evil
                """
            )

    def test_parser_rejects_traversal_in_git_header(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/../x.bin b/../x.bin
                Binary files a/../x.bin and b/../x.bin differ
                """
            )

    def test_compute_affected_rejects_hand_built_traversal(self) -> None:
        change = FileChange(MODIFIED, "src/core/../../etc", "src/core/../../etc")
        with self.assertRaises(PathTraversalError):
            compute_affected([change], make_graph())


class TestGlobMatching(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(match_glob("src/**", "src/a/b/c.py"))
        self.assertTrue(match_glob("docs/**/*.md", "docs/index.md"))
        self.assertTrue(match_glob("docs/**/*.md", "docs/a/b/x.md"))
        self.assertFalse(match_glob("src/cli/*.py", "src/cli/sub/x.py"))
        self.assertTrue(match_glob("file?.[ch]", "file1.c"))
        self.assertFalse(match_glob("file?.[!ch]", "file1.c"))
        self.assertFalse(match_glob("pyproject.toml", "sub/pyproject.toml"))
        self.assertTrue(match_glob("a+b.txt", "a+b.txt"))


class TestAffectedTargets(unittest.TestCase):
    def test_direct_and_transitive_propagation(self) -> None:
        change = FileChange(MODIFIED, "src/core/x.py", "src/core/x.py")
        result = compute_affected([change], make_graph())
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli"))
        self.assertEqual(result.all, ("api", "cli", "core"))
        self.assertEqual(result.invalidated_by, ())

    def test_leaf_change_does_not_propagate_upward(self) -> None:
        change = FileChange(ADDED, "src/cli/main.py", None)
        result = compute_affected([change], make_graph())
        self.assertEqual((result.direct, result.transitive), (("cli",), ()))

    def test_rename_affects_both_sides(self) -> None:
        (change,) = parse(
            """
            diff --git a/docs/guide.md b/src/api/guide.md
            similarity index 100%
            rename from docs/guide.md
            rename to src/api/guide.md
            """
        )
        result = compute_affected([change], make_graph())
        self.assertEqual(result.direct, ("api", "docs"))
        self.assertEqual(result.transitive, ("cli",))

    def test_deletion_affects_owner(self) -> None:
        change = FileChange(DELETED, "src/api/old.py", "src/api/old.py")
        result = compute_affected([change], make_graph())
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("cli",))

    def test_root_config_invalidates_all_targets(self) -> None:
        changes = [
            FileChange(MODIFIED, "requirements.lock", "requirements.lock"),
            FileChange(MODIFIED, "README.md", "README.md"),
        ]
        result = compute_affected(changes, make_graph())
        self.assertEqual(result.direct, ("api", "cli", "core", "docs"))
        self.assertEqual(result.transitive, ())
        self.assertEqual(result.invalidated_by, ("requirements.lock",))
        self.assertEqual(result.unmatched_paths, ("README.md",))

    def test_nested_lockfile_is_not_root_config(self) -> None:
        change = FileChange(MODIFIED, "src/core/vendor/poetry.lock", "src/core/vendor/poetry.lock")
        result = compute_affected([change], make_graph())
        self.assertEqual(result.invalidated_by, ())
        self.assertEqual(result.direct, ("core",))

    def test_custom_root_invalidation_rules(self) -> None:
        change = FileChange(MODIFIED, "build/global.cfg", "build/global.cfg")
        result = compute_affected([change], make_graph(), root_invalidation_globs=("build/*.cfg",))
        self.assertEqual(result.all, ("api", "cli", "core", "docs"))
        self.assertEqual(result.invalidated_by, ("build/global.cfg",))

    def test_dependency_cycle_terminates(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "test a", deps=("b",)),
                Target("b", ("b/**",), "test b", deps=("a",)),
            ]
        )
        result = compute_affected([FileChange(ADDED, "a/x", None)], graph)
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))

    def test_invalid_graphs_are_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), " ")])


class TestBatchPlanning(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        graph = make_graph()
        batches = plan_test_batches(["cli", "docs", "core", "api"], graph, max_batch_weight=4)
        self.assertEqual(
            batches,
            (
                TestBatch(("core", "docs"), ("pytest tests/core", "make docs"), 4),
                TestBatch(("api", "cli"), ("pytest tests/api", "pytest tests/cli"), 3),
            ),
        )

    def test_plan_is_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["core", "api", "cli", "docs"]
        expected = plan_test_batches(names, graph, 3)
        self.assertEqual(plan_test_batches(reversed(names), graph, 3), expected)
        self.assertEqual(plan_test_batches(names + names, graph, 3), expected)

    def test_shared_commands_run_once(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "pytest", weight=2),
                Target("b", ("b/**",), "pytest", weight=3),
                Target("c", ("c/**",), "make c", weight=1),
            ]
        )
        batches = plan_test_batches(["a", "b", "c"], graph, max_batch_weight=10)
        self.assertEqual(batches, (TestBatch(("a", "b", "c"), ("pytest", "make c"), 4),))

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(["core", "cli"], make_graph(), max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("core",), ("cli",)])
        self.assertEqual([b.weight for b in batches], [3, 1])

    def test_empty_and_invalid_inputs(self) -> None:
        self.assertEqual(plan_test_batches([], make_graph(), 5), ())
        with self.assertRaises(ValueError):
            plan_test_batches(["core"], make_graph(), 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(["nope"], make_graph(), 5)

    def test_end_to_end_diff_to_plan(self) -> None:
        changes = parse(
            """
            diff --git a/src/api/views.py b/src/api/views.py
            --- a/src/api/views.py
            +++ b/src/api/views.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        graph = make_graph()
        result = compute_affected(changes, graph)
        batches = plan_test_batches(result.all, graph, max_batch_weight=5)
        self.assertEqual(
            batches, (TestBatch(("api", "cli"), ("pytest tests/api", "pytest tests/cli"), 3),)
        )


if __name__ == "__main__":
    unittest.main()
