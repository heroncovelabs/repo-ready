import textwrap
import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    affected_from_diff,
    compute_affected,
    glob_match,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffParseError,
    FileChange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)


def diff(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), "pytest tests/core", weight=3),
            Target("api", ("src/api/**",), "pytest tests/api", deps=("core",), weight=2),
            Target("cli", ("src/cli/*.py",), "pytest tests/cli", deps=("api",), weight=1),
            Target("docs", ("docs/**", "**/*.md"), "make docs", weight=1),
        ]
    )


class TestParseDiff(unittest.TestCase):
    def test_modified_file_line_ranges(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/src/core/a.py b/src/core/a.py
                index 1111111..2222222 100644
                --- a/src/core/a.py
                +++ b/src/core/a.py
                @@ -10,4 +10,5 @@ def f():
                 keep
                -old1
                -old2
                +new1
                +new2
                +new3
                 keep
                @@ -40 +41,0 @@
                -gone
                """
            )
        )
        self.assertEqual(len(changes), 1)
        change = changes[0]
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/a.py")
        self.assertEqual(change.removed_lines, ((11, 12), (40, 40)))
        self.assertEqual(change.added_lines, ((11, 13),))
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (10, 4, 10, 5))
        self.assertEqual((second.old_count, second.new_count), (1, 0))

    def test_added_file(self) -> None:
        (change,) = parse_diff(
            diff(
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
        )
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.new_path, "src/api/new.py")
        self.assertEqual(change.added_lines, ((1, 2),))

    def test_deleted_file(self) -> None:
        (change,) = parse_diff(
            diff(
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
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.old_path, "src/cli/old.py")
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/cli/old.py")
        self.assertEqual(change.removed_lines, ((1, 3),))

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse_diff(
            diff(
                """
                diff --git a/src/core/x.py b/src/api/x.py
                similarity index 100%
                rename from src/core/x.py
                rename to src/api/x.py
                """
            )
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("src/core/x.py", "src/api/x.py"))
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.touched_paths, ("src/api/x.py", "src/core/x.py"))

    def test_rename_with_edit(self) -> None:
        (change,) = parse_diff(
            diff(
                """
                diff --git a/a.txt b/b.txt
                similarity index 80%
                rename from a.txt
                rename to b.txt
                index 5555555..6666666 100644
                --- a/a.txt
                +++ b/b.txt
                @@ -2 +2 @@
                -x
                +y
                """
            )
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.added_lines, ((2, 2),))
        self.assertEqual(change.removed_lines, ((2, 2),))

    def test_binary_files(self) -> None:
        changes = parse_diff(
            diff(
                """
                diff --git a/img/logo.png b/img/logo.png
                index 7777777..8888888 100644
                Binary files a/img/logo.png and b/img/logo.png differ
                diff --git a/img/new.bin b/img/new.bin
                new file mode 100644
                index 0000000..9999999
                GIT binary patch
                literal 4
                LcmZQzWMT#Y01f~L
                """
            )
        )
        self.assertEqual([c.status for c in changes], [MODIFIED, ADDED])
        self.assertTrue(all(c.binary for c in changes))
        self.assertEqual(changes[1].new_path, "img/new.bin")

    def test_quoted_paths_and_no_newline_marker(self) -> None:
        (change,) = parse_diff(
            diff(
                r"""
                diff --git "a/docs/my file.md" "b/docs/my file.md"
                --- "a/docs/my file.md"
                +++ "b/docs/my file.md"
                @@ -1 +1 @@
                -old
                \ No newline at end of file
                +new
                \ No newline at end of file
                """
            )
        )
        self.assertEqual(change.path, "docs/my file.md")
        self.assertEqual(change.added_lines, ((1, 1),))

    def test_plain_unified_diff_without_git_header(self) -> None:
        changes = parse_diff(
            diff(
                """
                --- a/one.txt\t2024-01-01 00:00:00
                +++ b/one.txt\t2024-01-02 00:00:00
                @@ -1 +1 @@
                -a
                +b
                --- a/two.txt
                +++ b/two.txt
                @@ -3,0 +4 @@
                +c
                """
            )
        )
        self.assertEqual([c.path for c in changes], ["one.txt", "two.txt"])
        self.assertEqual(changes[1].added_lines, ((4, 4),))

    def test_mode_change_only(self) -> None:
        (change,) = parse_diff(
            diff(
                """
                diff --git a/run.sh b/run.sh
                old mode 100644
                new mode 100755
                """
            )
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "run.sh")

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_truncated_hunk_raises(self) -> None:
        text = diff(
            """
            --- a/f.txt
            +++ b/f.txt
            @@ -1,3 +1,3 @@
            -a
            """
        )
        with self.assertRaises(DiffParseError):
            parse_diff(text)


class TestPathTraversal(unittest.TestCase):
    def test_validate_rejects_unsafe_paths(self) -> None:
        for path in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/win.ini", "a\\..\\b", "", "a\x00b"):
            with self.subTest(path=path), self.assertRaises(UnsafePathError):
                validate_repo_path(path)
        self.assertEqual(validate_repo_path("src/..hidden/ok.py"), "src/..hidden/ok.py")

    def test_parser_rejects_traversal_in_header(self) -> None:
        text = diff(
            """
            diff --git a/../secret b/../secret
            --- a/../secret
            +++ b/../secret
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(text)

    def test_parser_rejects_absolute_rename_target(self) -> None:
        text = diff(
            """
            diff --git a/ok.txt b/ok.txt
            rename from ok.txt
            rename to /tmp/evil.txt
            """
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(text)

    def test_compute_affected_rejects_hand_built_change(self) -> None:
        change = FileChange(status=MODIFIED, old_path="src/core/../../x", new_path="src/core/../../x")
        with self.assertRaises(UnsafePathError):
            compute_affected([change], make_graph())

    def test_unsafe_path_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UnsafePathError, ValueError))


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        self.assertTrue(glob_match("src/core/**", "src/core/a/b.py"))
        self.assertTrue(glob_match("src/core/**", "src/core"))
        self.assertFalse(glob_match("src/core/**", "src/corex/a.py"))
        self.assertTrue(glob_match("**/*.md", "README.md"))
        self.assertTrue(glob_match("**/*.md", "a/b/c.md"))
        self.assertTrue(glob_match("src/cli/*.py", "src/cli/main.py"))
        self.assertFalse(glob_match("src/cli/*.py", "src/cli/sub/main.py"))
        self.assertTrue(glob_match("file?.txt", "file1.txt"))
        self.assertFalse(glob_match("file?.txt", "file/.txt"))
        self.assertFalse(glob_match("a.b", "axb"))


class TestTargetGraph(unittest.TestCase):
    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), "t", deps=("missing",))])

    def test_rejects_duplicate_and_bad_weight(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t"), Target("a", (), "t")])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), "t", weight=0)])

    def test_rejects_unsafe_glob(self) -> None:
        with self.assertRaises(UnsafePathError):
            TargetGraph([Target("a", ("../**",), "t")])

    def test_cycle_does_not_loop_forever(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "ta", deps=("b",)),
                Target("b", ("b/**",), "tb", deps=("a",)),
            ]
        )
        result = compute_affected([FileChange(MODIFIED, "a/x", "a/x")], graph, root_configs=())
        self.assertEqual(result.direct, ("a",))
        self.assertEqual(result.transitive, ("b",))


class TestComputeAffected(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        result = affected_from_diff(
            diff(
                """
                diff --git a/src/core/a.py b/src/core/a.py
                --- a/src/core/a.py
                +++ b/src/core/a.py
                @@ -1 +1 @@
                -a
                +b
                """
            ),
            make_graph(),
        )
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli"))
        self.assertEqual(result.all, ("api", "cli", "core"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        result = compute_affected([FileChange(MODIFIED, "src/cli/main.py", "src/cli/main.py")], make_graph())
        self.assertEqual(result.direct, ("cli",))
        self.assertEqual(result.transitive, ())

    def test_rename_affects_old_and_new_owner(self) -> None:
        result = affected_from_diff(
            diff(
                """
                diff --git a/src/cli/x.py b/docs/x.txt
                similarity index 100%
                rename from src/cli/x.py
                rename to docs/x.txt
                """
            ),
            make_graph(),
        )
        self.assertEqual(result.direct, ("cli", "docs"))
        self.assertEqual(result.transitive, ())

    def test_deletion_uses_removed_path(self) -> None:
        result = affected_from_diff(
            diff(
                """
                diff --git a/src/api/gone.py b/src/api/gone.py
                deleted file mode 100644
                --- a/src/api/gone.py
                +++ /dev/null
                @@ -1 +0,0 @@
                -x
                """
            ),
            make_graph(),
        )
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("cli",))

    def test_unowned_paths_reported(self) -> None:
        result = compute_affected([FileChange(ADDED, None, "misc/notes.txt")], make_graph())
        self.assertEqual(result.all, ())
        self.assertEqual(result.unowned_paths, ("misc/notes.txt",))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        result = affected_from_diff(
            diff(
                """
                diff --git a/requirements.lock b/requirements.lock
                --- a/requirements.lock
                +++ b/requirements.lock
                @@ -1 +1 @@
                -a==1
                +a==2
                diff --git a/src/cli/main.py b/src/cli/main.py
                --- a/src/cli/main.py
                +++ b/src/cli/main.py
                @@ -1 +1 @@
                -a
                +b
                """
            ),
            make_graph(),
        )
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.all, ("api", "cli", "core", "docs"))

    def test_nested_lockfile_is_not_root(self) -> None:
        result = compute_affected([FileChange(MODIFIED, "src/core/poetry.lock", "src/core/poetry.lock")], make_graph())
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("core",))

    def test_custom_root_configs(self) -> None:
        change = FileChange(MODIFIED, "ci/global.yml", "ci/global.yml")
        result = compute_affected([change], make_graph(), root_configs=("ci/*.yml",))
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.direct, ("api", "cli", "core", "docs"))

    def test_deleting_root_config_invalidates(self) -> None:
        result = compute_affected([FileChange(DELETED, "pyproject.toml", None)], make_graph())
        self.assertTrue(result.root_invalidated)


class TestPlanTestBatches(unittest.TestCase):
    def test_first_fit_decreasing_is_deterministic(self) -> None:
        graph = make_graph()
        names = ["docs", "cli", "core", "api"]
        batches = plan_test_batches(names, graph, max_batch_weight=4)
        self.assertEqual(
            batches,
            (
                TestBatch(("cli", "core"), ("pytest tests/cli", "pytest tests/core"), 4),
                TestBatch(("api", "docs"), ("pytest tests/api", "make docs"), 3),
            ),
        )
        self.assertEqual(plan_test_batches(reversed(names), graph, 4), batches)

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(["core", "cli"], make_graph(), max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("core",), ("cli",)])
        self.assertEqual(batches[0].weight, 3)

    def test_identical_commands_deduplicated(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), "pytest -q", weight=1),
                Target("b", ("b/**",), "pytest -q", weight=1),
            ]
        )
        (batch,) = plan_test_batches(["b", "a", "a"], graph, max_batch_weight=10)
        self.assertEqual(batch, TestBatch(("a", "b"), ("pytest -q",), 2))

    def test_empty_and_invalid_budget(self) -> None:
        self.assertEqual(plan_test_batches([], make_graph(), 5), ())
        with self.assertRaises(ValueError):
            plan_test_batches(["core"], make_graph(), 0)


if __name__ == "__main__":
    unittest.main()
