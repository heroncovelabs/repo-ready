import textwrap
import unittest

from repo_ready.affected_targets_l23_a05 import (
    Target,
    TargetGraph,
    TargetGraphError,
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
    Hunk,
    UnsafePathError,
    parse_unified_diff,
    validate_path,
)


def parse(text: str) -> tuple[FileChange, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def make_graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), weight=5, test_command="pytest -q tests/core"),
            Target("api", ("src/api/**",), deps=("core",), weight=3,
                   test_command="pytest -q tests/api"),
            Target("cli", ("src/cli/*.py",), deps=("api",), weight=2,
                   test_command="pytest -q tests/cli"),
            Target("docs", ("docs/**", "*.md"), weight=1, test_command="make docs"),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_with_exact_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/a.py b/src/core/a.py
            index 1111111..2222222 100644
            --- a/src/core/a.py
            +++ b/src/core/a.py
            @@ -3,3 +3,4 @@ def f():
             keep
            --- not a header
            +++ not a header either
            +added
             keep
            @@ -20 +21,0 @@
            -gone
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/a.py")
        self.assertEqual(change.hunks, (Hunk(3, 3, 3, 4), Hunk(20, 1, 21, 0)))
        self.assertEqual(change.hunks[0].old_range, (3, 5))
        self.assertEqual(change.hunks[0].new_range, (3, 6))
        self.assertIsNone(change.hunks[1].new_range)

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
        self.assertEqual((change.old_path, change.new_path), (None, "src/api/new.py"))
        self.assertIsNone(change.hunks[0].old_range)
        self.assertEqual(change.hunks[0].new_range, (1, 2))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/cli/old.py b/src/cli/old.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/src/cli/old.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -one
            -two
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "src/cli/old.py")
        self.assertEqual(change.paths, ("src/cli/old.py",))
        self.assertEqual(change.hunks[0].old_range, (1, 2))

    def test_pure_rename_and_rename_with_edits(self) -> None:
        pure, edited = parse(
            """
            diff --git a/src/core/x.py b/src/api/x.py
            similarity index 100%
            rename from src/core/x.py
            rename to src/api/x.py
            diff --git a/docs/a.md b/docs/b.md
            similarity index 90%
            rename from docs/a.md
            rename to docs/b.md
            index 5555555..6666666 100644
            --- a/docs/a.md
            +++ b/docs/b.md
            @@ -1 +1 @@
            -old
            +new
            """
        )
        self.assertEqual(pure.status, RENAMED)
        self.assertEqual(pure.paths, ("src/core/x.py", "src/api/x.py"))
        self.assertEqual(pure.hunks, ())
        self.assertEqual(edited.status, RENAMED)
        self.assertEqual((edited.old_path, edited.new_path), ("docs/a.md", "docs/b.md"))
        self.assertEqual(edited.hunks, (Hunk(1, 1, 1, 1),))

    def test_binary_files(self) -> None:
        added, patched = parse(
            """
            diff --git a/img/logo.png b/img/logo.png
            new file mode 100644
            index 0000000..7777777
            Binary files /dev/null and b/img/logo.png differ
            diff --git a/img/icon.png b/img/icon.png
            index 8888888..9999999 100644
            GIT binary patch
            literal 4
            LcmZ?wbN>Ja

            """
        )
        self.assertEqual((added.status, added.binary, added.path), (ADDED, True, "img/logo.png"))
        self.assertEqual((patched.status, patched.binary), (MODIFIED, True))
        self.assertEqual(patched.hunks, ())

    def test_plain_diff_without_git_header_and_quoted_paths(self) -> None:
        first, second = parse(
            """
            --- a/one.txt
            +++ b/one.txt
            @@ -1 +1 @@
            -a
            +b
            diff --git "a/sp ace/caf\\303\\251.txt" "b/sp ace/caf\\303\\251.txt"
            --- "a/sp ace/caf\\303\\251.txt"
            +++ "b/sp ace/caf\\303\\251.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(first.path, "one.txt")
        self.assertEqual(second.path, "sp ace/café.txt")

    def test_preamble_and_no_newline_marker_are_ignored(self) -> None:
        (change,) = parse(
            """
            commit abc
            Subject: tweak
            diff --git a/a.txt b/a.txt
            --- a/a.txt
            +++ b/a.txt
            @@ -1 +1 @@
            -a
            \\ No newline at end of file
            +b
            \\ No newline at end of file
            """
        )
        self.assertEqual(change.hunks, (Hunk(1, 1, 1, 1),))

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_truncated_hunk_is_an_error(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/a.txt
                +++ b/a.txt
                @@ -1,3 +1,3 @@
                 a
                """
            )


class TestPathTraversal(unittest.TestCase):
    def test_validate_path_rejects_unsafe_paths(self) -> None:
        for bad in ("../etc/passwd", "src/../../x", "/etc/passwd", "C:/x", "\\x",
                    "a\\..\\b", "", "a\x00b"):
            with self.subTest(path=bad), self.assertRaises(UnsafePathError):
                validate_path(bad)
        self.assertEqual(validate_path("src/..hidden/a..b"), "src/..hidden/a..b")

    def test_parser_fails_closed_on_traversal_headers(self) -> None:
        diffs = {
            "git header": "diff --git a/../x b/../x\n",
            "file header": "--- a/ok\n+++ b/../../x\n@@ -1 +1 @@\n-a\n+b\n",
            "absolute": "--- /etc/passwd\n+++ /etc/passwd\n",
            "rename": "diff --git a/ok b/ok\nrename from ok\nrename to ../escaped\n",
            "quoted": 'diff --git "a/../x" "b/../x"\n',
        }
        for label, text in diffs.items():
            with self.subTest(label), self.assertRaises(UnsafePathError):
                parse_unified_diff(text)

    def test_compute_affected_rejects_unsafe_change_records(self) -> None:
        change = FileChange(MODIFIED, "/abs/path", "/abs/path")
        with self.assertRaises(UnsafePathError):
            compute_affected([change], make_graph())


class TestGlobMatch(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(glob_match("src/core/**", "src/core/a/b.py"))
        self.assertTrue(glob_match("**/*.md", "README.md"))
        self.assertTrue(glob_match("**/*.md", "docs/x/README.md"))
        self.assertTrue(glob_match("src/cli/*.py", "src/cli/main.py"))
        self.assertFalse(glob_match("src/cli/*.py", "src/cli/sub/main.py"))
        self.assertTrue(glob_match("file?.txt", "file1.txt"))
        self.assertFalse(glob_match("file?.txt", "file/.txt"))
        self.assertFalse(glob_match("a.b", "axb"))


class TestTargetGraph(unittest.TestCase):
    def test_rejects_invalid_graphs(self) -> None:
        cases = {
            "duplicate": [Target("a", ()), Target("a", ())],
            "unknown dep": [Target("a", (), deps=("b",))],
            "cycle": [Target("a", (), deps=("b",)), Target("b", (), deps=("a",))],
            "weight": [Target("a", (), weight=0)],
        }
        for label, targets in cases.items():
            with self.subTest(label), self.assertRaises(TargetGraphError):
                TargetGraph(targets)

    def test_direct_and_transitive_propagation(self) -> None:
        (change,) = parse(
            """
            --- a/src/core/model.py
            +++ b/src/core/model.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        result = compute_affected([change], make_graph())
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli"))
        self.assertEqual(result.all, ("api", "cli", "core"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        change = FileChange(MODIFIED, "src/cli/main.py", "src/cli/main.py")
        result = compute_affected([change], make_graph())
        self.assertEqual((result.direct, result.transitive), (("cli",), ()))

    def test_rename_affects_both_source_and_destination_targets(self) -> None:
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

    def test_deletion_affects_owner_of_removed_path(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/api/old.py b/src/api/old.py
            deleted file mode 100644
            --- a/src/api/old.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            """
        )
        result = compute_affected([change], make_graph())
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("cli",))

    def test_unowned_paths_are_reported(self) -> None:
        change = FileChange(ADDED, None, "scripts/tool.sh")
        result = compute_affected([change], make_graph())
        self.assertEqual(result.all, ())
        self.assertEqual(result.unowned_paths, ("scripts/tool.sh",))


class TestRootInvalidation(unittest.TestCase):
    def test_lockfile_change_triggers_all_targets(self) -> None:
        changes = [
            FileChange(MODIFIED, "requirements.lock", "requirements.lock"),
            FileChange(MODIFIED, "docs/a.md", "docs/a.md"),
        ]
        result = compute_affected(changes, make_graph())
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.all, ("api", "cli", "core", "docs"))
        self.assertEqual(result.unowned_paths, ())

    def test_workflow_and_custom_root_patterns(self) -> None:
        workflow = FileChange(ADDED, None, ".github/workflows/ci.yml")
        self.assertTrue(compute_affected([workflow], make_graph()).root_invalidated)
        custom = FileChange(MODIFIED, "tox.ini", "tox.ini")
        self.assertFalse(compute_affected([custom], make_graph()).root_invalidated)
        result = compute_affected([custom], make_graph(), root_patterns=("tox.ini",))
        self.assertEqual(result.all, ("api", "cli", "core", "docs"))

    def test_nested_lockfile_is_not_root(self) -> None:
        change = FileChange(MODIFIED, "src/core/requirements.lock", "src/core/requirements.lock")
        result = compute_affected([change], make_graph())
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.direct, ("core",))


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_is_deterministic(self) -> None:
        graph = make_graph()
        batches = plan_test_batches(graph, ["docs", "cli", "core", "api"], 6)
        self.assertEqual(
            [(b.targets, b.weight) for b in batches],
            [(("core", "docs"), 6), (("api", "cli"), 5)],
        )
        self.assertEqual(batches[0].commands, ("pytest -q tests/core", "make docs"))
        again = plan_test_batches(graph, ["api", "core", "cli", "docs", "api"], 6)
        self.assertEqual(batches, again)

    def test_oversized_target_gets_own_batch_and_commands_dedupe(self) -> None:
        graph = TargetGraph(
            [
                Target("big", (), weight=10),
                Target("a", (), weight=1, test_command="pytest -q"),
                Target("b", (), weight=1, test_command="pytest -q"),
            ]
        )
        batches = plan_test_batches(graph, ["a", "b", "big"], 4)
        self.assertEqual(batches[0].targets, ("big",))
        self.assertEqual(batches[0].commands, ("pytest -q big",))
        self.assertEqual(batches[1].targets, ("a", "b"))
        self.assertEqual(batches[1].commands, ("pytest -q",))

    def test_invalid_budget_and_empty_plan(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(make_graph(), ["core"], 0)
        self.assertEqual(plan_test_batches(make_graph(), [], 5), ())

    def test_plan_from_diff_end_to_end(self) -> None:
        diff = textwrap.dedent(
            """\
            diff --git a/src/api/views.py b/src/api/views.py
            --- a/src/api/views.py
            +++ b/src/api/views.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        affected, batches = plan_from_diff(diff, make_graph(), max_batch_weight=10)
        self.assertEqual(affected.all, ("api", "cli"))
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].commands, ("pytest -q tests/api", "pytest -q tests/cli"))


if __name__ == "__main__":
    unittest.main()
