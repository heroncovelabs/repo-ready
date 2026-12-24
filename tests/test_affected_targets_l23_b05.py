import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    TestBatch,
    glob_match,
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


def _diff(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


MODIFIED_DIFF = _diff(
    """
    diff --git a/src/core/util.py b/src/core/util.py
    index 1111111..2222222 100644
    --- a/src/core/util.py
    +++ b/src/core/util.py
    @@ -3,4 +3,5 @@ def helper():
     context
    -old line
    +new line
    +another line
     context
     context
    @@ -20 +21,0 @@
    -removed tail
    """
)


def _graph(root_configs=None) -> TargetGraph:
    targets = [
        Target("core", ("src/core/**",), test_command="pytest tests/core", weight=3),
        Target("api", ("src/api/**",), deps=("core",), test_command="pytest tests/api", weight=2),
        Target("cli", ("src/cli/*.py",), deps=("api",), test_command="pytest tests/cli", weight=1),
        Target("docs", ("docs/**/*.md",), test_command="make docs", weight=4),
    ]
    if root_configs is None:
        return TargetGraph(targets)
    return TargetGraph(targets, root_configs=root_configs)


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse_unified_diff(MODIFIED_DIFF)
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.old_path, "src/core/util.py")
        self.assertEqual(change.new_path, "src/core/util.py")
        first, second = change.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (3, 4, 3, 5))
        self.assertEqual(first.deleted_lines, (4,))
        self.assertEqual(first.added_lines, (4, 5))
        self.assertEqual(first.added_ranges, ((4, 5),))
        self.assertEqual((second.old_count, second.new_count), (1, 0))
        self.assertEqual(second.deleted_ranges, ((20, 20),))
        self.assertFalse(change.is_binary)

    def test_added_file(self) -> None:
        diff = _diff(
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
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.path, "src/api/new.py")
        self.assertEqual(change.hunks[0].added_ranges, ((1, 2),))

    def test_deleted_file(self) -> None:
        diff = _diff(
            """
            diff --git a/src/core/gone.py b/src/core/gone.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/src/core/gone.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            --- looks like a header but is content
            -c
            """
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, DELETED)
        self.assertIsNone(change.new_path)
        self.assertEqual(change.path, "src/core/gone.py")
        self.assertEqual(change.hunks[0].deleted_lines, (1, 2, 3))

    def test_pure_rename_without_hunks(self) -> None:
        diff = _diff(
            """
            diff --git a/src/core/old.py b/src/api/new.py
            similarity index 100%
            rename from src/core/old.py
            rename to src/api/new.py
            """
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.paths, ("src/core/old.py", "src/api/new.py"))
        self.assertEqual(change.hunks, ())

    def test_rename_with_edits(self) -> None:
        diff = _diff(
            """
            diff --git a/lib/a.py b/lib/b.py
            similarity index 90%
            rename from lib/a.py
            rename to lib/b.py
            index 5555555..6666666 100644
            --- a/lib/a.py
            +++ b/lib/b.py
            @@ -1 +1 @@
            -x = 1
            +x = 2
            """
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(change.status, RENAMED)
        self.assertEqual((change.old_path, change.new_path), ("lib/a.py", "lib/b.py"))
        self.assertEqual(change.hunks[0].added_lines, (1,))

    def test_binary_files(self) -> None:
        diff = _diff(
            """
            diff --git a/assets/logo.png b/assets/logo.png
            new file mode 100644
            index 0000000..7777777
            Binary files /dev/null and b/assets/logo.png differ
            diff --git a/assets/icon.png b/assets/icon.png
            index 8888888..9999999 100644
            GIT binary patch
            literal 4
            LcmZ?wbhEHbP0l+XkK
            """
        )
        added, modified = parse_unified_diff(diff)
        self.assertTrue(added.is_binary)
        self.assertEqual(added.status, ADDED)
        self.assertEqual(added.new_path, "assets/logo.png")
        self.assertTrue(modified.is_binary)
        self.assertEqual(modified.status, MODIFIED)
        self.assertEqual(modified.hunks, ())

    def test_plain_unified_diff_with_timestamps(self) -> None:
        diff = _diff(
            """
            --- a/one.txt\t2026-01-01 00:00:00
            +++ b/one.txt\t2026-01-02 00:00:00
            @@ -1 +1 @@
            -a
            +b
            --- a/two.txt
            +++ b/two.txt
            @@ -1,0 +2 @@
            +c
            """
        )
        one, two = parse_unified_diff(diff)
        self.assertEqual(one.path, "one.txt")
        self.assertEqual(two.path, "two.txt")
        self.assertEqual(two.hunks[0].added_lines, (2,))

    def test_quoted_paths_and_spaces(self) -> None:
        diff = _diff(
            """
            diff --git "a/dir/caf\\303\\251.txt" "b/dir/caf\\303\\251.txt"
            deleted file mode 100644
            diff --git a/my file.txt b/my file.txt
            new file mode 100644
            """
        )
        deleted, added = parse_unified_diff(diff)
        self.assertEqual(deleted.old_path, "dir/caf\u00e9.txt")
        self.assertEqual(deleted.status, DELETED)
        self.assertEqual(added.new_path, "my file.txt")

    def test_preamble_and_no_newline_marker_ignored(self) -> None:
        diff = "commit message\n\n" + MODIFIED_DIFF.replace(
            "-removed tail\n", "-removed tail\n\\ No newline at end of file\n"
        )
        (change,) = parse_unified_diff(diff)
        self.assertEqual(len(change.hunks), 2)

    def test_truncated_hunk_raises(self) -> None:
        diff = _diff(
            """
            --- a/x.py
            +++ b/x.py
            @@ -1,3 +1,3 @@
             a
            """
        )
        with self.assertRaises(DiffParseError):
            parse_unified_diff(diff)

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), [])


class TestPathTraversal(unittest.TestCase):
    def test_validate_path_rejects_unsafe(self) -> None:
        for bad in ("../etc/passwd", "a/../../b", "/etc/passwd", "C:/win", "..", "", "a\x00b", "..\\x"):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
                validate_path(bad)

    def test_validate_path_normalises_safe(self) -> None:
        self.assertEqual(validate_path("./src//a.py"), "src/a.py")
        self.assertEqual(validate_path("src/..hidden/a.py"), "src/..hidden/a.py")

    def test_dotdot_in_diff_header_rejected(self) -> None:
        diff = _diff(
            """
            diff --git a/../secret b/../secret
            --- a/../secret
            +++ b/../secret
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_absolute_path_in_plain_diff_rejected(self) -> None:
        diff = _diff(
            """
            --- /etc/hosts
            +++ /etc/hosts
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_traversal_in_rename_target_rejected(self) -> None:
        diff = _diff(
            """
            diff --git a/ok.py b/ok.py
            rename from ok.py
            rename to ../escape.py
            """
        )
        with self.assertRaises(PathTraversalError):
            parse_unified_diff(diff)

    def test_affected_by_rejects_unsafe_change(self) -> None:
        change = FileChange(MODIFIED, "src/../../x", "src/../../x")
        with self.assertRaises(PathTraversalError):
            _graph().affected_by([change])

    def test_graph_rejects_unsafe_globs(self) -> None:
        with self.assertRaises(PathTraversalError):
            TargetGraph([Target("bad", ("../**",))])


class TestGlobMatch(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(glob_match("src/**", "src/a/b.py"))
        self.assertTrue(glob_match("src/**", "src"))
        self.assertTrue(glob_match("docs/**/*.md", "docs/x.md"))
        self.assertTrue(glob_match("docs/**/*.md", "docs/a/b/x.md"))
        self.assertTrue(glob_match("src/cli/*.py", "src/cli/main.py"))
        self.assertFalse(glob_match("src/cli/*.py", "src/cli/sub/main.py"))
        self.assertTrue(glob_match("file?.txt", "file1.txt"))
        self.assertFalse(glob_match("file?.txt", "file/.txt"))
        self.assertFalse(glob_match("a.py", "a_py"))


class TestAffectedTargets(unittest.TestCase):
    def test_direct_and_transitive_propagation(self) -> None:
        result = _graph().affected_by(parse_unified_diff(MODIFIED_DIFF))
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli"))
        self.assertEqual(result.affected, ("api", "cli", "core"))
        self.assertFalse(result.root_invalidated)

    def test_leaf_change_has_no_transitive(self) -> None:
        result = _graph().affected_by([FileChange(MODIFIED, "src/cli/main.py", "src/cli/main.py")])
        self.assertEqual(result.direct, ("cli",))
        self.assertEqual(result.transitive, ())

    def test_rename_affects_both_owners(self) -> None:
        change = FileChange(RENAMED, "docs/guide.md", "src/api/guide.md")
        result = _graph().affected_by([change])
        self.assertEqual(result.direct, ("api", "docs"))
        self.assertEqual(result.transitive, ("cli",))

    def test_deletion_affects_old_owner(self) -> None:
        change = FileChange(DELETED, "src/api/routes.py", None)
        result = _graph().affected_by([change])
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.affected, ("api", "cli"))

    def test_unowned_paths_reported(self) -> None:
        result = _graph().affected_by([FileChange(ADDED, None, "scripts/tool.sh")])
        self.assertEqual(result.affected, ())
        self.assertEqual(result.unowned_paths, ("scripts/tool.sh",))

    def test_root_lockfile_invalidates_all(self) -> None:
        changes = [
            FileChange(MODIFIED, "requirements.lock", "requirements.lock"),
            FileChange(MODIFIED, "src/cli/main.py", "src/cli/main.py"),
        ]
        result = _graph().affected_by(changes)
        self.assertTrue(result.root_invalidated)
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.affected, ("api", "cli", "core", "docs"))
        self.assertEqual(result.direct, ("cli",))

    def test_nested_lockfile_is_not_root(self) -> None:
        result = _graph().affected_by([FileChange(MODIFIED, "src/api/package.json", "src/api/package.json")])
        self.assertFalse(result.root_invalidated)
        self.assertEqual(result.affected, ("api", "cli"))

    def test_custom_root_config_globs(self) -> None:
        graph = _graph(root_configs=(".github/workflows/*.yml",))
        result = graph.affected_by([FileChange(ADDED, None, ".github/workflows/ci.yml")])
        self.assertEqual(result.affected, ("api", "cli", "core", "docs"))
        untouched = graph.affected_by([FileChange(MODIFIED, "pyproject.toml", "pyproject.toml")])
        self.assertFalse(untouched.root_invalidated)

    def test_root_config_rename_from_counts(self) -> None:
        result = _graph().affected_by([FileChange(RENAMED, "pyproject.toml", "old/pyproject.toml")])
        self.assertEqual(result.root_triggers, ("pyproject.toml",))

    def test_end_to_end_from_diff_text(self) -> None:
        diff = MODIFIED_DIFF + _diff(
            """
            diff --git a/poetry.lock b/poetry.lock
            index aaaaaaa..bbbbbbb 100644
            --- a/poetry.lock
            +++ b/poetry.lock
            @@ -1 +1 @@
            -x
            +y
            """
        )
        result = _graph().affected_by(parse_unified_diff(diff))
        self.assertEqual(result.root_triggers, ("poetry.lock",))
        self.assertEqual(len(result.affected), 4)


class TestGraphValidation(unittest.TestCase):
    def test_unknown_dependency(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("missing",))])

    def test_duplicate_target(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",)), Target("a", ("b/**",))])

    def test_cycle_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))])

    def test_non_positive_weight_rejected(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ("a/**",), weight=0)])


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        batches = plan_test_batches(_graph(), ["core", "api", "cli", "docs"], max_batch_weight=5)
        self.assertEqual(
            batches,
            [
                TestBatch(("cli", "docs"), ("make docs", "pytest tests/cli"), 5),
                TestBatch(("api", "core"), ("pytest tests/api", "pytest tests/core"), 5),
            ],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = _graph()
        forward = plan_test_batches(graph, ["core", "api", "cli", "docs"], 4)
        backward = plan_test_batches(graph, ("docs", "cli", "api", "core", "api"), 4)
        self.assertEqual(forward, backward)

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(_graph(), ["docs", "cli"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("docs",), ("cli",)])
        self.assertEqual(batches[0].weight, 4)

    def test_shared_commands_deduplicated(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), test_command="pytest", weight=1),
                Target("b", ("b/**",), test_command="pytest", weight=1),
                Target("c", ("c/**",), weight=1),
            ]
        )
        (batch,) = plan_test_batches(graph, ["a", "b", "c"], 10)
        self.assertEqual(batch.commands, ("pytest",))
        self.assertEqual(batch.targets, ("a", "b", "c"))

    def test_empty_plan(self) -> None:
        self.assertEqual(plan_test_batches(_graph(), [], 5), [])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(_graph(), ["core"], 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(_graph(), ["nope"], 5)

    def test_plan_from_affected_result(self) -> None:
        graph = _graph()
        result = graph.affected_by(parse_unified_diff(MODIFIED_DIFF))
        batches = plan_test_batches(graph, result.affected, max_batch_weight=3)
        self.assertEqual([b.targets for b in batches], [("core",), ("api", "cli")])
        self.assertEqual(sum(b.weight for b in batches), 6)


if __name__ == "__main__":
    unittest.main()
