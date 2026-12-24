import textwrap
import unittest

from repo_ready.affected_targets_l23_c05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    compute_impact,
    compute_impact_from_diff,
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


def graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("libs/core/**",), test_command="pytest libs/core", weight=3),
            Target("api", ("services/api/**",), deps=("core",), test_command="pytest services/api", weight=2),
            Target("web", ("apps/web/**",), deps=("api",), test_command="npm test --prefix apps/web", weight=4),
            Target("docs", ("docs/**", "*.md"), test_command="mkdocs build --strict", weight=1),
        ]
    )


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/libs/core/a.py b/libs/core/a.py
            index 1111111..2222222 100644
            --- a/libs/core/a.py
            +++ b/libs/core/a.py
            @@ -1,4 +1,5 @@
             keep
            -old1
            -old2
            +new1
            +new2
            +new3
             keep
            @@ -10,2 +11,3 @@ def f():
             ctx
            +--- not a header
             ctx
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "libs/core/a.py")
        self.assertIsNone(change.old_path)
        self.assertEqual(len(change.hunks), 2)
        first, second = change.hunks
        self.assertEqual(first.old_range, (1, 4))
        self.assertEqual(first.new_range, (1, 5))
        self.assertEqual(first.added_lines, (2, 3, 4))
        self.assertEqual(first.removed_lines, (2, 3))
        self.assertEqual(second.added_lines, (12,))
        self.assertEqual(change.added_ranges, ((2, 4), (12, 12)))
        self.assertEqual(change.removed_ranges, ((2, 3),))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/docs/new.md b/docs/new.md
            new file mode 100644
            index 0000000..3333333
            --- /dev/null
            +++ b/docs/new.md
            @@ -0,0 +1,2 @@
            +line one
            +line two
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertEqual(change.path, "docs/new.md")
        self.assertIsNone(change.hunks[0].old_range)
        self.assertEqual(change.added_ranges, ((1, 2),))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/services/api/gone.py b/services/api/gone.py
            deleted file mode 100644
            index 4444444..0000000
            --- a/services/api/gone.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            -b
            -c
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "services/api/gone.py")
        self.assertEqual(change.paths, ("services/api/gone.py",))
        self.assertEqual(change.removed_ranges, ((1, 3),))
        self.assertIsNone(change.hunks[0].new_range)

    def test_pure_rename_without_hunks(self) -> None:
        (change,) = parse(
            """
            diff --git a/libs/core/old.py b/services/api/new.py
            similarity index 100%
            rename from libs/core/old.py
            rename to services/api/new.py
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "libs/core/old.py")
        self.assertEqual(change.path, "services/api/new.py")
        self.assertEqual(change.paths, ("libs/core/old.py", "services/api/new.py"))
        self.assertEqual(change.hunks, ())

    def test_rename_with_edits_and_quoted_path(self) -> None:
        (change,) = parse(
            """
            diff --git "a/docs/old name.md" "b/docs/new name.md"
            similarity index 90%
            rename from "docs/old name.md"
            rename to "docs/new name.md"
            --- "a/docs/old name.md"
            +++ "b/docs/new name.md"
            @@ -2 +2 @@
            -x
            +y
            """
        )
        self.assertEqual(change.status, RENAMED)
        self.assertEqual(change.old_path, "docs/old name.md")
        self.assertEqual(change.path, "docs/new name.md")
        self.assertEqual(change.added_ranges, ((2, 2),))
        self.assertEqual(change.removed_ranges, ((2, 2),))

    def test_binary_files(self) -> None:
        changes = parse(
            """
            diff --git a/apps/web/logo.png b/apps/web/logo.png
            new file mode 100644
            index 0000000..5555555
            Binary files /dev/null and b/apps/web/logo.png differ
            diff --git a/apps/web/icon.png b/apps/web/icon.png
            index 6666666..7777777 100644
            GIT binary patch
            literal 4
            LcmZQzWMT#Y01f~L
            """
        )
        self.assertEqual([c.status for c in changes], [ADDED, MODIFIED])
        self.assertTrue(all(c.is_binary for c in changes))
        self.assertEqual([c.hunks for c in changes], [(), ()])

    def test_plain_unified_diff_and_no_newline_marker(self) -> None:
        changes = parse(
            """
            --- a/one.txt\t2024-01-01 00:00:00
            +++ b/one.txt\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -a
            \\ No newline at end of file
            +b
            \\ No newline at end of file
            --- a/two.txt
            +++ b/two.txt
            @@ -5,0 +6,1 @@
            +c
            """
        )
        self.assertEqual([c.path for c in changes], ["one.txt", "two.txt"])
        self.assertEqual(changes[0].added_ranges, ((1, 1),))
        self.assertEqual(changes[1].added_ranges, ((6, 6),))

    def test_malformed_and_truncated_hunks(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x
                +++ b/x
                @@ -1 +1 bogus
                """
            )
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x
                +++ b/x
                @@ -1,3 +1,3 @@
                 only one line
                """
            )

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class TestPathTraversal(unittest.TestCase):
    def test_validate_repo_path(self) -> None:
        self.assertEqual(validate_repo_path("a/b..c/d.py"), "a/b..c/d.py")
        for bad in ("../etc/passwd", "a/../../b", "a/..", "/etc/passwd", "C:/x", "a\\b", ""):
            with self.subTest(path=bad), self.assertRaises(PathTraversalError):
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

    def test_parser_rejects_absolute_rename_target(self) -> None:
        with self.assertRaises(PathTraversalError):
            parse(
                """
                diff --git a/ok.txt b/ok.txt
                rename from ok.txt
                rename to /etc/cron.d/evil
                """
            )

    def test_parser_rejects_absolute_plain_header(self) -> None:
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

    def test_graph_rejects_traversal_paths(self) -> None:
        with self.assertRaises(PathTraversalError):
            graph().direct_targets("libs/core/../../x")
        with self.assertRaises(PathTraversalError):
            compute_impact(graph(), [FileChange(path="/abs/path", status=MODIFIED)])


class TestGlobMatch(unittest.TestCase):
    def test_semantics(self) -> None:
        self.assertTrue(glob_match("libs/core/**", "libs/core/a/b.py"))
        self.assertTrue(glob_match("**/*.py", "x.py"))
        self.assertTrue(glob_match("**/*.py", "a/b/x.py"))
        self.assertTrue(glob_match("src/**/test_?.py", "src/test_a.py"))
        self.assertFalse(glob_match("*.md", "docs/readme.md"))
        self.assertFalse(glob_match("libs/core/*", "libs/core/a/b.py"))
        self.assertFalse(glob_match("libs/core/**", "libs/corex/a.py"))
        self.assertFalse(glob_match("a.b", "axb"))


class TestImpact(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        report = compute_impact(graph(), [FileChange(path="libs/core/util.py", status=MODIFIED)])
        self.assertEqual(report.direct, ("core",))
        self.assertEqual(report.transitive, ("api", "web"))
        self.assertEqual(report.affected, ("api", "core", "web"))
        self.assertFalse(report.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        report = compute_impact(graph(), [FileChange(path="apps/web/index.ts", status=MODIFIED)])
        self.assertEqual(report.affected, ("web",))

    def test_rename_affects_both_sides(self) -> None:
        diff = """
            diff --git a/docs/guide.md b/services/api/guide.md
            similarity index 100%
            rename from docs/guide.md
            rename to services/api/guide.md
        """
        report = compute_impact_from_diff(graph(), textwrap.dedent(diff).lstrip("\n"))
        self.assertEqual(report.direct, ("api", "docs"))
        self.assertEqual(report.transitive, ("web",))

    def test_deletion_affects_owner_and_dependents(self) -> None:
        diff = """
            diff --git a/services/api/gone.py b/services/api/gone.py
            deleted file mode 100644
            --- a/services/api/gone.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
        """
        report = compute_impact_from_diff(graph(), textwrap.dedent(diff).lstrip("\n"))
        self.assertEqual(report.direct, ("api",))
        self.assertEqual(report.transitive, ("web",))

    def test_root_invalidation_triggers_all_targets(self) -> None:
        changes = [
            FileChange(path="requirements.lock", status=MODIFIED),
            FileChange(path="docs/a.md", status=MODIFIED),
        ]
        report = compute_impact(graph(), changes)
        self.assertTrue(report.root_invalidated)
        self.assertEqual(report.root_triggers, ("requirements.lock",))
        self.assertEqual(report.affected, ("api", "core", "docs", "web"))

    def test_nested_lockfile_is_not_root_config(self) -> None:
        report = compute_impact(graph(), [FileChange(path="apps/web/package-lock.json", status=MODIFIED)])
        self.assertFalse(report.root_invalidated)
        self.assertEqual(report.affected, ("web",))

    def test_custom_root_patterns_and_unmatched_paths(self) -> None:
        changes = [FileChange(path="tools/ci.cfg", status=MODIFIED)]
        report = compute_impact(graph(), changes, root_patterns=())
        self.assertEqual(report.affected, ())
        self.assertEqual(report.unmatched_paths, ("tools/ci.cfg",))
        report = compute_impact(graph(), changes, root_patterns=("tools/*.cfg",))
        self.assertTrue(report.root_invalidated)
        self.assertEqual(len(report.affected), 4)

    def test_cycles_terminate(self) -> None:
        cyclic = TargetGraph([Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))])
        report = compute_impact(cyclic, [FileChange(path="a/x", status=MODIFIED)])
        self.assertEqual(report.direct, ("a",))
        self.assertEqual(report.transitive, ("b",))

    def test_invalid_graphs(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), weight=0)])


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_is_deterministic(self) -> None:
        names = ["docs", "web", "core", "api"]
        batches = plan_test_batches(graph(), names, max_batch_weight=5)
        self.assertEqual([b.targets for b in batches], [("docs", "web"), ("api", "core")])
        self.assertEqual([b.weight for b in batches], [5, 5])
        self.assertEqual(batches[0].commands, ("npm test --prefix apps/web", "mkdocs build --strict"))
        self.assertEqual(batches, plan_test_batches(graph(), reversed(names), max_batch_weight=5))

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(graph(), ["web", "docs"], max_batch_weight=2)
        self.assertEqual([b.targets for b in batches], [("web",), ("docs",)])
        self.assertEqual(batches[0].weight, 4)

    def test_shared_commands_deduplicated_and_untested_skipped(self) -> None:
        shared = TargetGraph(
            [
                Target("a", ("a/**",), test_command="make test", weight=2),
                Target("b", ("b/**",), test_command="make test", weight=3),
                Target("c", ("c/**",)),
            ]
        )
        (batch,) = plan_test_batches(shared, ["a", "b", "c"], max_batch_weight=10)
        self.assertEqual(batch.commands, ("make test",))
        self.assertEqual(batch.targets, ("a", "b"))
        self.assertEqual(batch.weight, 3)

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(plan_test_batches(graph(), [], max_batch_weight=3), ())
        with self.assertRaises(ValueError):
            plan_test_batches(graph(), ["core"], max_batch_weight=0)


if __name__ == "__main__":
    unittest.main()
