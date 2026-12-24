import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraph,
    TargetGraphError,
    affected_targets,
    analyze_diff,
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
    UnsafePathError,
    parse_unified_diff,
)


def parse(text: str):
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def make_graph(**kwargs) -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), test_command="pytest tests/core", weight=3),
            Target(
                "api",
                ("src/api/**",),
                deps=("core",),
                test_command="pytest tests/api",
                weight=2,
            ),
            Target(
                "cli",
                ("src/cli/*.py",),
                deps=("api",),
                test_command="pytest tests/cli",
                weight=1,
            ),
            Target("docs", ("docs/**", "*.md"), test_command="make docs", weight=1),
            Target("assets", ("assets/**",)),
        ],
        **kwargs,
    )


def modified(path: str) -> FileChange:
    return FileChange(path=path, status=MODIFIED, old_path=path)


class TestDiffParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (change,) = parse(
            """
            diff --git a/src/core/m.py b/src/core/m.py
            index 1111111..2222222 100644
            --- a/src/core/m.py
            +++ b/src/core/m.py
            @@ -10,6 +10,7 @@ def f():
             keep
            -old1
            -old2
            +new1
            +new2
            +new3
             keep
             keep
             keep
            @@ -40 +41,0 @@
            -gone
            \\ No newline at end of file
            """
        )
        self.assertEqual(change.status, MODIFIED)
        self.assertEqual(change.path, "src/core/m.py")
        self.assertEqual(change.old_path, "src/core/m.py")
        self.assertEqual(len(change.hunks), 2)
        self.assertEqual(change.hunks[0].old_start, 10)
        self.assertEqual(change.hunks[0].new_count, 7)
        self.assertEqual(change.added_lines, ((11, 13),))
        self.assertEqual(change.deleted_lines, ((11, 12), (40, 40)))

    def test_added_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            """
        )
        self.assertEqual(change.status, ADDED)
        self.assertIsNone(change.old_path)
        self.assertEqual(change.added_lines, ((1, 2),))
        self.assertEqual(change.paths, ("new.py",))

    def test_deleted_file(self) -> None:
        (change,) = parse(
            """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -x
            -y
            -z
            """
        )
        self.assertEqual(change.status, DELETED)
        self.assertEqual(change.path, "gone.py")
        self.assertEqual(change.deleted_lines, ((1, 3),))
        self.assertEqual(change.added_lines, ())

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
        self.assertEqual(change.hunks, ())
        self.assertEqual(change.paths, ("src/core/old.py", "src/api/new.py"))

    def test_rename_with_edits(self) -> None:
        (change,) = parse(
            """
            diff --git a/a.py b/b.py
            similarity index 80%
            rename from a.py
            rename to b.py
            --- a/a.py
            +++ b/b.py
            @@ -2 +2 @@
            -old
            +new
            """
        )
        self.assertEqual((change.status, change.old_path, change.path), (RENAMED, "a.py", "b.py"))
        self.assertEqual(change.added_lines, ((2, 2),))

    def test_binary_files(self) -> None:
        changes = parse(
            """
            diff --git a/img.png b/img.png
            index 1111111..2222222 100644
            Binary files a/img.png and b/img.png differ
            diff --git a/new.bin b/new.bin
            new file mode 100644
            index 0000000..3333333
            GIT binary patch
            literal 10
            Rcmb=e@AP?--diff --git
            literal 0
            HcmV?d00001

            diff --git a/old.bin b/old.bin
            deleted file mode 100644
            Binary files a/old.bin and /dev/null differ
            """
        )
        self.assertEqual(
            [(c.path, c.status, c.is_binary) for c in changes],
            [
                ("img.png", MODIFIED, True),
                ("new.bin", ADDED, True),
                ("old.bin", DELETED, True),
            ],
        )
        self.assertTrue(all(c.hunks == () for c in changes))

    def test_header_like_lines_inside_hunk_are_content(self) -> None:
        (change,) = parse(
            """
            diff --git a/notes.txt b/notes.txt
            --- a/notes.txt
            +++ b/notes.txt
            @@ -1,2 +1,2 @@
            --- a/not-a-header
            +++ b/not-a-header
             tail
            """
        )
        self.assertEqual(change.deleted_lines, ((1, 1),))
        self.assertEqual(change.added_lines, ((1, 1),))

    def test_plain_unified_diff_multiple_files(self) -> None:
        changes = parse(
            """
            --- a/x.py\t2024-01-01 00:00:00
            +++ b/x.py\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -1
            +2
            --- a/y.py
            +++ b/y.py
            @@ -5,0 +6 @@
            +added
            """
        )
        self.assertEqual([c.path for c in changes], ["x.py", "y.py"])
        self.assertEqual(changes[1].added_lines, ((6, 6),))

    def test_quoted_paths_and_mode_only_change(self) -> None:
        changes = parse(
            """
            diff --git "a/sp ace\\303\\251.py" "b/sp ace\\303\\251.py"
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual([(c.path, c.status) for c in changes], [("sp ace\u00e9.py", MODIFIED)])

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1,3 +1,3 @@
                 only
                """
            )

    def test_unexpected_hunk_line_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/x.py
                +++ b/x.py
                @@ -1 +1 @@
                ?bogus
                """
            )


class TestPathTraversal(unittest.TestCase):
    def assert_rejected(self, diff: str) -> None:
        with self.assertRaises(UnsafePathError):
            parse(diff)

    def test_dotdot_in_git_header(self) -> None:
        self.assert_rejected(
            """
            diff --git a/../etc/passwd b/../etc/passwd
            --- a/../etc/passwd
            +++ b/../etc/passwd
            @@ -1 +1 @@
            -a
            +b
            """
        )

    def test_dotdot_in_rename_target(self) -> None:
        self.assert_rejected(
            """
            diff --git a/ok.py b/ok.py
            rename from ok.py
            rename to src/../../escape.py
            """
        )

    def test_absolute_path_in_plain_diff(self) -> None:
        self.assert_rejected(
            """
            --- /dev/null
            +++ /etc/cron.d/job
            @@ -0,0 +1 @@
            +x
            """
        )

    def test_windows_style_paths(self) -> None:
        for path in ("C:/Windows/x.py", "src\\..\\..\\x.py", "\\\\server\\share"):
            with self.subTest(path=path):
                with self.assertRaises(UnsafePathError):
                    affected_targets([modified(path)], make_graph())

    def test_unsafe_change_rejected_by_engine(self) -> None:
        with self.assertRaises(UnsafePathError):
            affected_targets([modified("src/core/../../x.py")], make_graph())

    def test_dotdot_inside_name_is_allowed(self) -> None:
        result = affected_targets([modified("src/core/a..b.py")], make_graph())
        self.assertEqual(result.direct, ("core",))


class TestGlobMatch(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = [
            ("src/**", "src/a/b/c.py", True),
            ("src/**/*.py", "src/c.py", True),
            ("src/**/*.py", "src/a/b/c.py", True),
            ("src/*.py", "src/a/c.py", False),
            ("*.md", "README.md", True),
            ("*.md", "docs/README.md", False),
            ("file?.txt", "file1.txt", True),
            ("file[0-9].txt", "filex.txt", False),
            ("file[!0-9].txt", "filex.txt", True),
            ("a.b", "aXb", False),
            ("**", "anything/at/all", True),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(glob_match(pattern, path), expected)


class TestAffectedTargets(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        result = affected_targets([modified("src/core/util.py")], make_graph())
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "cli"))
        self.assertEqual(result.affected, ("api", "cli", "core"))
        self.assertEqual(result.root_triggers, ())

    def test_leaf_change_has_no_transitive(self) -> None:
        result = affected_targets([modified("src/cli/main.py")], make_graph())
        self.assertEqual((result.direct, result.transitive), (("cli",), ()))

    def test_unowned_path_affects_nothing(self) -> None:
        result = affected_targets([modified("scripts/tool.sh")], make_graph())
        self.assertEqual(result.affected, ())

    def test_rename_affects_both_old_and_new_owner(self) -> None:
        change = FileChange(path="src/cli/x.py", status=RENAMED, old_path="docs/x.py")
        result = affected_targets([change], make_graph())
        self.assertEqual(result.direct, ("cli", "docs"))

    def test_deletion_affects_owner_and_dependents(self) -> None:
        changes = parse(
            """
            diff --git a/src/api/routes.py b/src/api/routes.py
            deleted file mode 100644
            --- a/src/api/routes.py
            +++ /dev/null
            @@ -1 +0,0 @@
            -x
            """
        )
        result = affected_targets(changes, make_graph())
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("cli",))

    def test_root_lockfile_invalidates_all(self) -> None:
        result = affected_targets([modified("requirements.lock")], make_graph())
        self.assertEqual(result.root_triggers, ("requirements.lock",))
        self.assertEqual(result.affected, ("api", "assets", "cli", "core", "docs"))

    def test_nested_lockfile_is_not_root(self) -> None:
        result = affected_targets([modified("src/core/requirements.lock")], make_graph())
        self.assertEqual(result.root_triggers, ())
        self.assertEqual(result.affected, ("api", "cli", "core"))

    def test_custom_root_patterns(self) -> None:
        graph = make_graph(root_patterns=("config/*.yaml",))
        self.assertEqual(
            affected_targets([modified("config/ci.yaml")], graph).root_triggers,
            ("config/ci.yaml",),
        )
        self.assertEqual(
            affected_targets([modified("pyproject.toml")], graph).root_triggers, ()
        )

    def test_cycles_terminate(self) -> None:
        graph = TargetGraph(
            [Target("a", ("a/**",), deps=("b",)), Target("b", ("b/**",), deps=("a",))]
        )
        result = affected_targets([modified("a/x")], graph)
        self.assertEqual((result.direct, result.transitive), (("a",), ("b",)))

    def test_graph_validation(self) -> None:
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", ()), Target("a", ())])
        with self.assertRaises(TargetGraphError):
            TargetGraph([Target("a", (), deps=("missing",))])
        with self.assertRaises(TargetGraphError):
            Target("a", (), weight=0)


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        graph = make_graph()
        batches = plan_test_batches(["cli", "core", "api", "docs"], graph, 4)
        self.assertEqual(
            [(b.targets, b.commands, b.weight) for b in batches],
            [
                (("core", "docs"), ("pytest tests/core", "make docs"), 4),
                (("api", "cli"), ("pytest tests/api", "pytest tests/cli"), 3),
            ],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        graph = make_graph()
        names = ["docs", "api", "core", "cli"]
        self.assertEqual(
            plan_test_batches(names, graph, 3),
            plan_test_batches(list(reversed(names)), graph, 3),
        )

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = plan_test_batches(["core", "cli"], make_graph(), 2)
        self.assertEqual([b.targets for b in batches], [("core",), ("cli",)])
        self.assertEqual(batches[0].weight, 3)

    def test_shared_command_runs_once_and_untested_targets_skipped(self) -> None:
        graph = TargetGraph(
            [
                Target("a", ("a/**",), test_command="pytest", weight=2),
                Target("b", ("b/**",), test_command="pytest", weight=2),
                Target("c", ("c/**",)),
            ]
        )
        (batch,) = plan_test_batches(["a", "b", "c"], graph, 10)
        self.assertEqual((batch.targets, batch.commands, batch.weight), (("a", "b"), ("pytest",), 4))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(["core"], make_graph(), 0)
        with self.assertRaises(TargetGraphError):
            plan_test_batches(["nope"], make_graph(), 5)

    def test_empty_plan(self) -> None:
        self.assertEqual(plan_test_batches([], make_graph(), 5), ())


class TestAnalyzeDiff(unittest.TestCase):
    def test_end_to_end(self) -> None:
        diff = textwrap.dedent(
            """
            diff --git a/src/api/v1.py b/src/api/v2.py
            similarity index 100%
            rename from src/api/v1.py
            rename to src/api/v2.py
            diff --git a/README.md b/README.md
            --- a/README.md
            +++ b/README.md
            @@ -1 +1 @@
            -a
            +b
            """
        ).lstrip("\n")
        report = analyze_diff(diff, make_graph(), max_batch_weight=3)
        self.assertEqual(report.affected.direct, ("api", "docs"))
        self.assertEqual(report.affected.transitive, ("cli",))
        self.assertEqual(
            [b.commands for b in report.batches],
            [("pytest tests/api", "make docs"), ("pytest tests/cli",)],
        )


if __name__ == "__main__":
    unittest.main()
