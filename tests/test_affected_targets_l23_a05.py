import textwrap
import unittest

from repo_ready.affected_targets_l23_a05 import (
    Batch,
    Target,
    TargetGraph,
    TargetGraphError,
    match_glob,
)
from repo_ready.diff_hunk_parser_l23_a05 import (
    ADDED,
    DELETED,
    MODIFIED,
    RENAMED,
    DiffFile,
    DiffParseError,
    LineRange,
    UnsafePathError,
    parse_unified_diff,
    validate_path,
)


def parse(text: str) -> tuple[DiffFile, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


def graph() -> TargetGraph:
    return TargetGraph(
        [
            Target("core", ("src/core/**",), test_command="pytest tests/core", weight=3),
            Target("api", ("src/api/**",), deps=("core",), test_command="pytest tests/api", weight=2),
            Target("cli", ("src/cli/*.py",), deps=("api",), test_command="pytest tests/cli", weight=1),
            Target("docs", ("docs/**", "*.md"), test_command="mkdocs build", weight=1),
        ]
    )


class TestParser(unittest.TestCase):
    def test_modified_file_exact_line_ranges(self) -> None:
        (diff,) = parse(
            """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -10,5 +10,6 @@ def main():
             keep
            -old1
            -old2
            +new1
            +new2
            +new3
             keep
             keep
            """
        )
        self.assertEqual(diff.status, MODIFIED)
        self.assertEqual((diff.old_path, diff.new_path), ("src/app.py", "src/app.py"))
        (hunk,) = diff.hunks
        self.assertEqual(hunk.old_range, LineRange(10, 14))
        self.assertEqual(hunk.new_range, LineRange(10, 15))
        self.assertEqual(diff.removed_lines, (LineRange(11, 12),))
        self.assertEqual(diff.added_lines, (LineRange(11, 13),))

    def test_multiple_hunks_and_no_newline_marker(self) -> None:
        (diff,) = parse(
            """
            --- a/f.txt
            +++ b/f.txt
            @@ -1 +1 @@
            -a
            +b
            @@ -20,2 +20,2 @@
             x
            -y
            \\ No newline at end of file
            +z
            \\ No newline at end of file
            """
        )
        self.assertEqual(len(diff.hunks), 2)
        self.assertEqual(diff.added_lines, (LineRange(1, 1), LineRange(21, 21)))
        self.assertEqual(diff.removed_lines, (LineRange(1, 1), LineRange(21, 21)))

    def test_added_file(self) -> None:
        (diff,) = parse(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            index 0000000..1111111
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        self.assertEqual(diff.status, ADDED)
        self.assertIsNone(diff.old_path)
        self.assertEqual(diff.new_path, "new.py")
        self.assertIsNone(diff.hunks[0].old_range)
        self.assertEqual(diff.added_lines, (LineRange(1, 2),))

    def test_deleted_file(self) -> None:
        (diff,) = parse(
            """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            index 1111111..0000000
            --- a/gone.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            -b
            -c
            """
        )
        self.assertEqual(diff.status, DELETED)
        self.assertEqual(diff.old_path, "gone.py")
        self.assertIsNone(diff.new_path)
        self.assertEqual(diff.path, "gone.py")
        self.assertEqual(diff.removed_lines, (LineRange(1, 3),))

    def test_pure_rename_and_rename_with_edits(self) -> None:
        pure, edited = parse(
            """
            diff --git a/old/a.py b/new/a.py
            similarity index 100%
            rename from old/a.py
            rename to new/a.py
            diff --git a/x.py b/y.py
            similarity index 80%
            rename from x.py
            rename to y.py
            index 1111111..2222222 100644
            --- a/x.py
            +++ b/y.py
            @@ -4 +4 @@
            -before
            +after
            """
        )
        self.assertEqual(pure.status, RENAMED)
        self.assertEqual((pure.old_path, pure.new_path), ("old/a.py", "new/a.py"))
        self.assertEqual(pure.hunks, ())
        self.assertEqual(pure.paths, ("old/a.py", "new/a.py"))
        self.assertEqual(edited.status, RENAMED)
        self.assertEqual(edited.added_lines, (LineRange(4, 4),))

    def test_binary_files(self) -> None:
        added, changed = parse(
            """
            diff --git a/img.png b/img.png
            new file mode 100644
            index 0000000..1111111
            Binary files /dev/null and b/img.png differ
            diff --git a/blob.bin b/blob.bin
            index 1111111..2222222 100644
            GIT binary patch
            literal 4
            LcmZQzWMT#Y01f~L
            """
        )
        self.assertEqual((added.status, added.new_path, added.is_binary), (ADDED, "img.png", True))
        self.assertEqual((changed.status, changed.path, changed.is_binary), (MODIFIED, "blob.bin", True))
        self.assertEqual(changed.hunks, ())

    def test_mode_change_only_uses_git_header(self) -> None:
        (diff,) = parse(
            """
            diff --git a/run me.sh b/run me.sh
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual((diff.status, diff.path), (MODIFIED, "run me.sh"))

    def test_quoted_paths_and_timestamps(self) -> None:
        quoted, plain = parse(
            """
            diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"
            --- "a/caf\\303\\251.txt"
            +++ "b/caf\\303\\251.txt"
            @@ -1 +1 @@
            -a
            +b
            --- notes.txt\t2024-01-01 00:00:00
            +++ notes.txt\t2024-01-02 00:00:00
            @@ -1 +1,2 @@
             a
            +b
            """
        )
        self.assertEqual(quoted.path, "caf\u00e9.txt")
        self.assertEqual((plain.status, plain.path), (MODIFIED, "notes.txt"))
        self.assertEqual(plain.added_lines, (LineRange(2, 2),))

    def test_hunk_content_resembling_headers_stays_in_hunk(self) -> None:
        (diff,) = parse(
            """
            --- a/notes.md
            +++ b/notes.md
            @@ -1,2 +1,2 @@
            --- old heading
            +++ new heading
             tail
            """
        )
        self.assertEqual(diff.removed_lines, (LineRange(1, 1),))
        self.assertEqual(diff.added_lines, (LineRange(1, 1),))

    def test_truncated_hunk_raises(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                --- a/f
                +++ b/f
                @@ -1,3 +1,3 @@
                 a
                """
            )

    def test_empty_diff(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())


class TestPathTraversal(unittest.TestCase):
    def test_validate_path_rejects_unsafe(self) -> None:
        for path in ("../etc/passwd", "src/../../x", "/etc/passwd", "\\share\\x", "C:/x", "a\\..\\b", ""):
            with self.subTest(path=path), self.assertRaises(UnsafePathError):
                validate_path(path)
        self.assertEqual(validate_path("src/..hidden/x"), "src/..hidden/x")

    def test_parser_rejects_traversal_in_headers(self) -> None:
        with self.assertRaises(UnsafePathError):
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
        with self.assertRaises(UnsafePathError):
            parse(
                """
                diff --git a/ok.py b/ok.py
                similarity index 100%
                rename from ok.py
                rename to /etc/cron.d/evil
                """
            )

    def test_graph_rejects_hand_built_unsafe_diff(self) -> None:
        bad = DiffFile(status=MODIFIED, old_path="src/../../x", new_path="src/../../x")
        with self.assertRaises(UnsafePathError):
            graph().affected([bad])


class TestGlob(unittest.TestCase):
    def test_glob_semantics(self) -> None:
        self.assertTrue(match_glob("src/**", "src/a/b/c.py"))
        self.assertTrue(match_glob("**/*.py", "top.py"))
        self.assertTrue(match_glob("**/*.py", "a/b/c.py"))
        self.assertTrue(match_glob("src/cli/*.py", "src/cli/main.py"))
        self.assertFalse(match_glob("src/cli/*.py", "src/cli/sub/main.py"))
        self.assertTrue(match_glob("file?.[ch]", "file1.c"))
        self.assertFalse(match_glob("file?.[!ch]", "file1.c"))
        self.assertFalse(match_glob("*.md", "docs/readme.md"))


class TestAffected(unittest.TestCase):
    def test_transitive_propagation(self) -> None:
        diffs = parse(
            """
            --- a/src/core/model.py
            +++ b/src/core/model.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        impact = graph().affected(diffs)
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.transitive, ("api", "cli"))
        self.assertEqual(impact.affected, ("api", "cli", "core"))
        self.assertFalse(impact.root_invalidated)

    def test_leaf_change_does_not_propagate_upstream(self) -> None:
        impact = graph().affected([DiffFile(MODIFIED, "src/cli/main.py", "src/cli/main.py")])
        self.assertEqual((impact.direct, impact.transitive), (("cli",), ()))

    def test_rename_affects_both_sides(self) -> None:
        diffs = parse(
            """
            diff --git a/src/cli/util.py b/src/api/util.py
            similarity index 100%
            rename from src/cli/util.py
            rename to src/api/util.py
            """
        )
        impact = graph().affected(diffs)
        self.assertEqual(impact.direct, ("api", "cli"))
        self.assertEqual(impact.transitive, ())

    def test_deletion_uses_old_path(self) -> None:
        diffs = parse(
            """
            diff --git a/docs/old.md b/docs/old.md
            deleted file mode 100644
            --- a/docs/old.md
            +++ /dev/null
            @@ -1 +0,0 @@
            -gone
            """
        )
        impact = graph().affected(diffs)
        self.assertEqual(impact.direct, ("docs",))

    def test_root_config_invalidates_all_targets(self) -> None:
        diffs = (
            DiffFile(MODIFIED, "requirements.lock", "requirements.lock"),
            DiffFile(MODIFIED, "README.md", "README.md"),
        )
        impact = graph().affected(diffs)
        self.assertTrue(impact.root_invalidated)
        self.assertEqual(impact.root_triggers, ("requirements.lock",))
        self.assertEqual(impact.direct, ("docs",))
        self.assertEqual(impact.affected, ("api", "cli", "core", "docs"))
        self.assertEqual(impact.unmatched_paths, ())

    def test_nested_lockfile_is_not_root(self) -> None:
        impact = graph().affected([DiffFile(ADDED, None, "vendor/x/poetry.lock")])
        self.assertFalse(impact.root_invalidated)
        self.assertEqual(impact.affected, ())
        self.assertEqual(impact.unmatched_paths, ("vendor/x/poetry.lock",))

    def test_custom_root_configs(self) -> None:
        g = TargetGraph([Target("a", ("a/**",))], root_configs=("BUILD.root",))
        self.assertTrue(g.affected([DiffFile(MODIFIED, "BUILD.root", "BUILD.root")]).root_invalidated)
        self.assertFalse(g.affected([DiffFile(MODIFIED, "pyproject.toml", "pyproject.toml")]).root_invalidated)


class TestGraphValidation(unittest.TestCase):
    def test_invalid_graphs(self) -> None:
        cases = {
            "duplicate": [Target("a", ()), Target("a", ())],
            "unknown dep": [Target("a", (), deps=("missing",))],
            "cycle": [Target("a", (), deps=("b",)), Target("b", (), deps=("a",))],
            "weight": [Target("a", (), weight=0)],
        }
        for label, targets in cases.items():
            with self.subTest(label), self.assertRaises(TargetGraphError):
                TargetGraph(targets)

    def test_unknown_target_in_plan(self) -> None:
        with self.assertRaises(TargetGraphError):
            graph().plan_test_batches(["nope"], 5)


class TestBatching(unittest.TestCase):
    def test_first_fit_decreasing_by_weight(self) -> None:
        batches = graph().plan_test_batches(["cli", "core", "api", "docs"], 4)
        self.assertEqual(
            batches,
            (
                Batch(targets=("core", "docs"), commands=("pytest tests/core", "mkdocs build"), weight=4),
                Batch(targets=("api", "cli"), commands=("pytest tests/api", "pytest tests/cli"), weight=3),
            ),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        g = graph()
        self.assertEqual(
            g.plan_test_batches(["docs", "api", "core", "cli"], 3),
            g.plan_test_batches(["core", "cli", "docs", "api", "core"], 3),
        )

    def test_oversized_target_gets_own_batch(self) -> None:
        batches = graph().plan_test_batches(["core", "cli"], 2)
        self.assertEqual([b.targets for b in batches], [("core",), ("cli",)])
        self.assertEqual(batches[0].weight, 3)

    def test_shared_command_runs_once_and_untested_targets_skipped(self) -> None:
        g = TargetGraph(
            [
                Target("a", ("a/**",), test_command="pytest", weight=2),
                Target("b", ("b/**",), test_command="pytest", weight=3),
                Target("lib", ("lib/**",)),
            ]
        )
        self.assertEqual(
            g.plan_test_batches(["a", "b", "lib"], 10),
            (Batch(targets=("a", "b"), commands=("pytest",), weight=3),),
        )

    def test_empty_plan_and_invalid_capacity(self) -> None:
        self.assertEqual(graph().plan_test_batches([], 5), ())
        with self.assertRaises(ValueError):
            graph().plan_test_batches(["core"], 0)

    def test_end_to_end_plan_from_diff(self) -> None:
        g = graph()
        diffs = parse(
            """
            --- a/src/api/routes.py
            +++ b/src/api/routes.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        batches = g.plan_test_batches(g.affected(diffs).affected, 10)
        self.assertEqual(batches, (Batch(("api", "cli"), ("pytest tests/api", "pytest tests/cli"), 3),))


if __name__ == "__main__":
    unittest.main()
