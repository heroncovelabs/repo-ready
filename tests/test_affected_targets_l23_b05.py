import textwrap
import unittest

from repo_ready.affected_targets_l23_b05 import (
    Target,
    TargetGraphError,
    compute_impact,
    plan_test_batches,
)
from repo_ready.diff_hunk_parser_l23_b05 import (
    DiffParseError,
    FileChange,
    LineRange,
    UnsafePathError,
    parse_diff,
    validate_repo_path,
)


def parse(text: str):
    return parse_diff(textwrap.dedent(text).lstrip("\n"))


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_changes(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_with_exact_hunk_range(self) -> None:
        changes = parse(
            """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -1,2 +10,3 @@
            -old
            +new
            +more
             keep
            """
        )
        self.assertEqual(
            changes,
            (
                FileChange(
                    path="src/app.py",
                    status="modified",
                    hunks=[LineRange(start=10, count=3)],
                ),
            ),
        )

    def test_added_file(self) -> None:
        changes = parse(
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
        self.assertEqual(changes[0].status, "added")
        self.assertEqual(changes[0].path, "new.py")
        self.assertEqual(changes[0].hunks, [LineRange(start=1, count=2)])

    def test_deleted_file_reports_old_path(self) -> None:
        changes = parse(
            """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -a
            -b
            """
        )
        self.assertEqual(changes[0].status, "deleted")
        self.assertEqual(changes[0].path, "gone.py")
        self.assertIsNone(changes[0].old_path)

    def test_pure_rename_has_old_and_new_path_and_no_hunks(self) -> None:
        changes = parse(
            """
            diff --git a/old.py b/pkg/new.py
            similarity index 100%
            rename from old.py
            rename to pkg/new.py
            """
        )
        self.assertEqual(
            changes,
            (FileChange(path="pkg/new.py", status="renamed", old_path="old.py"),),
        )

    def test_rename_with_edit_keeps_hunk_range(self) -> None:
        changes = parse(
            """
            diff --git a/old.py b/new.py
            similarity index 80%
            rename from old.py
            rename to new.py
            --- a/old.py
            +++ b/new.py
            @@ -4 +4 @@
            -a
            +b
            """
        )
        self.assertEqual(changes[0].status, "renamed")
        self.assertEqual(changes[0].old_path, "old.py")
        self.assertEqual(changes[0].hunks, [LineRange(start=4, count=1)])

    def test_binary_file_is_flagged_without_hunks(self) -> None:
        changes = parse(
            """
            diff --git a/logo.png b/logo.png
            index 1111111..2222222 100644
            Binary files a/logo.png and b/logo.png differ
            """
        )
        self.assertEqual(
            changes,
            (FileChange(path="logo.png", status="modified", binary=True),),
        )

    def test_pure_deletion_hunk_has_zero_width_new_range(self) -> None:
        changes = parse(
            """
            diff --git a/f.py b/f.py
            --- a/f.py
            +++ b/f.py
            @@ -3,2 +2,0 @@
            -x
            -y
            """
        )
        self.assertEqual(changes[0].hunks, [LineRange(start=2, count=0)])
        self.assertEqual(changes[0].hunks[0].end, 1)

    def test_line_range_end_is_inclusive(self) -> None:
        self.assertEqual(LineRange(start=5, count=3).end, 7)

    def test_multiple_hunks_in_one_file_in_order(self) -> None:
        changes = parse(
            """
            diff --git a/f.py b/f.py
            --- a/f.py
            +++ b/f.py
            @@ -1 +1 @@
            -a
            +b
            @@ -10 +10,2 @@
            -c
            +d
            +e
            """
        )
        self.assertEqual(
            changes[0].hunks,
            [LineRange(start=1, count=1), LineRange(start=10, count=2)],
        )

    def test_header_lookalike_inside_hunk_is_content(self) -> None:
        changes = parse(
            """
            diff --git a/real.py b/real.py
            --- a/real.py
            +++ b/real.py
            @@ -1 +1 @@
            --- a/evil.py
            +++ b/evil.py
            """
        )
        self.assertEqual([change.path for change in changes], ["real.py"])

    def test_results_are_sorted_by_path(self) -> None:
        changes = parse(
            """
            diff --git a/z.py b/z.py
            --- a/z.py
            +++ b/z.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual([change.path for change in changes], ["a.py", "z.py"])

    def test_unsafe_traversal_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            parse(
                """
                diff --git a/../evil.py b/../evil.py
                --- a/../evil.py
                +++ b/../evil.py
                @@ -1 +1 @@
                -a
                +b
                """
            )

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            parse("--- /etc/x\n+++ /etc/passwd\n@@ -1 +1 @@\n-a\n+b\n")

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_diff(None)  # type: ignore[arg-type]

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse(
                """
                diff --git a/f.py b/f.py
                --- a/f.py
                +++ b/f.py
                @@ -1,3 +1,3 @@
                -a
                """
            )


class TestValidateRepoPath(unittest.TestCase):
    def test_normalises_dot_and_separators(self) -> None:
        self.assertEqual(validate_repo_path("./pkg//mod.py"), "pkg/mod.py")
        self.assertEqual(validate_repo_path("pkg\\mod.py"), "pkg/mod.py")

    def test_rejects_parent_segments(self) -> None:
        for path in ("..", "a/../b", "../x"):
            with self.subTest(path=path), self.assertRaises(UnsafePathError):
                validate_repo_path(path)

    def test_rejects_absolute_paths(self) -> None:
        for path in ("/etc/passwd", "C:/x", "C:\\x"):
            with self.subTest(path=path), self.assertRaises(UnsafePathError):
                validate_repo_path(path)

    def test_rejects_empty_and_dot_only(self) -> None:
        for path in ("", "   ", ".", "./"):
            with self.subTest(path=path), self.assertRaises(UnsafePathError):
                validate_repo_path(path)


T_CORE = Target("core", ("packages/core/**",), weight=3)
T_API = Target("api", ("apps/api/**",), depends_on=("core",), weight=2)
T_WEB = Target("web", ("apps/web/**",), depends_on=("api",), weight=5)
T_DOCS = Target("docs", ("docs/**",), weight=1)
GRAPH = (T_CORE, T_API, T_WEB, T_DOCS)


def change(path: str, old_path: str | None = None) -> FileChange:
    status = "renamed" if old_path else "modified"
    return FileChange(path=path, status=status, old_path=old_path)


class TestComputeImpact(unittest.TestCase):
    def test_direct_match_only(self) -> None:
        result = compute_impact(GRAPH, [change("docs/index.md")])
        self.assertEqual(result.direct, ("docs",))
        self.assertEqual(result.transitive, ())
        self.assertFalse(result.all_targets)

    def test_transitive_propagation_through_dependents(self) -> None:
        result = compute_impact(GRAPH, [change("packages/core/lib.py")])
        self.assertEqual(result.direct, ("core",))
        self.assertEqual(result.transitive, ("api", "web"))
        self.assertEqual(result.affected, ("api", "core", "web"))

    def test_middle_change_does_not_touch_dependencies(self) -> None:
        result = compute_impact(GRAPH, [change("apps/api/server.py")])
        self.assertEqual(result.direct, ("api",))
        self.assertEqual(result.transitive, ("web",))

    def test_unowned_file_affects_nothing(self) -> None:
        result = compute_impact(GRAPH, [change("README.md")])
        self.assertEqual(result.affected, ())

    def test_rename_marks_former_owner_too(self) -> None:
        result = compute_impact(
            GRAPH, [change("docs/new.md", old_path="packages/core/old.py")]
        )
        self.assertEqual(result.direct, ("core", "docs"))
        self.assertEqual(result.transitive, ("api", "web"))

    def test_deleted_file_marks_its_owner(self) -> None:
        deleted = FileChange(path="docs/gone.md", status="deleted")
        self.assertEqual(compute_impact(GRAPH, [deleted]).direct, ("docs",))

    def test_root_lockfile_invalidates_all_targets(self) -> None:
        result = compute_impact(GRAPH, [change("requirements.lock")])
        self.assertTrue(result.all_targets)
        self.assertEqual(result.direct, ("api", "core", "docs", "web"))
        self.assertEqual(result.root_config_changed, ("requirements.lock",))

    def test_nested_lockfile_is_not_root_config(self) -> None:
        result = compute_impact(GRAPH, [change("docs/vendor/Cargo.lock")])
        self.assertFalse(result.all_targets)

    def test_empty_graph_and_changes(self) -> None:
        self.assertEqual(compute_impact([], []).affected, ())

    def test_graph_with_unknown_dependency_is_rejected(self) -> None:
        bad = (Target("a", ("a/**",), depends_on=("ghost",)),)
        with self.assertRaises(TargetGraphError):
            compute_impact(bad, [])

    def test_graph_cycle_is_rejected(self) -> None:
        cyclic = (
            Target("a", ("a/**",), depends_on=("b",)),
            Target("b", ("b/**",), depends_on=("a",)),
        )
        with self.assertRaises(TargetGraphError):
            compute_impact(cyclic, [])

    def test_unsafe_changed_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_impact(GRAPH, [change("../secret.py")])

    def test_double_star_matches_nested_and_single_star_does_not(self) -> None:
        targets = (Target("shallow", ("src/*.py",)), Target("deep", ("src/**/*.py",)))
        result = compute_impact(targets, [change("src/a/b/c.py")])
        self.assertEqual(result.direct, ("deep",))


class TestPlanTestBatches(unittest.TestCase):
    def test_heaviest_first_first_fit_batches(self) -> None:
        batches = plan_test_batches(GRAPH, ["core", "api", "web", "docs"], max_weight=5)
        self.assertEqual(
            [(b.targets, b.weight) for b in batches],
            # First-fit, heaviest first: web fills bin 0; core opens bin 1 and
            # api (2) fits beside it (3+2=5); docs (1) fits nowhere and opens bin 2.
            [(("web",), 5), (("api", "core"), 5), (("docs",), 1)],
        )

    def test_command_joins_target_commands(self) -> None:
        targets = (Target("a", ("a/**",), test_command="pytest a"),
                   Target("b", ("b/**",)))
        batches = plan_test_batches(targets, ["a", "b"], max_weight=10)
        # Members are sorted by name inside a batch, so "a" runs before "b".
        self.assertEqual(batches[0].command, "pytest a && test --target b")

    def test_no_affected_targets_gives_no_batches(self) -> None:
        self.assertEqual(plan_test_batches(GRAPH, [], max_weight=3), ())

    def test_weight_above_limit_gets_its_own_batch(self) -> None:
        batches = plan_test_batches(GRAPH, ["web"], max_weight=2)
        self.assertEqual(batches[0].targets, ("web",))
        self.assertEqual(batches[0].weight, 5)

    def test_invalid_max_weight_is_rejected(self) -> None:
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                plan_test_batches(GRAPH, ["api"], max_weight=value)

    def test_unknown_affected_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_test_batches(GRAPH, ["ghost"], max_weight=3)


if __name__ == "__main__":
    unittest.main()
