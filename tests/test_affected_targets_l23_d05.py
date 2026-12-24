import textwrap
import unittest

from repo_ready.affected_targets_l23_d05 import (
    Target,
    TargetGraphError,
    compute_impact,
    glob_match,
    safe_path,
)
from repo_ready.diff_hunk_parser_l23_d05 import (
    DiffParseError,
    FileDiff,
    Hunk,
    UnsafePathError,
    parse_diff,
)


def dedent(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


TARGETS = (
    Target("core", ("src/core/**",), (), 3, "pytest tests/core"),
    Target("api", ("src/api/**",), ("core",), 2, "pytest tests/api"),
    Target("web", ("src/web/**",), ("api",), 5, "pytest tests/web"),
    Target("docs", ("docs/*.md",), (), 1, "make docs-check"),
)


def fd(kind: str, path: str, old_path: str | None = None) -> FileDiff:
    return FileDiff(kind=kind, path=path, old_path=old_path)


class TestParseDiff(unittest.TestCase):
    def test_empty_diff_has_no_records(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_modified_file_has_exact_hunk_ranges(self) -> None:
        diff = dedent(
            """
            diff --git a/src/a.py b/src/a.py
            index 1111111..2222222 100644
            --- a/src/a.py
            +++ b/src/a.py
            @@ -3,2 +3,3 @@ def f():
             keep
            -old
            +new
            +extra
            @@ -10 +11 @@
            -x
            +y
            """
        )
        (record,) = parse_diff(diff)
        self.assertEqual(record.kind, "modified")
        self.assertEqual(record.path, "src/a.py")
        self.assertIsNone(record.old_path)
        self.assertFalse(record.binary)
        self.assertEqual(
            record.hunks,
            (Hunk(3, 2, 3, 3), Hunk(10, 1, 11, 1)),
        )

    def test_new_file_is_added(self) -> None:
        diff = dedent(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        (record,) = parse_diff(diff)
        self.assertEqual(record.kind, "added")
        self.assertEqual(record.path, "new.py")
        self.assertEqual(record.hunks, (Hunk(0, 0, 1, 2),))

    def test_deleted_file_is_deleted_with_old_path(self) -> None:
        diff = dedent(
            """
            diff --git a/gone.py b/gone.py
            deleted file mode 100644
            --- a/gone.py
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -one
            -two
            """
        )
        (record,) = parse_diff(diff)
        self.assertEqual(record.kind, "deleted")
        self.assertEqual(record.path, "gone.py")
        self.assertEqual(record.hunks, (Hunk(1, 2, 0, 0),))

    def test_pure_rename_reports_old_and_new_path(self) -> None:
        diff = dedent(
            """
            diff --git a/old.py b/pkg/new.py
            similarity index 100%
            rename from old.py
            rename to pkg/new.py
            """
        )
        (record,) = parse_diff(diff)
        self.assertEqual(record.kind, "renamed")
        self.assertEqual(record.path, "pkg/new.py")
        self.assertEqual(record.old_path, "old.py")
        self.assertEqual(record.hunks, ())

    def test_binary_file_has_flag_and_no_hunks(self) -> None:
        diff = dedent(
            """
            diff --git a/logo.png b/logo.png
            index 1111111..2222222 100644
            Binary files a/logo.png and b/logo.png differ
            """
        )
        (record,) = parse_diff(diff)
        self.assertEqual(record.kind, "modified")
        self.assertTrue(record.binary)
        self.assertEqual(record.hunks, ())

    def test_records_are_sorted_by_path(self) -> None:
        diff = dedent(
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
        self.assertEqual([r.path for r in parse_diff(diff)], ["a.py", "z.py"])

    def test_hunk_body_lines_are_not_read_as_headers(self) -> None:
        diff = dedent(
            """
            diff --git a/real.py b/real.py
            --- a/real.py
            +++ b/real.py
            @@ -1 +1 @@
            --- a/evil.py
            +++ b/evil.py
            """
        )
        (record,) = parse_diff(diff)
        self.assertEqual(record.path, "real.py")

    def test_traversal_path_is_rejected(self) -> None:
        diff = dedent(
            """
            diff --git a/../evil.py b/../evil.py
            --- a/../evil.py
            +++ b/../evil.py
            """
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_absolute_path_is_rejected(self) -> None:
        diff = dedent(
            """
            diff --git a/x.py b/x.py
            rename from /etc/passwd
            rename to x.py
            """
        )
        with self.assertRaises(UnsafePathError):
            parse_diff(diff)

    def test_malformed_hunk_header_is_rejected(self) -> None:
        diff = dedent(
            """
            diff --git a/f.py b/f.py
            --- a/f.py
            +++ b/f.py
            @@ broken @@
            """
        )
        with self.assertRaises(DiffParseError):
            parse_diff(diff)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff(None)  # type: ignore[arg-type]


class TestGlobMatch(unittest.TestCase):
    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(glob_match("docs/*.md", "docs/a.md"))
        self.assertFalse(glob_match("docs/*.md", "docs/x/a.md"))

    def test_globstar_spans_directories_and_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/core/**", "src/core/a/b.py"))
        self.assertTrue(glob_match("src/**/x.py", "src/x.py"))
        self.assertFalse(glob_match("src/core/**", "src/cores/a.py"))

    def test_root_lock_pattern(self) -> None:
        self.assertTrue(glob_match("requirements*.lock", "requirements.lock"))
        self.assertFalse(glob_match("requirements*.lock", "sub/requirements.lock"))


class TestSafePath(unittest.TestCase):
    def test_normalizes_separators_and_dot_segments(self) -> None:
        self.assertEqual(safe_path("./src//a\\b.py"), "src/a/b.py")

    def test_rejects_traversal_absolute_and_empty(self) -> None:
        for raw in ("../x", "a/../../x", "/etc/passwd", "C:/x", "", "  ", "./"):
            with self.subTest(raw=raw), self.assertRaises(UnsafePathError):
                safe_path(raw)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(UnsafePathError):
            safe_path(None)  # type: ignore[arg-type]


class TestComputeImpact(unittest.TestCase):
    def test_leaf_change_affects_only_its_target(self) -> None:
        impact = compute_impact([fd("modified", "docs/guide.md")], TARGETS)
        self.assertEqual(impact.direct, ("docs",))
        self.assertEqual(impact.transitive, ("docs",))
        self.assertFalse(impact.invalidate_all)

    def test_transitive_propagation_through_dependents(self) -> None:
        impact = compute_impact([fd("modified", "src/core/x.py")], TARGETS)
        self.assertEqual(impact.direct, ("core",))
        self.assertEqual(impact.transitive, ("api", "core", "web"))

    def test_middle_change_does_not_affect_dependencies(self) -> None:
        impact = compute_impact([fd("modified", "src/api/x.py")], TARGETS)
        self.assertEqual(impact.transitive, ("api", "web"))

    def test_rename_affects_old_and_new_owner(self) -> None:
        impact = compute_impact(
            [fd("renamed", "src/web/new.py", "src/core/old.py")], TARGETS
        )
        self.assertEqual(impact.direct, ("core", "web"))
        self.assertEqual(impact.transitive, ("api", "core", "web"))

    def test_deletion_affects_its_owner(self) -> None:
        impact = compute_impact([fd("deleted", "docs/old.md")], TARGETS)
        self.assertEqual(impact.direct, ("docs",))

    def test_root_config_change_invalidates_all_targets(self) -> None:
        for path in ("requirements.lock", "pyproject.toml", ".github/workflows/ci.yml"):
            with self.subTest(path=path):
                impact = compute_impact([fd("modified", path)], TARGETS)
                self.assertTrue(impact.invalidate_all)
                self.assertEqual(impact.transitive, ("api", "core", "docs", "web"))

    def test_unowned_change_affects_nothing(self) -> None:
        impact = compute_impact([fd("added", "README.md")], TARGETS)
        self.assertEqual(impact.direct, ())
        self.assertEqual(impact.transitive, ())
        self.assertEqual(impact.batches, ())

    def test_empty_change_set(self) -> None:
        impact = compute_impact([], TARGETS)
        self.assertEqual(impact.transitive, ())
        self.assertFalse(impact.invalidate_all)

    def test_batches_pack_by_weight_with_deterministic_commands(self) -> None:
        impact = compute_impact(
            [fd("modified", "src/core/x.py")], TARGETS, max_batch_weight=5
        )
        # Weights: web 5, core 3, api 2. Targets sorted by (-weight, name) give
        # web, core, api; first-fit packs web alone, then core (3) + api (2)
        # into a bin of 5. Batches are then ordered by (-weight, targets), and
        # the tie at weight 5 puts ("api", "core") before ("web",).
        self.assertEqual(
            [(b.targets, b.weight) for b in impact.batches],
            [(("api", "core"), 5), (("web",), 5)],
        )
        self.assertEqual(
            impact.batches[0].commands, ("pytest tests/api", "pytest tests/core")
        )

    def test_oversized_target_gets_its_own_batch(self) -> None:
        impact = compute_impact(
            [fd("modified", "src/web/x.py")], TARGETS, max_batch_weight=2
        )
        self.assertEqual(impact.batches[0].targets, ("web",))
        self.assertEqual(impact.batches[0].weight, 5)

    def test_invalid_batch_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_impact([], TARGETS, max_batch_weight=0)
        with self.assertRaises(TypeError):
            compute_impact([], TARGETS, max_batch_weight=True)  # type: ignore[arg-type]

    def test_unsafe_changed_path_is_rejected(self) -> None:
        with self.assertRaises(UnsafePathError):
            compute_impact([fd("modified", "../secret.py")], TARGETS)
        with self.assertRaises(UnsafePathError):
            compute_impact(
                [fd("renamed", "src/core/a.py", "/etc/passwd")], TARGETS
            )

    def test_graph_errors_are_reported(self) -> None:
        with self.assertRaises(TargetGraphError):
            compute_impact([], [Target("a", ("a/**",), ("ghost",))])
        with self.assertRaises(TargetGraphError):
            compute_impact(
                [],
                [Target("a", ("a/**",), ("b",)), Target("b", ("b/**",), ("a",))],
            )
        with self.assertRaises(TargetGraphError):
            compute_impact([], [Target("a", ("a/**",)), Target("a", ("b/**",))])

    def test_result_is_independent_of_change_order(self) -> None:
        changes = [fd("modified", "src/web/x.py"), fd("modified", "docs/a.md")]
        forward = compute_impact(changes, TARGETS)
        backward = compute_impact(list(reversed(changes)), TARGETS)
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
