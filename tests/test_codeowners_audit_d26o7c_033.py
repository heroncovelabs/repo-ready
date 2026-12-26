import unittest

from repo_ready.codeowners_audit_d26o7c_033 import (
    CoverageReport,
    audit_coverage,
    resolve_file_owners,
)

SAMPLE = """\
# comment line
* @global
docs/ @docs-team
/src/app.py @alice
*.md @bob
bad/ notahandle
"""

SAMPLE_PATHS = [
    "README.md",
    "docs/guide.md",
    "src/app.py",
    "src/lib/util.py",
    "bin/run.sh",
    "bad/x.txt",
]


class TestPrecedenceAndCounts(unittest.TestCase):
    def test_last_match_wins_and_counts_are_exact(self) -> None:
        report = audit_coverage(SAMPLE, SAMPLE_PATHS)
        self.assertIsInstance(report, CoverageReport)
        self.assertEqual(report.total_files, 6)
        self.assertEqual(report.owned_files, 6)
        self.assertEqual(report.unowned, ())
        self.assertEqual(
            report.owner_counts,
            {"@alice": 1, "@bob": 2, "@global": 3},
        )
        self.assertEqual(list(report.owner_counts), ["@alice", "@bob", "@global"])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertFalse(report.ok)

    def test_invalid_rule_is_skipped_during_resolution(self) -> None:
        report = audit_coverage(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(report.invalid_owners, ((6, "notahandle"),))
        self.assertFalse(report.ok)

    def test_sample_reports_docs_rule_as_dead(self) -> None:
        # docs/guide.md is matched by docs/ but the later *.md rule wins for it.
        report = audit_coverage(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(report.dead_rules, ((3, "docs/"),))


class TestResolveFileOwners(unittest.TestCase):
    def test_maps_each_path_to_its_winning_owners(self) -> None:
        owners = resolve_file_owners(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(
            owners,
            {
                "README.md": ("@bob",),
                "bin/run.sh": ("@global",),
                "bad/x.txt": ("@global",),
                "docs/guide.md": ("@bob",),
                "src/app.py": ("@alice",),
                "src/lib/util.py": ("@global",),
            },
        )
        self.assertEqual(list(owners), sorted(SAMPLE_PATHS))

    def test_unowned_path_maps_to_empty_tuple(self) -> None:
        owners = resolve_file_owners("docs/\n", ["docs/a.md", "src/b.py"])
        self.assertEqual(owners, {"docs/a.md": (), "src/b.py": ()})

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            resolve_file_owners(None, ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            resolve_file_owners("* @a\n", [" "])


class TestReportOk(unittest.TestCase):
    def test_ok_only_when_clean(self) -> None:
        clean = audit_coverage("* @a\n", ["a.py"])
        self.assertTrue(clean.ok)

    def test_not_ok_when_any_file_unowned(self) -> None:
        self.assertFalse(audit_coverage("a.py @a\n", ["a.py", "b.py"]).ok)


class TestAnchoring(unittest.TestCase):
    def test_leading_slash_anchors_to_root(self) -> None:
        report = audit_coverage(
            "/build @x\n",
            ["build/a.txt", "src/build/a.txt"],
        )
        self.assertEqual(report.owner_counts, {"@x": 1})
        self.assertEqual(report.unowned, ("src/build/a.txt",))
        self.assertEqual(report.owned_files, 1)

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        report = audit_coverage(
            "build @x\n",
            ["build/a.txt", "src/build/a.txt"],
        )
        self.assertEqual(report.owner_counts, {"@x": 2})
        self.assertEqual(report.unowned, ())

    def test_star_does_not_cross_directories(self) -> None:
        report = audit_coverage("docs/* @d\n", ["docs/a.md", "docs/sub/b.md"])
        self.assertEqual(report.owner_counts, {"@d": 1})
        self.assertEqual(report.unowned, ("docs/sub/b.md",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_dead(self) -> None:
        report = audit_coverage("*.py @a\n*.py @b\n", ["x.py"])
        self.assertEqual(report.dead_rules, ((1, "*.py"),))
        self.assertEqual(report.owner_counts, {"@b": 1})
        self.assertFalse(report.ok)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @a\n*.py @b\n", ["x.py", "y.txt"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.owner_counts, {"@a": 1, "@b": 1})

    def test_rule_matching_nothing_is_not_reported_dead(self) -> None:
        report = audit_coverage("*.rs @a\n", ["x.py"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.unowned, ("x.py",))


class TestUnowned(unittest.TestCase):
    def test_unowned_file_and_partial_coverage(self) -> None:
        report = audit_coverage("docs/ @docs\n", ["docs/a.md", "src/b.py"])
        self.assertEqual(report.total_files, 2)
        self.assertEqual(report.owned_files, 1)
        self.assertEqual(report.unowned, ("src/b.py",))
        self.assertEqual(report.owner_counts, {"@docs": 1})
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertFalse(report.ok)

    def test_rule_without_owners_leaves_files_unowned(self) -> None:
        report = audit_coverage("docs/\n", ["docs/a.md"])
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.coverage_percent, 0.0)

    def test_coverage_is_rounded_to_two_decimals(self) -> None:
        report = audit_coverage("a.py @a\n", ["a.py", "b.py", "c.py"])
        self.assertEqual(report.owned_files, 1)
        self.assertEqual(report.coverage_percent, 33.33)

    def test_invalid_only_rule_leaves_file_unowned(self) -> None:
        report = audit_coverage("*.txt notahandle\n", ["a.txt"])
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.invalid_owners, ((1, "notahandle"),))

    def test_valid_owner_forms_are_accepted(self) -> None:
        report = audit_coverage(
            "*.py @octo-cat @org/team dev@example.com\n",
            ["x.py"],
        )
        self.assertEqual(report.invalid_owners, ())
        self.assertEqual(
            report.owner_counts,
            {"@octo-cat": 1, "@org/team": 1, "dev@example.com": 1},
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_tracked_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.total_files, 0)
        self.assertEqual(report.owned_files, 0)
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)

    def test_empty_codeowners_leaves_everything_unowned(self) -> None:
        report = audit_coverage("", ["a.py", "b.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_duplicate_paths_are_counted_once(self) -> None:
        report = audit_coverage("* @a\n", ["a.py", "a.py"])
        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.owner_counts, {"@a": 1})

    def test_rejects_non_string_content(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage(None, ["a.py"])  # type: ignore[arg-type]

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", [3])  # type: ignore[list-item]

    def test_rejects_empty_path(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_coverage("* @a\n", [bad])


if __name__ == "__main__":
    unittest.main()
