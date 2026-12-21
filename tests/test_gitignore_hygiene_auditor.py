import json
import unittest

from repo_ready.gitignore_hygiene_auditor import (
    CHECKS,
    ECOSYSTEMS,
    REMEDIATION_HEADER,
    audit_gitignore_hygiene,
    is_ignored,
    letter_grade,
)

FULL_GITIGNORE = """\
# secrets
.env
.env.*
!.env.example

# python
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
*.egg-info/

# node
node_modules/
.npm/
.eslintcache
coverage/

# build
dist/
build/
"""


def ids(report):
    return [finding.check_id for finding in report.findings]


class TestIsIgnored(unittest.TestCase):
    def test_unanchored_rule_matches_at_any_depth(self) -> None:
        self.assertTrue(is_ignored(".env\n", ".env"))
        self.assertTrue(is_ignored(".env\n", "a/b/.env"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(is_ignored("/.env\n", ".env"))
        self.assertFalse(is_ignored("/.env\n", "a/.env"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(is_ignored("docs/build\n", "docs/build", is_dir=True))
        self.assertFalse(is_ignored("docs/build\n", "pkg/docs/build", is_dir=True))

    def test_double_star_prefix_matches_any_depth(self) -> None:
        self.assertTrue(is_ignored("**/.env\n", "x/y/.env"))
        self.assertTrue(is_ignored("**/.env\n", ".env"))

    def test_double_star_in_middle(self) -> None:
        self.assertTrue(is_ignored("a/**/b\n", "a/b"))
        self.assertTrue(is_ignored("a/**/b\n", "a/x/y/b"))
        self.assertFalse(is_ignored("a/**/b\n", "c/a/b"))

    def test_trailing_double_star_matches_contents(self) -> None:
        self.assertTrue(is_ignored("out/**\n", "out/file.txt"))

    def test_directory_only_rule_skips_files(self) -> None:
        self.assertTrue(is_ignored("dist/\n", "dist", is_dir=True))
        self.assertFalse(is_ignored("dist/\n", "dist"))

    def test_file_inside_ignored_directory_is_ignored(self) -> None:
        self.assertTrue(is_ignored("dist/\n", "dist/app.js"))
        self.assertTrue(is_ignored("dist/\n!dist/app.js\n", "dist/app.js"))

    def test_last_matching_rule_wins(self) -> None:
        self.assertFalse(is_ignored(".env\n!.env\n", ".env"))
        self.assertTrue(is_ignored("!.env\n.env\n", ".env"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(is_ignored("*.pyc\n", "pkg/mod.pyc"))
        self.assertFalse(is_ignored("pkg/*.pyc\n", "pkg/sub/mod.pyc"))

    def test_question_mark_and_character_classes(self) -> None:
        self.assertTrue(is_ignored("*.py[cod]\n", "m.pyo"))
        self.assertFalse(is_ignored("*.py[cod]\n", "m.py"))
        self.assertTrue(is_ignored("*.py[!x]\n", "m.pyc"))
        self.assertFalse(is_ignored("*.py[!x]\n", "m.pyx"))
        self.assertTrue(is_ignored("file?.txt\n", "file1.txt"))

    def test_unclosed_bracket_is_literal(self) -> None:
        self.assertTrue(is_ignored("a[b\n", "a[b"))
        self.assertFalse(is_ignored("a[b\n", "ab"))

    def test_comments_blanks_and_escapes(self) -> None:
        self.assertFalse(is_ignored("# .env\n\n", ".env"))
        self.assertTrue(is_ignored("\\#notes\n", "#notes"))
        self.assertTrue(is_ignored("\\!important\n", "!important"))

    def test_trailing_whitespace_is_ignored_unless_escaped(self) -> None:
        self.assertTrue(is_ignored(".env   \n", ".env"))
        self.assertTrue(is_ignored("name\\ \n", "name "))

    def test_crlf_line_endings(self) -> None:
        self.assertTrue(is_ignored(".env\r\nnode_modules/\r\n", "node_modules", is_dir=True))

    def test_backslash_path_separators_are_normalised(self) -> None:
        self.assertTrue(is_ignored("/a/b\n", "a\\b"))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored(None, ".env")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            is_ignored(".env", 3)  # type: ignore[arg-type]
        for bad in ("", "/abs", "a/../b", "./a", "a//b", "a\x00b"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                is_ignored(".env", bad)
        with self.assertRaises(ValueError):
            is_ignored(".env\x00", ".env")


class TestAuditPasses(unittest.TestCase):
    def test_full_gitignore_passes_every_check(self) -> None:
        report = audit_gitignore_hygiene(FULL_GITIGNORE)
        self.assertTrue(report.ok)
        self.assertEqual(report.score, 100)
        self.assertEqual(report.grade, "A")
        self.assertEqual(report.remediation, "")
        self.assertEqual(report.checks_run, tuple(check.id for check in CHECKS))

    def test_equivalent_spellings_pass(self) -> None:
        text = "**/.env\n.env.*\n!.env.example\n**/__pycache__\n*.pyc\n.pytest_cache\n.mypy_cache\n/dist\n/build\n*.egg-info\n"
        report = audit_gitignore_hygiene(text, ecosystems=["python"])
        self.assertTrue(report.ok, ids(report))


class TestAuditFindings(unittest.TestCase):
    def test_empty_gitignore_fails_every_applicable_check_except_template(self) -> None:
        report = audit_gitignore_hygiene("")
        expected = [check.id for check in CHECKS if check.expect_ignored]
        self.assertEqual(ids(report), expected)
        self.assertEqual(report.score, 0)
        self.assertEqual(report.grade, "F")

    def test_anchored_env_misses_nested_files(self) -> None:
        text = FULL_GITIGNORE.replace(".env\n", "/.env\n", 1)
        report = audit_gitignore_hygiene(text)
        self.assertEqual(ids(report), ["env-nested"])
        self.assertEqual(report.findings[0].suggestion, "**/.env")

    def test_ignored_template_is_reported(self) -> None:
        text = FULL_GITIGNORE.replace("!.env.example\n", "")
        report = audit_gitignore_hygiene(text)
        self.assertEqual(ids(report), ["env-template"])
        finding = report.findings[0]
        self.assertEqual(finding.severity, "warning")
        self.assertEqual(finding.category, "secret")
        self.assertIn("cannot be committed", finding.message)
        self.assertEqual(report.score, 90)

    def test_negated_env_reopens_secret(self) -> None:
        report = audit_gitignore_hygiene(FULL_GITIGNORE + "!.env\n")
        self.assertEqual(ids(report), ["env-file", "env-nested"])

    def test_directory_only_env_does_not_cover_file(self) -> None:
        text = FULL_GITIGNORE.replace(".env\n", ".env/\n", 1)
        self.assertIn("env-file", ids(audit_gitignore_hygiene(text)))

    def test_missing_node_rules(self) -> None:
        text = FULL_GITIGNORE.replace("node_modules/\n", "").replace("coverage/\n", "")
        report = audit_gitignore_hygiene(text)
        self.assertEqual(ids(report), ["node-modules", "node-coverage"])
        self.assertEqual([f.category for f in report.findings], ["cache", "build"])

    def test_missing_python_rules(self) -> None:
        text = FULL_GITIGNORE.replace("*.py[cod]\n", "").replace("*.egg-info/\n", "")
        self.assertEqual(ids(audit_gitignore_hygiene(text)), ["python-compiled", "python-egg-info"])


class TestEcosystemsAndVisibility(unittest.TestCase):
    def test_default_ecosystems(self) -> None:
        self.assertEqual(audit_gitignore_hygiene("").ecosystems, ECOSYSTEMS)

    def test_python_only_skips_node_checks(self) -> None:
        report = audit_gitignore_hygiene("", ecosystems=["python"])
        self.assertEqual(report.ecosystems, ("python",))
        self.assertFalse(any(cid.startswith("node-") for cid in report.checks_run))
        self.assertIn("build-dist", report.checks_run)

    def test_empty_ecosystems_runs_only_secret_checks(self) -> None:
        report = audit_gitignore_hygiene("", ecosystems=[])
        self.assertEqual(report.checks_run, ("env-file", "env-nested", "env-variant", "env-template"))

    def test_ecosystems_are_canonically_ordered_and_deduplicated(self) -> None:
        report = audit_gitignore_hygiene("", ecosystems=("node", "python", "node"))
        self.assertEqual(report.ecosystems, ("python", "node"))

    def test_public_repo_severities(self) -> None:
        report = audit_gitignore_hygiene("", ecosystems=["node"])
        by_id = {f.check_id: f.severity for f in report.findings}
        self.assertEqual(by_id["env-file"], "error")
        self.assertEqual(by_id["node-modules"], "warning")
        self.assertEqual(by_id["build-dist"], "warning")

    def test_private_repo_softens_cache_and_build_only(self) -> None:
        report = audit_gitignore_hygiene("", ecosystems=["node"], visibility="private repo")
        by_id = {f.check_id: f.severity for f in report.findings}
        self.assertEqual(by_id["env-file"], "error")
        self.assertEqual(by_id["node-modules"], "info")
        self.assertEqual(by_id["build-dist"], "info")

    def test_score_uses_severity_penalties(self) -> None:
        text = ".env\n.env.*\n!.env.example\n"
        public = audit_gitignore_hygiene(text, ecosystems=["node"])
        private = audit_gitignore_hygiene(text, ecosystems=["node"], visibility="private repo")
        self.assertEqual(len(public.findings), 6)
        self.assertEqual(public.score, 40)
        self.assertEqual(private.score, 70)
        self.assertEqual(private.grade, "C")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            audit_gitignore_hygiene(b".env")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_gitignore_hygiene(".env\x00")
        with self.assertRaises(TypeError):
            audit_gitignore_hygiene("", ecosystems="python")
        with self.assertRaises(TypeError):
            audit_gitignore_hygiene("", ecosystems=5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_gitignore_hygiene("", ecosystems=[1])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "go, rust"):
            audit_gitignore_hygiene("", ecosystems=["rust", "go"])
        with self.assertRaises(ValueError):
            audit_gitignore_hygiene("", visibility="internal")
        with self.assertRaises(TypeError):
            audit_gitignore_hygiene("", visibility=None)  # type: ignore[arg-type]


class TestReportOutput(unittest.TestCase):
    def test_remediation_deduplicates_and_keeps_check_order(self) -> None:
        report = audit_gitignore_hygiene("", ecosystems=[])
        self.assertEqual(report.remediation, f"{REMEDIATION_HEADER}\n.env\n**/.env\n.env.*\n")

    def test_remediation_fixes_the_findings(self) -> None:
        report = audit_gitignore_hygiene("")
        fixed = audit_gitignore_hygiene(report.remediation + "!.env.example\n")
        self.assertTrue(fixed.ok, ids(fixed))

    def test_summary_is_graded_and_signed(self) -> None:
        summary = audit_gitignore_hygiene(".env\n.env.*\n", ecosystems=[], visibility="private repo").summary()
        lines = summary.splitlines()
        self.assertEqual(lines[0], "Graded .gitignore hygiene for a private repo: A (90/100)")
        self.assertIn("- [warning] .env.example template '.env.example' is ignored", summary)
        self.assertEqual(lines[-1], "-- The Ormas team")

    def test_summary_when_clean(self) -> None:
        summary = audit_gitignore_hygiene(FULL_GITIGNORE).summary()
        self.assertIn("public repo: A (100/100)", summary)
        self.assertIn("All cache, secret and build-artifact exclusion checks passed.", summary)

    def test_to_dict_is_json_serializable_and_deterministic(self) -> None:
        first = json.dumps(audit_gitignore_hygiene("dist/\n").to_dict(), sort_keys=True)
        second = json.dumps(audit_gitignore_hygiene("dist/\n").to_dict(), sort_keys=True)
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["visibility"], "public repo")
        self.assertEqual(data["ecosystems"], ["python", "node"])
        self.assertFalse(data["ok"])
        self.assertEqual(data["findings"][0]["check_id"], "env-file")

    def test_letter_grade_boundaries(self) -> None:
        cases = {100: "A", 90: "A", 89: "B", 80: "B", 70: "C", 60: "D", 59: "F", 0: "F"}
        for score, grade in cases.items():
            with self.subTest(score=score):
                self.assertEqual(letter_grade(score), grade)


if __name__ == "__main__":
    unittest.main()
