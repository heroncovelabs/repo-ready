import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.unified_audit import (
    ADD_GITIGNORE_FIX,
    ADD_LICENSE_FIX,
    MAX_TOP_FIXES,
    format_audit_terminal,
    run_full_repo_audit,
)

MIT_TEXT = "MIT License\n\nPermission is hereby granted, free of charge, to any person.\n"
FULL_GITIGNORE = ".env\n__pycache__/\n.DS_Store\ndist/\n*.pem\n"
PINNED_SHA = "a" * 40
CLEAN_WORKFLOW = (
    "name: ci\n"
    "permissions:\n"
    "  contents: read\n"
    "jobs:\n"
    "  test:\n"
    "    runs-on: ubuntu-latest\n"
    "    timeout-minutes: 10\n"
    "    steps:\n"
    f"      - uses: actions/checkout@{PINNED_SHA}\n"
)
CHECK_NAMES = ["license", "hygiene", "lockfiles", "docs", "gitignore", "ci-workflows"]


class UnifiedAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def make_ready_repo(self) -> None:
        self.write("README.md", "# Demo\n\nSee [contributing](CONTRIBUTING.md).\n")
        self.write("CONTRIBUTING.md", "# Contributing\n")
        self.write("LICENSE", MIT_TEXT)
        self.write("pyproject.toml", '[project]\nname = "demo"\nlicense = "MIT"\n')
        self.write("requirements.lock", "pkg==1.0 --hash=sha256:" + "0" * 64 + "\n")
        self.write(".gitignore", FULL_GITIGNORE)
        self.write(".github/workflows/ci.yml", CLEAN_WORKFLOW)

    def checks(self, report: dict) -> dict:
        return {check["name"]: check for check in report["checks"]}

    def fix_messages(self, report: dict) -> list[str]:
        return [fix["message"] for fix in report["top_fixes"]]


class TestReadyRepository(UnifiedAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.make_ready_repo()
        self.report = run_full_repo_audit(self.root)

    def test_all_checks_pass_with_grade_a(self) -> None:
        self.assertEqual(self.report["score"], 100.0)
        self.assertEqual(self.report["grade"], "A")
        self.assertEqual(self.report["counts"], {"pass": 6, "warn": 0, "fail": 0})
        self.assertEqual(self.report["top_fixes"], [])

    def test_checks_are_reported_in_fixed_order(self) -> None:
        self.assertEqual([check["name"] for check in self.report["checks"]], CHECK_NAMES)
        for check in self.report["checks"]:
            self.assertEqual(check["status"], "pass")
            self.assertEqual(check["fixes"], [])

    def test_details_summarise_each_audit(self) -> None:
        checks = self.checks(self.report)
        self.assertEqual(checks["license"]["detail"], "MIT")
        self.assertEqual(checks["lockfiles"]["detail"], "python pass")
        self.assertEqual(checks["gitignore"]["detail"], "5/5 required patterns covered")
        self.assertEqual(checks["ci-workflows"]["detail"], "1 workflow(s), 0 warning(s)")

    def test_badge_and_scorecard_match_grade(self) -> None:
        self.assertEqual(
            self.report["badge"],
            {"schemaVersion": 1, "label": "repo-ready", "message": "100.0/100 (A)", "color": "brightgreen"},
        )
        self.assertEqual(self.report["scorecard"]["total_checks"], 6)
        self.assertEqual(self.report["scorecard"]["issues"], [])

    def test_report_is_json_serializable_and_root_is_recorded(self) -> None:
        json.dumps(self.report)
        self.assertEqual(self.report["root"], str(self.root))

    def test_terminal_output_says_nothing_to_fix(self) -> None:
        text = format_audit_terminal(self.report)
        self.assertIn("Grade A - 100.0/100 (6 pass, 0 warn, 0 fail)", text)
        self.assertIn("Nothing to fix - the repository is ready.", text)
        self.assertIn("Badge: repo-ready | 100.0/100 (A) (brightgreen)", text)
        self.assertTrue(text.endswith("\n"))


class TestEmptyRepository(UnifiedAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.report = run_full_repo_audit(str(self.root))

    def test_grade_is_f(self) -> None:
        self.assertEqual(self.report["score"], 40.0)
        self.assertEqual(self.report["grade"], "F")
        self.assertEqual(self.report["counts"], {"pass": 1, "warn": 2, "fail": 3})

    def test_statuses_per_check(self) -> None:
        statuses = {name: check["status"] for name, check in self.checks(self.report).items()}
        self.assertEqual(
            statuses,
            {
                "license": "fail",
                "hygiene": "warn",
                "lockfiles": "pass",
                "docs": "fail",
                "gitignore": "fail",
                "ci-workflows": "warn",
            },
        )

    def test_top_fixes_are_ranked_capped_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report["top_fixes"],
            [
                {"check": "license", "status": "fail", "message": ADD_LICENSE_FIX},
                {
                    "check": "docs",
                    "status": "fail",
                    "message": "Add a README.md describing the project and how to use it",
                },
                {"check": "gitignore", "status": "fail", "message": ADD_GITIGNORE_FIX},
                {
                    "check": "docs",
                    "status": "warn",
                    "message": "Add a CONTRIBUTING.md or SECURITY.md document",
                },
                {
                    "check": "ci-workflows",
                    "status": "warn",
                    "message": "Add a CI workflow under .github/workflows",
                },
            ],
        )

    def test_terminal_lists_numbered_fixes(self) -> None:
        text = format_audit_terminal(self.report)
        self.assertIn("Grade F - 40.0/100 (1 pass, 2 warn, 3 fail)", text)
        self.assertIn(f"  1. [FAIL] {ADD_LICENSE_FIX} (license)", text)
        self.assertIn("  5. [WARN] Add a CI workflow under .github/workflows (ci-workflows)", text)
        self.assertNotIn("  6. ", text)
        self.assertIn("  [FAIL] license       no license detected", text)
        self.assertIn("Badge: repo-ready | 40.0/100 (F) (red)", text)


class TestFindings(UnifiedAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.make_ready_repo()

    def test_committed_private_key_fails_hygiene_first(self) -> None:
        header = "-----BEGIN " + "RSA PRIVATE KEY-----"
        self.write("keys/id_rsa", f"{header}\nhunter2\n{header}\n")
        report = run_full_repo_audit(self.root)
        hygiene = self.checks(report)["hygiene"]
        self.assertEqual(hygiene["status"], "fail")
        self.assertEqual(
            hygiene["fixes"],
            [{"status": "fail", "message": "Remove the private key from keys/id_rsa and rotate it"}],
        )
        self.assertEqual(report["top_fixes"][0]["check"], "hygiene")
        self.assertEqual(report["score"], 70.0)
        self.assertEqual(report["grade"], "C")

    def test_env_file_is_a_failure(self) -> None:
        self.write(".env", "PASSWORD=hunter2\n")
        self.write(".env.example", "PASSWORD=\n")
        report = run_full_repo_audit(self.root)
        self.assertEqual(
            self.checks(report)["hygiene"]["fixes"],
            [{"status": "fail", "message": "Stop committing .env and keep secrets out of git"}],
        )

    def test_missing_lockfile_fails(self) -> None:
        (self.root / "requirements.lock").unlink()
        report = run_full_repo_audit(self.root)
        lock = self.checks(report)["lockfiles"]
        self.assertEqual(lock["status"], "fail")
        self.assertEqual(lock["detail"], "python fail")
        self.assertEqual(
            self.fix_messages(report),
            ["Fix requirements.lock: pyproject.toml is present but requirements.lock is missing"],
        )

    def test_unhashed_lockfile_warns(self) -> None:
        self.write("requirements.lock", "pkg==1.0\n")
        report = run_full_repo_audit(self.root)
        self.assertEqual(self.checks(report)["lockfiles"]["status"], "warn")
        self.assertEqual(report["score"], 90.0)
        self.assertEqual(report["grade"], "A")

    def test_license_mismatch_warns(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "demo"\nlicense = "Apache-2.0"\n')
        report = run_full_repo_audit(self.root)
        license_check = self.checks(report)["license"]
        self.assertEqual(license_check["status"], "warn")
        self.assertEqual(license_check["detail"], "Apache-2.0, MIT")
        self.assertTrue(
            all(fix["message"].startswith("Resolve license issue: ") for fix in license_check["fixes"])
        )

    def test_readme_problems_are_actionable(self) -> None:
        self.write("README.md", "No heading here, see [guide](docs/missing.md).\n")
        report = run_full_repo_audit(self.root)
        docs = self.checks(report)["docs"]
        self.assertEqual(docs["status"], "fail")
        self.assertEqual(
            [fix["message"] for fix in docs["fixes"]],
            [
                "Give README.md a title heading and project description",
                "Fix the broken README link to docs/missing.md (line 1)",
            ],
        )

    def test_partial_gitignore_lists_missing_patterns(self) -> None:
        self.write(".gitignore", "__pycache__/\ndist/\n")
        report = run_full_repo_audit(self.root)
        gitignore = self.checks(report)["gitignore"]
        self.assertEqual(gitignore["status"], "warn")
        self.assertEqual(
            gitignore["fixes"],
            [{"status": "warn", "message": "Add missing .gitignore patterns: .env, .DS_Store, *.pem"}],
        )

    def test_workflow_warnings_become_fixes(self) -> None:
        self.write(
            ".github/workflows/ci.yml",
            "jobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@main\n",
        )
        report = run_full_repo_audit(self.root)
        workflow = self.checks(report)["ci-workflows"]
        self.assertEqual(workflow["status"], "warn")
        self.assertEqual(workflow["detail"], "1 workflow(s), 3 warning(s)")
        self.assertTrue(all(fix["message"].startswith("Harden CI: ") for fix in workflow["fixes"]))
        self.assertEqual(len(report["top_fixes"]), 3)

    def test_top_fixes_never_exceed_limit(self) -> None:
        for index in range(8):
            self.write(f"config/.env.local{index}", "TOKEN=hunter2\n")
        report = run_full_repo_audit(self.root)
        self.assertEqual(len(self.checks(report)["hygiene"]["fixes"]), 8)
        self.assertEqual(len(report["top_fixes"]), MAX_TOP_FIXES)
        self.assertEqual(
            self.fix_messages(report)[0],
            "Stop committing config/.env.local0 and keep secrets out of git",
        )


class TestEdgeCases(UnifiedAuditTestCase):
    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            run_full_repo_audit(self.root / "missing")

    def test_file_root_raises(self) -> None:
        self.write("file.txt", "x")
        with self.assertRaises(NotADirectoryError):
            run_full_repo_audit(self.root / "file.txt")

    def test_report_is_deterministic(self) -> None:
        self.write("README.md", "plain text\n")
        self.write("package.json", "{}")
        first = run_full_repo_audit(self.root)
        second = run_full_repo_audit(self.root)
        self.assertEqual(first, second)
        self.assertEqual(format_audit_terminal(first), format_audit_terminal(second))


if __name__ == "__main__":
    unittest.main()
