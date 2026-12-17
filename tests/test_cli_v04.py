import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready import __version__
from repo_ready.cli import build_parser, main
from repo_ready.cookbook import generate_setup_cookbook
from repo_ready.report import EXIT_ERROR, EXIT_FINDINGS, EXIT_OK
from repo_ready.sarif_report import SARIF_SCHEMA, render_sarif

PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n'
TEST_FILE = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"
# An empty lock file: only a PASS finding (dependency.lock_ok).
CLEAN_REPO = {
    "pyproject.toml": PYPROJECT,
    "tests/test_ok.py": TEST_FILE,
    "requirements.lock": "",
}
# An unpinned lock file: a single FAIL finding (dependency.lock_unpinned) on requirements.lock.
FAIL_REPO = {**CLEAN_REPO, "requirements.lock": "requests\n"}
NETWORK_TEST = (
    "import requests\n\n\ndef test_fetch():\n    requests.get('https://pypi.org/simple')\n"
)


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


class CliTestCase(unittest.TestCase):
    def make_repo(self, files: dict[str, str]) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, text in files.items():
            path = Path(tmp.name, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return tmp.name

    def check_json(self, repo: str, *flags: str) -> tuple[int, dict[str, dict]]:
        code, out, err = run_cli("check", repo, "--format", "json", *flags)
        self.assertEqual(err, "")
        return code, {finding["id"]: finding for finding in json.loads(out)["findings"]}


class TestSarifFormat(CliTestCase):
    def test_sarif_is_valid_2_1_0_log(self) -> None:
        code, out, err = run_cli("check", self.make_repo(FAIL_REPO), "--format", "sarif")
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertEqual(err, "")
        log = json.loads(out)
        self.assertEqual(log["$schema"], SARIF_SCHEMA)
        self.assertEqual(log["version"], "2.1.0")
        [run] = log["runs"]
        self.assertEqual(run["tool"]["driver"]["name"], "repo-ready")
        rule_ids = [rule["id"] for rule in run["tool"]["driver"]["rules"]]
        self.assertIn("dependency.lock_unpinned", rule_ids)
        result = next(r for r in run["results"] if r["ruleId"] == "dependency.lock_unpinned")
        self.assertEqual(result["level"], "error")
        self.assertEqual(rule_ids[result["ruleIndex"]], result["ruleId"])
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        self.assertEqual(uri, "requirements.lock")

    def test_sarif_matches_renderer(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        _, json_out, _ = run_cli("check", repo, "--format", "json")
        _, sarif_out, _ = run_cli("check", repo, "--format", "sarif")
        expected = render_sarif(json.loads(json_out), tool_version=__version__)
        self.assertEqual(json.loads(sarif_out), expected)

    def test_sarif_clean_repo_exits_zero(self) -> None:
        code, out, _ = run_cli("check", self.make_repo(CLEAN_REPO), "--format", "sarif")
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(json.loads(out)["version"], "2.1.0")

    def test_sarif_includes_opt_in_findings(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        _, out, _ = run_cli("check", repo, "--format", "sarif", "--audit-locks")
        rule_ids = {rule["id"] for rule in json.loads(out)["runs"][0]["tool"]["driver"]["rules"]}
        self.assertIn("lockfile.LOCK001", rule_ids)


class TestBudgetLimit(CliTestCase):
    def test_within_budget_passes(self) -> None:
        code, findings = self.check_json(
            self.make_repo(CLEAN_REPO), "--budget-limit-bytes", "1000000"
        )
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(findings["source_budget.within_limit"]["severity"], "PASS")
        self.assertNotIn("source_budget.over_limit", findings)

    def test_over_budget_fails_with_largest_files(self) -> None:
        repo = self.make_repo({**CLEAN_REPO, "data/blob.txt": "x" * 500})
        code, findings = self.check_json(repo, "--budget-limit-bytes", "100")
        self.assertEqual(code, EXIT_FINDINGS)
        finding = findings["source_budget.over_limit"]
        self.assertEqual(finding["severity"], "FAIL")
        self.assertIn("data/blob.txt", finding["evidence"])

    def test_offenders_are_reported(self) -> None:
        repo = self.make_repo({**CLEAN_REPO, "dump.sql": "select 1;\n"})
        code, findings = self.check_json(repo, "--budget-limit-bytes", "1000000")
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertEqual(findings["source_budget.offenders"]["evidence"], ["dump.sql"])

    def test_invalid_limit_is_usage_error(self) -> None:
        repo = self.make_repo(CLEAN_REPO)
        for value in ("-1", "lots"):
            with self.subTest(value=value):
                code, out, _ = run_cli("check", repo, "--budget-limit-bytes", value)
                self.assertEqual(code, EXIT_ERROR)
                self.assertEqual(out, "")


class TestAuditLocks(CliTestCase):
    def test_unhashed_unpinned_requirements(self) -> None:
        repo = self.make_repo({**CLEAN_REPO, "requirements.lock": "requests>=2\n"})
        code, findings = self.check_json(repo, "--audit-locks")
        self.assertEqual(code, EXIT_FINDINGS)
        for rule in ("lockfile.LOCK001", "lockfile.LOCK002"):
            with self.subTest(rule=rule):
                self.assertEqual(findings[rule]["severity"], "FAIL")
                self.assertEqual(findings[rule]["evidence"], ["requirements.lock"])
                self.assertIn("(line 1)", findings[rule]["message"])

    def test_text_output_lists_audit_findings(self) -> None:
        repo = self.make_repo({**CLEAN_REPO, "go.mod": "module demo\n\ngo 1.22\n"})
        code, out, _ = run_cli("check", repo, "--audit-locks")
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertIn("[FAIL] lockfile.LOCK007: go.mod has no go.sum", out)

    def test_clean_lock_has_no_audit_findings(self) -> None:
        code, findings = self.check_json(self.make_repo(CLEAN_REPO), "--audit-locks")
        self.assertEqual(code, EXIT_OK)
        self.assertFalse([key for key in findings if key.startswith("lockfile.")])


class TestHermetic(CliTestCase):
    def test_dockerfile_and_network_test(self) -> None:
        repo = self.make_repo(
            {
                **CLEAN_REPO,
                "Dockerfile": "FROM python:3.12\n",
                "tests/test_net.py": NETWORK_TEST,
            }
        )
        code, findings = self.check_json(repo, "--hermetic")
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertEqual(findings["hermetic.HERM001"]["severity"], "WARN")
        self.assertEqual(findings["hermetic.HERM001"]["evidence"], ["Dockerfile"])
        self.assertEqual(findings["hermetic.HERM004"]["evidence"], ["tests/test_net.py"])

    def test_latest_image_is_a_failure(self) -> None:
        repo = self.make_repo({**CLEAN_REPO, "Dockerfile": "FROM python:latest\n"})
        _, findings = self.check_json(repo, "--hermetic")
        self.assertEqual(findings["hermetic.HERM001"]["severity"], "FAIL")

    def test_clean_repo_has_no_hermetic_findings(self) -> None:
        code, findings = self.check_json(self.make_repo(CLEAN_REPO), "--hermetic")
        self.assertEqual(code, EXIT_OK)
        self.assertFalse([key for key in findings if key.startswith("hermetic.")])


class TestCookbook(CliTestCase):
    def test_both_prints_markdown_and_fenced_workflow(self) -> None:
        repo = self.make_repo(CLEAN_REPO)
        expected = generate_setup_cookbook(Path(repo))
        code, out, err = run_cli("cookbook", repo)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(err, "")
        self.assertTrue(out.startswith(expected["contributing_md"]))
        self.assertIn("```yaml\n" + expected["github_actions_yml"] + "```\n", out)
        self.assertTrue(out.endswith("```\n"))

    def test_only_contributing(self) -> None:
        repo = self.make_repo(CLEAN_REPO)
        code, out, _ = run_cli("cookbook", repo, "--only", "contributing")
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(out, generate_setup_cookbook(Path(repo))["contributing_md"])
        self.assertTrue(out.startswith("# Contributing\n"))

    def test_only_ci(self) -> None:
        repo = self.make_repo(CLEAN_REPO)
        code, out, _ = run_cli("cookbook", repo, "--only", "ci")
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(out, generate_setup_cookbook(Path(repo))["github_actions_yml"])
        self.assertTrue(out.startswith("name: CI\n"))
        self.assertNotIn("```", out)

    def test_missing_path_is_an_error(self) -> None:
        repo = self.make_repo(CLEAN_REPO)
        code, out, err = run_cli("cookbook", str(Path(repo, "missing")))
        self.assertEqual(code, EXIT_ERROR)
        self.assertEqual(out, "")
        self.assertIn("does not exist", err)

    def test_invalid_only_is_usage_error(self) -> None:
        code, _, _ = run_cli("cookbook", self.make_repo(CLEAN_REPO), "--only", "docs")
        self.assertEqual(code, EXIT_ERROR)


class TestBackwardCompatibility(CliTestCase):
    def test_new_flags_default_off(self) -> None:
        args = build_parser().parse_args(["check"])
        self.assertIsNone(args.budget_limit_bytes)
        self.assertFalse(args.audit_locks)
        self.assertFalse(args.hermetic)

    def test_default_output_unchanged_without_flags(self) -> None:
        repo = self.make_repo(
            {**FAIL_REPO, "Dockerfile": "FROM python:latest\n", "go.mod": "module demo\n"}
        )
        _, findings = self.check_json(repo)
        new_prefixes = ("source_budget.", "lockfile.", "hermetic.")
        self.assertFalse([key for key in findings if key.startswith(new_prefixes)])


if __name__ == "__main__":
    unittest.main()
