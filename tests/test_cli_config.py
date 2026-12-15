import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.cli import build_parser, main, run_check
from repo_ready.config import CONFIG_FILE, INVALID
from repo_ready.models import FAIL, WARN, Finding, Report
from repo_ready.report import EXIT_FINDINGS, EXIT_OK, exit_code

PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n'
TEST_FILE = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"
# No lock file: a single WARN finding (dependency.lock_missing) on pyproject.toml.
WARN_REPO = {"pyproject.toml": PYPROJECT, "tests/test_ok.py": TEST_FILE}
# An unpinned lock file: a single FAIL finding (dependency.lock_unpinned) on requirements.lock.
FAIL_REPO = {**WARN_REPO, "requirements.lock": "requests\n"}
# An empty lock file: only a PASS finding (dependency.lock_ok).
CLEAN_REPO = {**WARN_REPO, "requirements.lock": ""}

LOCK_OK = "dependency.lock_ok"
LOCK_MISSING = "dependency.lock_missing"
LOCK_UNPINNED = "dependency.lock_unpinned"


def run_cli(*argv: str) -> tuple[int, str]:
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
        code = main(list(argv))
    return code, stdout.getvalue()


class ConfigTestCase(unittest.TestCase):
    def make_repo(self, files: dict[str, str], config: object = None) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        if config is not None:
            text = config if isinstance(config, str) else json.dumps(config)
            (root / CONFIG_FILE).write_text(text, encoding="utf-8")
        return root

    def finding_ids(self, report: Report) -> list[str]:
        return [finding.id for finding in report.findings]

    def check_json(self, root: Path, *flags: str) -> tuple[int, list[str]]:
        code, out = run_cli("check", str(root), "--format", "json", *flags)
        return code, [finding["id"] for finding in json.loads(out)["findings"]]


class TestParser(unittest.TestCase):
    def test_no_config_defaults_to_false(self) -> None:
        self.assertFalse(build_parser().parse_args(["check"]).no_config)
        self.assertTrue(build_parser().parse_args(["check", "--no-config"]).no_config)


class TestExitCode(unittest.TestCase):
    def test_fail_on_warn_is_default(self) -> None:
        for severity in (WARN, FAIL):
            report = Report(findings=(_finding(severity),))
            self.assertEqual(exit_code(report), EXIT_FINDINGS)
            self.assertEqual(exit_code(report, fail_on="warn"), EXIT_FINDINGS)
        self.assertEqual(exit_code(Report()), EXIT_OK)

    def test_fail_on_fail_ignores_warn(self) -> None:
        self.assertEqual(exit_code(Report(), fail_on="fail"), EXIT_OK)
        self.assertEqual(exit_code(Report(findings=(_finding(WARN),)), fail_on="fail"), EXIT_OK)
        self.assertEqual(
            exit_code(Report(findings=(_finding(FAIL),)), fail_on="fail"), EXIT_FINDINGS
        )

    def test_invalid_fail_on_raises(self) -> None:
        with self.assertRaises(ValueError):
            exit_code(Report(), fail_on="never")


class TestRunCheckConfig(ConfigTestCase):
    def test_missing_config_keeps_findings(self) -> None:
        root = self.make_repo(WARN_REPO)
        self.assertEqual(self.finding_ids(run_check(root, None, False)), [LOCK_MISSING])

    def test_positional_call_applies_config(self) -> None:
        root = self.make_repo(WARN_REPO, {"ignore_finding_ids": [LOCK_MISSING]})
        self.assertEqual(self.finding_ids(run_check(root, None, False)), [])

    def test_ignore_paths_filters_findings(self) -> None:
        root = self.make_repo(FAIL_REPO, {"ignore_paths": ["requirements.lock"]})
        report = run_check(root, None, False, use_config=True)
        self.assertNotIn(LOCK_UNPINNED, self.finding_ids(report))

    def test_ignore_paths_unrelated_path_keeps_findings(self) -> None:
        root = self.make_repo(FAIL_REPO, {"ignore_paths": ["docs"]})
        self.assertIn(LOCK_UNPINNED, self.finding_ids(run_check(root, None, False)))

    def test_invalid_config_is_reported(self) -> None:
        root = self.make_repo(WARN_REPO, "{not json")
        report = run_check(root, None, False)
        self.assertEqual(sorted(self.finding_ids(report)), [INVALID, LOCK_MISSING])
        invalid = [finding for finding in report.findings if finding.id == INVALID]
        self.assertEqual([finding.severity for finding in invalid], [FAIL])
        self.assertEqual(report.status, FAIL)

    def test_invalid_config_is_not_filtered(self) -> None:
        root = self.make_repo(WARN_REPO, {"ignore_finding_ids": [INVALID], "fail_on": "never"})
        self.assertIn(INVALID, self.finding_ids(run_check(root, None, False)))

    def test_use_config_false_ignores_config(self) -> None:
        for config in ({"ignore_finding_ids": [LOCK_MISSING]}, "{not json"):
            with self.subTest(config=config):
                root = self.make_repo(WARN_REPO, config)
                report = run_check(root, None, False, use_config=False)
                self.assertEqual(self.finding_ids(report), [LOCK_MISSING])


class TestMainConfig(ConfigTestCase):
    def test_missing_config(self) -> None:
        self.assertEqual(self.check_json(self.make_repo(WARN_REPO)), (EXIT_FINDINGS, [LOCK_MISSING]))

    def test_ignore_finding_ids(self) -> None:
        root = self.make_repo(WARN_REPO, {"ignore_finding_ids": [LOCK_MISSING]})
        self.assertEqual(self.check_json(root), (EXIT_OK, []))

    def test_ignore_paths(self) -> None:
        root = self.make_repo(FAIL_REPO, {"ignore_paths": ["requirements.lock"]})
        code, ids = self.check_json(root)
        self.assertNotIn(LOCK_UNPINNED, ids)
        self.assertEqual(code, EXIT_OK)

    def test_fail_on_fail_allows_warn(self) -> None:
        root = self.make_repo(WARN_REPO, {"fail_on": "fail"})
        self.assertEqual(self.check_json(root), (EXIT_OK, [LOCK_MISSING]))

    def test_fail_on_fail_still_fails_on_fail(self) -> None:
        root = self.make_repo(FAIL_REPO, {"fail_on": "fail"})
        self.assertEqual(self.check_json(root), (EXIT_FINDINGS, [LOCK_UNPINNED]))

    def test_invalid_config_exits_one(self) -> None:
        for config in ("{not json", {"fail_on": "never"}, ["not", "an", "object"]):
            with self.subTest(config=config):
                code, ids = self.check_json(self.make_repo(WARN_REPO, config))
                self.assertEqual(code, EXIT_FINDINGS)
                self.assertIn(INVALID, ids)

    def test_invalid_config_with_otherwise_clean_repo_exits_one(self) -> None:
        root = self.make_repo(CLEAN_REPO, "{not json")
        self.assertEqual(self.check_json(root), (EXIT_FINDINGS, [INVALID, LOCK_OK]))

    def test_no_config_ignores_valid_config(self) -> None:
        root = self.make_repo(WARN_REPO, {"ignore_finding_ids": [LOCK_MISSING], "fail_on": "fail"})
        self.assertEqual(self.check_json(root, "--no-config"), (EXIT_FINDINGS, [LOCK_MISSING]))

    def test_no_config_ignores_invalid_config(self) -> None:
        root = self.make_repo(CLEAN_REPO, "{not json")
        self.assertEqual(self.check_json(root, "--no-config"), (EXIT_OK, [LOCK_OK]))


def _finding(severity: str) -> Finding:
    return Finding("demo.finding", severity, "demo", ())


if __name__ == "__main__":
    unittest.main()
