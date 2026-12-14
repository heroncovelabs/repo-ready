import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.contract import emit_contract
from repo_ready.detect import detect
from repo_ready.discover import discover
from repo_ready.locks import check_locks
from repo_ready.models import FAIL, PASS, WARN, Report
from repo_ready.scan import scan_repository

PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["demo-lib>=1"]\n'
PYTEST_PYPROJECT = PYPROJECT + "\n[tool.pytest.ini_options]\n"
PACKAGE_JSON = json.dumps({"name": "demo", "scripts": {"test": "node --test"}})
PACKAGE_LOCK = json.dumps({"lockfileVersion": 3, "packages": {"": {"name": "demo"}}})


class ContractTestCase(unittest.TestCase):
    def emit(self, files: dict[str, str], repeat_runs: int | None = None):
        with tempfile.TemporaryDirectory() as root:
            for name, text in files.items():
                path = Path(root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            detection = detect(root)
            discovery = discover(root, detection)
            return emit_contract(
                detection, discovery, check_locks(root), scan_repository(root), repeat_runs
            )

    def assert_refused(self, files: dict[str, str], finding_id: str, severity: str):
        contract, findings = self.emit(files)
        self.assertIsNone(contract)
        self.assertEqual([(f.id, f.severity) for f in findings], [(finding_id, severity)])
        return findings[0]


class TestEmitted(ContractTestCase):
    def test_python_contract(self) -> None:
        contract, findings = self.emit(
            {"pyproject.toml": PYTEST_PYPROJECT, "requirements.lock": "demo-lib==1.2\n"}
        )
        self.assertEqual(
            contract,
            {
                "ecosystem": "python",
                "lock_files": "requirements.lock",
                "network_mode": "none",
                "repeat_runs": "none",
                "schema_version": "0.1",
                "verify_command": "python -m pytest -q",
            },
        )
        self.assertEqual(list(contract), sorted(contract))
        self.assertEqual([(f.id, f.severity) for f in findings], [("contract.emitted", PASS)])

    def test_multiple_lock_files_are_comma_joined(self) -> None:
        contract, _ = self.emit(
            {
                "pyproject.toml": PYTEST_PYPROJECT,
                "requirements.lock": "demo-lib==1.2\n",
                "requirements-dev.lock": "pytest==8.0\n",
            }
        )
        self.assertEqual(contract["lock_files"], "requirements-dev.lock,requirements.lock")

    def test_node_contract_with_repeat(self) -> None:
        contract, _ = self.emit(
            {"package.json": PACKAGE_JSON, "package-lock.json": PACKAGE_LOCK}, repeat_runs=3
        )
        self.assertEqual(contract["ecosystem"], "node")
        self.assertEqual(contract["verify_command"], "npm test")
        self.assertEqual(contract["lock_files"], "package-lock.json")
        self.assertEqual(contract["repeat_runs"], "3")

    def test_contract_is_report_compatible_and_deterministic(self) -> None:
        files = {"pyproject.toml": PYTEST_PYPROJECT, "requirements.lock": "demo-lib==1.2\n"}
        first, second = self.emit(files), self.emit(files)
        self.assertEqual(first, second)
        contract, findings = first
        self.assertTrue(all(isinstance(v, str) for v in contract.values()))
        report = Report(findings=findings, contract=contract)
        self.assertEqual(report.status, PASS)
        self.assertNotIn(tempfile.gettempdir(), json.dumps(report.to_dict()))


class TestRefused(ContractTestCase):
    def test_no_command(self) -> None:
        finding = self.assert_refused(
            {"pyproject.toml": PYPROJECT, "requirements.lock": "demo-lib==1.2\n"},
            "contract.unavailable",
            WARN,
        )
        self.assertIn("no test command", finding.message)

    def test_multiple_commands(self) -> None:
        finding = self.assert_refused(
            {
                "pyproject.toml": PYTEST_PYPROJECT,
                "requirements.lock": "demo-lib==1.2\n",
                "package.json": PACKAGE_JSON,
                "package-lock.json": PACKAGE_LOCK,
            },
            "contract.unavailable",
            WARN,
        )
        self.assertIn("npm test; python -m pytest -q", finding.message)

    def test_missing_lock_blocks(self) -> None:
        finding = self.assert_refused(
            {"pyproject.toml": PYTEST_PYPROJECT}, "contract.blocked", FAIL
        )
        self.assertIn("dependency.lock_missing", finding.message)

    def test_inconsistent_lock_blocks(self) -> None:
        finding = self.assert_refused(
            {"pyproject.toml": PYTEST_PYPROJECT, "requirements.lock": "other==1.0\n"},
            "contract.blocked",
            FAIL,
        )
        self.assertIn("dependency.lock_inconsistent", finding.message)

    def test_malformed_manifest_blocks(self) -> None:
        finding = self.assert_refused(
            {
                "package.json": PACKAGE_JSON[:-1],
                "package-lock.json": PACKAGE_LOCK,
                "tests/test_ok.py": "",
                "requirements.lock": "",
            },
            "contract.blocked",
            FAIL,
        )
        self.assertIn("detect.package_json_invalid", finding.message)


if __name__ == "__main__":
    unittest.main()
