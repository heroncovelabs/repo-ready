import tempfile
import unittest
from pathlib import Path

from repo_ready.contract import _lock_files, emit_contract
from repo_ready.detect import detect
from repo_ready.discover import CommandCandidate, Discovery
from repo_ready.models import PASS

GO_MOD = "module example.com/demo\n\ngo 1.22\n"
GO_SUM = "example.com/lib v1.0.0 h1:abc=\n"
CARGO_TOML = '[package]\nname = "demo"\nversion = "0.1.0"\n'
CARGO_LOCK = 'version = 3\n\n[[package]]\nname = "demo"\nversion = "0.1.0"\n'


class GoRustContractTestCase(unittest.TestCase):
    def emit(self, files: dict[str, str], candidate: CommandCandidate):
        with tempfile.TemporaryDirectory() as root:
            for name, text in files.items():
                Path(root, name).write_text(text, encoding="utf-8")
            detection = detect(root)
        lock_files = _lock_files(detection, candidate.ecosystem)
        contract, findings = emit_contract(detection, Discovery((candidate,)), (), ())
        return lock_files, contract, findings

    def assert_emitted(self, findings, evidence: tuple[str, ...]) -> None:
        self.assertEqual([(f.id, f.severity) for f in findings], [("contract.emitted", PASS)])
        self.assertEqual(findings[0].evidence, evidence)


class TestGoContract(GoRustContractTestCase):
    CANDIDATE = CommandCandidate("go", "go test ./...", ("go.mod",))

    def test_with_go_sum(self) -> None:
        lock_files, contract, findings = self.emit(
            {"go.mod": GO_MOD, "go.sum": GO_SUM}, self.CANDIDATE
        )
        self.assertEqual(lock_files, ("go.sum",))
        self.assertEqual(contract["ecosystem"], "go")
        self.assertEqual(contract["lock_files"], "go.sum")
        self.assertEqual(list(contract), sorted(contract))
        self.assert_emitted(findings, ("go.mod", "go.sum"))

    def test_without_go_sum(self) -> None:
        lock_files, contract, findings = self.emit({"go.mod": GO_MOD}, self.CANDIDATE)
        self.assertEqual(lock_files, ())
        self.assertEqual(contract["lock_files"], "none")
        self.assert_emitted(findings, ("go.mod",))


class TestRustContract(GoRustContractTestCase):
    CANDIDATE = CommandCandidate("rust", "cargo test", ("Cargo.toml",))

    def test_with_cargo_lock(self) -> None:
        lock_files, contract, findings = self.emit(
            {"Cargo.toml": CARGO_TOML, "Cargo.lock": CARGO_LOCK}, self.CANDIDATE
        )
        self.assertEqual(lock_files, ("Cargo.lock",))
        self.assertEqual(contract["ecosystem"], "rust")
        self.assertEqual(contract["lock_files"], "Cargo.lock")
        self.assertEqual(list(contract), sorted(contract))
        self.assert_emitted(findings, ("Cargo.lock", "Cargo.toml"))

    def test_without_cargo_lock(self) -> None:
        lock_files, contract, findings = self.emit({"Cargo.toml": CARGO_TOML}, self.CANDIDATE)
        self.assertEqual(lock_files, ())
        self.assertEqual(contract["lock_files"], "none")
        self.assert_emitted(findings, ("Cargo.toml",))


if __name__ == "__main__":
    unittest.main()
