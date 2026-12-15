import tempfile
import unittest
from pathlib import Path

from repo_ready.locks import check_go_lock, check_locks, check_rust_lock
from repo_ready.models import FAIL, PASS, WARN, Finding

GO_MOD = """\
module example.com/demo

go 1.22

require github.com/pkg/errors v0.9.1

require (
\tgolang.org/x/text v0.14.0 // indirect
\tgithub.com/stretchr/testify v1.9.0
)
"""

GO_SUM = """\
github.com/pkg/errors v0.9.1 h1:FEBLx1zS214owpjy7qsBeixbURkuhQAwrK5UwLGTwt4=
github.com/pkg/errors v0.9.1/go.mod h1:bwawxfHBFNV+L2hUp1rHADufV3IMtnDRdf1r5NINEl0=
"""

CARGO_TOML = """\
[package]
name = "demo"
version = "0.1.0"
edition = "2021"
"""

CARGO_LOCK = """\
version = 3

[[package]]
name = "demo"
version = "0.1.0"
"""


class LockTestCase(unittest.TestCase):
    def repo(self, files: dict[str, str]) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        return root

    def assertOnly(self, findings: tuple[Finding, ...], finding_id: str, severity: str) -> None:
        self.assertTrue(findings)
        self.assertEqual({(f.id, f.severity) for f in findings}, {(finding_id, severity)}, findings)


class TestGoLock(LockTestCase):
    def test_no_go_project(self) -> None:
        self.assertEqual(check_go_lock(self.repo({"go.sum": GO_SUM})), ())

    def test_go_sum_present_passes(self) -> None:
        findings = check_go_lock(self.repo({"go.mod": GO_MOD, "go.sum": GO_SUM}))
        self.assertOnly(findings, "dependency.lock_ok", PASS)
        self.assertEqual(findings[0].evidence, ("go.mod", "go.sum"))

    def test_go_sum_missing_with_requirements(self) -> None:
        findings = check_go_lock(self.repo({"go.mod": GO_MOD}))
        self.assertOnly(findings, "dependency.lock_missing", FAIL)
        self.assertIn("3 module(s)", findings[0].message)
        self.assertEqual(findings[0].evidence, ("go.mod",))

    def test_single_line_require_without_go_sum(self) -> None:
        go_mod = "module example.com/demo\n\nrequire github.com/pkg/errors v0.9.1\n"
        findings = check_go_lock(self.repo({"go.mod": go_mod}))
        self.assertOnly(findings, "dependency.lock_missing", FAIL)

    def test_no_requirements_without_go_sum_passes(self) -> None:
        go_mod = "module example.com/demo\n\ngo 1.22\n\nrequire ()\n// require x v1.0.0\n"
        self.assertOnly(check_go_lock(self.repo({"go.mod": go_mod})), "dependency.lock_ok", PASS)

    def test_malformed_go_sum(self) -> None:
        go_sum = GO_SUM + "github.com/broken v1.0.0\nnot a go.sum line at all\n"
        findings = check_go_lock(self.repo({"go.mod": GO_MOD, "go.sum": go_sum}))
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertEqual(len(findings), 2)
        self.assertIn("go.sum:3: malformed go.sum line", findings[0].message)

    def test_malformed_go_mod(self) -> None:
        cases = {
            "unterminated block": "module m\n\nrequire (\n\tgithub.com/a v1.0.0\n",
            "missing version": "module m\n\nrequire github.com/a\n",
        }
        for label, go_mod in cases.items():
            with self.subTest(label=label):
                findings = check_go_lock(self.repo({"go.mod": go_mod, "go.sum": GO_SUM}))
                self.assertOnly(findings, "dependency.manifest_invalid", WARN)


class TestRustLock(LockTestCase):
    def test_no_rust_project(self) -> None:
        self.assertEqual(check_rust_lock(self.repo({"Cargo.lock": CARGO_LOCK})), ())

    def test_valid_lock_passes(self) -> None:
        findings = check_rust_lock(self.repo({"Cargo.toml": CARGO_TOML, "Cargo.lock": CARGO_LOCK}))
        self.assertOnly(findings, "dependency.lock_ok", PASS)
        self.assertEqual(findings[0].evidence, ("Cargo.lock", "Cargo.toml"))

    def test_lock_missing(self) -> None:
        findings = check_rust_lock(self.repo({"Cargo.toml": CARGO_TOML}))
        self.assertOnly(findings, "dependency.lock_missing", FAIL)
        self.assertEqual(findings[0].evidence, ("Cargo.toml",))

    def test_invalid_toml_lock(self) -> None:
        root = self.repo({"Cargo.toml": CARGO_TOML, "Cargo.lock": "[[package]\nname = \n"})
        findings = check_rust_lock(root)
        self.assertOnly(findings, "dependency.lock_inconsistent", FAIL)
        self.assertIn("malformed lock", findings[0].message)


class TestCheckLocksIntegration(LockTestCase):
    def test_go_and_rust_findings_are_included(self) -> None:
        root = self.repo({"go.mod": GO_MOD, "Cargo.toml": CARGO_TOML})
        findings = check_locks(root)
        self.assertEqual(
            {(f.id, f.severity, f.evidence) for f in findings},
            {
                ("dependency.lock_missing", FAIL, ("go.mod",)),
                ("dependency.lock_missing", FAIL, ("Cargo.toml",)),
            },
        )
        self.assertEqual(list(findings), sorted(findings, key=Finding.sort_key))

    def test_nested_project_evidence(self) -> None:
        root = self.repo(
            {
                "svc/go.mod": GO_MOD,
                "svc/go.sum": GO_SUM,
                "svc/Cargo.toml": CARGO_TOML,
                "svc/Cargo.lock": CARGO_LOCK,
            }
        )
        findings = check_locks(root, "svc")
        self.assertOnly(findings, "dependency.lock_ok", PASS)
        for finding in findings:
            for path in finding.evidence:
                self.assertTrue(path.startswith("svc/"), path)

    def test_unrelated_project_is_unaffected(self) -> None:
        self.assertEqual(check_locks(self.repo({"README.md": "x"})), ())


if __name__ == "__main__":
    unittest.main()
