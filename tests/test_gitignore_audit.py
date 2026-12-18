import tempfile
import unittest
from pathlib import Path

from repo_ready.gitignore_audit import REMEDIATION_HEADER, audit_gitignore

FULL_GITIGNORE = ".env\n__pycache__/\nnode_modules/\n.DS_Store\ndist/\n*.pem\n"


class GitignoreAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        (self.root / rel).write_text(text, encoding="utf-8")


class TestEcosystemDetection(GitignoreAuditTestCase):
    def test_no_markers_detects_nothing_and_requires_baseline(self) -> None:
        result = audit_gitignore(self.root)
        self.assertEqual(result["ecosystems"], [])
        self.assertEqual(result["required"], [".env", ".DS_Store", "*.pem"])

    def test_detects_each_ecosystem_from_root_markers(self) -> None:
        cases = {
            "pyproject.toml": "python",
            "setup.py": "python",
            "setup.cfg": "python",
            "requirements.txt": "python",
            "Pipfile": "python",
            "package.json": "node",
            "go.mod": "go",
            "Cargo.toml": "rust",
        }
        for marker, ecosystem in cases.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / marker).write_text("", encoding="utf-8")
                self.assertEqual(audit_gitignore(tmp)["ecosystems"], [ecosystem])

    def test_multiple_ecosystems_in_canonical_order(self) -> None:
        for marker in ("Cargo.toml", "package.json", "go.mod", "pyproject.toml"):
            self.write(marker)
        self.assertEqual(audit_gitignore(self.root)["ecosystems"], ["python", "node", "go", "rust"])

    def test_nested_markers_are_ignored(self) -> None:
        (self.root / "sub").mkdir()
        (self.root / "sub" / "package.json").write_text("{}", encoding="utf-8")
        self.assertEqual(audit_gitignore(self.root)["ecosystems"], [])

    def test_marker_directory_is_not_a_marker(self) -> None:
        (self.root / "go.mod").mkdir()
        self.assertEqual(audit_gitignore(self.root)["ecosystems"], [])


class TestRequiredPatterns(GitignoreAuditTestCase):
    def test_python_requirements(self) -> None:
        result = audit_gitignore(self.root, ecosystems=["python"])
        self.assertEqual(result["required"], [".env", "__pycache__/", ".DS_Store", "dist/", "*.pem"])

    def test_node_requirements(self) -> None:
        result = audit_gitignore(self.root, ecosystems=["node"])
        self.assertEqual(result["required"], [".env", "node_modules/", ".DS_Store", "dist/", "*.pem"])

    def test_go_and_rust_use_baseline(self) -> None:
        result = audit_gitignore(self.root, ecosystems=["go", "rust"])
        self.assertEqual(result["ecosystems"], ["go", "rust"])
        self.assertEqual(result["required"], [".env", ".DS_Store", "*.pem"])

    def test_explicit_ecosystems_override_detection(self) -> None:
        self.write("package.json", "{}")
        result = audit_gitignore(self.root, ecosystems=("python",))
        self.assertEqual(result["ecosystems"], ["python"])
        self.assertNotIn("node_modules/", result["required"])

    def test_explicit_ecosystems_are_deduplicated_and_ordered(self) -> None:
        result = audit_gitignore(self.root, ecosystems=["rust", "python", "rust"])
        self.assertEqual(result["ecosystems"], ["python", "rust"])

    def test_empty_explicit_ecosystems_requires_baseline(self) -> None:
        self.write("pyproject.toml")
        result = audit_gitignore(self.root, ecosystems=[])
        self.assertEqual(result["ecosystems"], [])
        self.assertEqual(result["required"], [".env", ".DS_Store", "*.pem"])

    def test_unknown_ecosystem_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "java"):
            audit_gitignore(self.root, ecosystems=["python", "java"])

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_gitignore(self.root / "absent")


class TestCoverage(GitignoreAuditTestCase):
    def test_complete_gitignore_is_ok(self) -> None:
        self.write("pyproject.toml")
        self.write("package.json", "{}")
        self.write(".gitignore", FULL_GITIGNORE)
        result = audit_gitignore(self.root)
        self.assertTrue(result["ok"])
        self.assertTrue(result["gitignore_present"])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["present"], result["required"])
        self.assertEqual(result["remediation"], "")

    def test_missing_gitignore_reports_everything(self) -> None:
        self.write("pyproject.toml")
        result = audit_gitignore(self.root)
        self.assertFalse(result["ok"])
        self.assertFalse(result["gitignore_present"])
        self.assertEqual(result["present"], [])
        self.assertEqual(result["missing"], [".env", "__pycache__/", ".DS_Store", "dist/", "*.pem"])

    def test_partial_gitignore_reports_only_missing(self) -> None:
        self.write("package.json", "{}")
        self.write(".gitignore", "node_modules/\n.env\n")
        result = audit_gitignore(self.root)
        self.assertEqual(result["present"], [".env", "node_modules/"])
        self.assertEqual(result["missing"], [".DS_Store", "dist/", "*.pem"])

    def test_equivalent_spellings_are_accepted(self) -> None:
        self.write(".gitignore", "/.env\n**/__pycache__\n/node_modules\n**/.DS_Store\n/dist\n*.pem\n")
        result = audit_gitignore(self.root, ecosystems=["python", "node"])
        self.assertTrue(result["ok"], result["missing"])

    def test_directory_only_rule_does_not_cover_file_pattern(self) -> None:
        self.write(".gitignore", ".env/\n.DS_Store\n*.pem\n")
        self.assertEqual(audit_gitignore(self.root)["missing"], [".env"])

    def test_negation_without_slash_cancels_directory_pattern(self) -> None:
        self.write(".gitignore", ".env\n.DS_Store\n*.pem\ndist/\n!dist\n")
        self.assertEqual(audit_gitignore(self.root, ecosystems=["node"])["missing"], ["node_modules/", "dist/"])

    def test_comments_blank_lines_whitespace_and_crlf(self) -> None:
        self.write(".gitignore", "# .env\n\n   \r\n  .DS_Store  \r\n*.pem\r\n")
        result = audit_gitignore(self.root)
        self.assertEqual(result["present"], [".DS_Store", "*.pem"])
        self.assertEqual(result["missing"], [".env"])

    def test_later_negation_cancels_pattern(self) -> None:
        self.write(".gitignore", ".env\n.DS_Store\n*.pem\n!.env\n")
        self.assertEqual(audit_gitignore(self.root)["missing"], [".env"])

    def test_pattern_after_negation_restores_coverage(self) -> None:
        self.write(".gitignore", "!.env\n.env\n.DS_Store\n*.pem\n")
        self.assertTrue(audit_gitignore(self.root)["ok"])

    def test_similar_patterns_do_not_count(self) -> None:
        self.write(".gitignore", ".env.example\n*.pem.bak\nDS_Store\n")
        self.assertEqual(audit_gitignore(self.root)["missing"], [".env", ".DS_Store", "*.pem"])

    def test_invalid_utf8_gitignore_is_tolerated(self) -> None:
        (self.root / ".gitignore").write_bytes(b"\xff\xfe\n.env\n.DS_Store\n*.pem\n")
        self.assertTrue(audit_gitignore(self.root)["ok"])

    def test_accepts_string_root(self) -> None:
        self.write(".gitignore", ".env\n.DS_Store\n*.pem\n")
        self.assertTrue(audit_gitignore(str(self.root))["ok"])


class TestRemediation(GitignoreAuditTestCase):
    def test_snippet_lists_missing_in_canonical_order(self) -> None:
        self.write("package.json", "{}")
        self.write("pyproject.toml")
        self.write(".gitignore", "*.pem\n")
        result = audit_gitignore(self.root)
        self.assertEqual(
            result["remediation"],
            f"{REMEDIATION_HEADER}\n.env\n__pycache__/\nnode_modules/\n.DS_Store\ndist/\n",
        )

    def test_snippet_lists_each_pattern_once(self) -> None:
        result = audit_gitignore(self.root, ecosystems=["python", "node"])
        self.assertEqual(result["remediation"].count("dist/"), 1)

    def test_applying_snippet_makes_audit_pass(self) -> None:
        self.write("Cargo.toml")
        self.write("pyproject.toml")
        self.write(".gitignore", "target/\n")
        first = audit_gitignore(self.root)
        with (self.root / ".gitignore").open("a", encoding="utf-8") as handle:
            handle.write(first["remediation"])
        self.assertTrue(audit_gitignore(self.root)["ok"])

    def test_results_are_deterministic(self) -> None:
        self.write("package.json", "{}")
        self.write("go.mod")
        self.write(".gitignore", ".env\n")
        self.assertEqual(audit_gitignore(self.root), audit_gitignore(self.root))


if __name__ == "__main__":
    unittest.main()
