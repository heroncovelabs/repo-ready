import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.release_audit import audit_release_readiness

MIT_LICENSE = (
    "MIT License\n\n"
    "Copyright (c) 2026 Example Maintainers\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
)
CHANGELOG = "# Changelog\n\n## [1.2.0] - 2026-12-01\n\n- Added release audit.\n\n## [1.1.0]\n\n- Older.\n"


class ReleaseAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_ready_repo(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "demo"\nversion = "1.2.0"\n')
        self.write("package.json", json.dumps({"name": "demo", "version": "1.2.0"}))
        self.write("CHANGELOG.md", CHANGELOG)
        self.write("LICENSE", MIT_LICENSE)

    def audit(self, files=()):
        return audit_release_readiness(self.root, files)


class TestHappyPath(ReleaseAuditTestCase):
    def test_ready_repository_passes_every_check(self) -> None:
        self.write_ready_repo()
        result = self.audit(["src/demo/__init__.py", "README.md", "tests/test_demo.py"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["version"], "1.2.0")
        self.assertEqual(result["problems"], [])
        self.assertEqual(set(result["checks"]), {"version", "changelog", "license", "artifacts"})
        self.assertTrue(all(check["ok"] for check in result["checks"].values()))
        self.assertEqual(result["checks"]["version"]["sources"], {"pyproject.toml": "1.2.0", "package.json": "1.2.0"})
        self.assertEqual(result["checks"]["changelog"]["source"], "CHANGELOG.md")
        self.assertEqual(result["checks"]["license"]["license"], "MIT")

    def test_accepts_string_root_and_is_json_serializable(self) -> None:
        self.write_ready_repo()
        result = audit_release_readiness(str(self.root), [])
        self.assertTrue(result["ok"])
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_result_is_deterministic(self) -> None:
        self.write_ready_repo()
        files = ["b/.DS_Store", "a/x.pyc", "a/__pycache__/y.cpython-312.pyc"]
        self.assertEqual(self.audit(files), self.audit(list(reversed(files))))


class TestVersion(ReleaseAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("CHANGELOG.md", CHANGELOG)
        self.write("LICENSE", MIT_LICENSE)

    def test_pyproject_only(self) -> None:
        self.write("pyproject.toml", '[project]\nversion = "1.2.0"\n')
        result = self.audit()
        self.assertTrue(result["ok"])
        self.assertEqual(result["checks"]["version"]["sources"], {"pyproject.toml": "1.2.0"})

    def test_package_json_only(self) -> None:
        self.write("package.json", '{"version": "1.2.0"}')
        self.assertTrue(self.audit()["ok"])

    def test_poetry_version_is_read(self) -> None:
        self.write("pyproject.toml", '[tool.poetry]\nversion = "1.2.0"\n')
        self.assertEqual(self.audit()["version"], "1.2.0")

    def test_mismatch_is_reported(self) -> None:
        self.write("pyproject.toml", '[project]\nversion = "1.2.0"\n')
        self.write("package.json", '{"version": "1.3.0"}')
        result = self.audit()
        self.assertFalse(result["ok"])
        self.assertIsNone(result["version"])
        self.assertEqual(
            result["checks"]["version"]["problems"], ["version mismatch between package.json and pyproject.toml"]
        )

    def test_missing_version_is_reported(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "demo"\n')
        result = self.audit()
        self.assertFalse(result["checks"]["version"]["ok"])
        self.assertIn("no version declared", result["checks"]["version"]["problems"][0])

    def test_no_manifests_is_reported(self) -> None:
        self.assertFalse(self.audit()["checks"]["version"]["ok"])

    def test_malformed_manifests_are_reported(self) -> None:
        self.write("pyproject.toml", "[project\n")
        self.write("package.json", "{not json")
        problems = self.audit()["checks"]["version"]["problems"]
        self.assertEqual(problems, ["package.json: could not be parsed", "pyproject.toml: could not be parsed"])

    def test_non_string_version_is_reported(self) -> None:
        self.write("package.json", '{"version": 12}')
        problems = self.audit()["checks"]["version"]["problems"]
        self.assertEqual(problems, ["package.json: version is not a non-empty string"])


class TestChangelog(ReleaseAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pyproject.toml", '[project]\nversion = "1.2.0"\n')
        self.write("LICENSE", MIT_LICENSE)

    def changelog(self) -> dict:
        return self.audit()["checks"]["changelog"]

    def test_missing_changelog_and_readme(self) -> None:
        check = self.changelog()
        self.assertFalse(check["ok"])
        self.assertIsNone(check["source"])

    def test_empty_changelog_fails(self) -> None:
        self.write("CHANGELOG.md", "")
        self.assertFalse(self.changelog()["ok"])

    def test_empty_version_section_fails(self) -> None:
        self.write("CHANGELOG.md", "# Changelog\n\n## 1.2.0\n\n\n## 1.1.0\n\n- Older.\n")
        self.assertFalse(self.changelog()["ok"])

    def test_section_for_other_version_fails(self) -> None:
        self.write("CHANGELOG.md", "## 1.1.0\n\n- Older.\n## 1.2.01\n\n- Not it.\n")
        self.assertFalse(self.changelog()["ok"])

    def test_v_prefixed_heading_matches(self) -> None:
        self.write("CHANGELOG.md", "## v1.2.0\n- Fixed things.\n")
        self.assertTrue(self.changelog()["ok"])

    def test_rst_heading_matches(self) -> None:
        self.write("CHANGELOG.rst", "Changelog\n=========\n\n1.2.0\n-----\n\n* Fixed things.\n")
        check = self.changelog()
        self.assertTrue(check["ok"])
        self.assertEqual(check["source"], "CHANGELOG.rst")

    def test_readme_fallback(self) -> None:
        self.write("README.md", "# Demo\n\nIntro.\n\n## Version 1.2.0\n\nFirst stable release.\n")
        check = self.changelog()
        self.assertTrue(check["ok"])
        self.assertEqual(check["source"], "README.md")

    def test_readme_used_when_changelog_lacks_section(self) -> None:
        self.write("CHANGELOG.md", "## 1.1.0\n\n- Older.\n")
        self.write("README.md", "## 1.2.0\n\nNotes.\n")
        self.assertEqual(self.changelog()["source"], "README.md")

    def test_readme_without_version_section_fails(self) -> None:
        self.write("README.md", "# Demo\n\nVersion 1.2.0 is great.\n")
        self.assertFalse(self.changelog()["ok"])

    def test_any_version_heading_accepted_when_version_unknown(self) -> None:
        (self.root / "pyproject.toml").unlink()
        self.write("CHANGELOG.md", "## 3.4.5\n\n- Notes.\n")
        self.assertTrue(self.changelog()["ok"])


class TestLicense(ReleaseAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pyproject.toml", '[project]\nversion = "1.2.0"\n')
        self.write("CHANGELOG.md", CHANGELOG)

    def license(self) -> dict:
        return self.audit()["checks"]["license"]

    def test_missing_license(self) -> None:
        check = self.license()
        self.assertFalse(check["ok"])
        self.assertEqual(check["problems"], ["no LICENSE file found"])

    def test_bare_mit_text_starting_with_copyright(self) -> None:
        self.write("LICENSE.txt", MIT_LICENSE.split("\n", 2)[2])
        check = self.license()
        self.assertTrue(check["ok"])
        self.assertEqual((check["path"], check["license"]), ("LICENSE.txt", "MIT"))

    def test_other_osi_headers(self) -> None:
        headers = {
            "                                 Apache License\n": "Apache-2.0",
            "BSD 3-Clause License\n": "BSD",
            "ISC License\n": "ISC",
            "Mozilla Public License Version 2.0\n": "MPL-2.0",
            "GNU GENERAL PUBLIC LICENSE\n": "GPL",
            "GNU LESSER GENERAL PUBLIC LICENSE\n": "LGPL",
        }
        for header, expected in headers.items():
            with self.subTest(expected=expected):
                self.write("LICENSE", "\n" + header + "Version text.\n")
                check = self.license()
                self.assertTrue(check["ok"])
                self.assertEqual(check["license"], expected)

    def test_unrecognized_header(self) -> None:
        self.write("LICENSE", "All rights reserved. Proprietary.\n")
        check = self.license()
        self.assertFalse(check["ok"])
        self.assertIsNone(check["license"])
        self.assertEqual(check["problems"], ["LICENSE: header is not a recognized MIT/OSI license"])

    def test_copyright_line_without_mit_body_is_not_recognized(self) -> None:
        self.write("LICENSE", "Copyright (c) 2026 Example\n\nAll rights reserved.\n")
        self.assertFalse(self.license()["ok"])

    def test_template_placeholders_fail(self) -> None:
        self.write("LICENSE", MIT_LICENSE.replace("2026 Example Maintainers", "[year] [fullname]"))
        check = self.license()
        self.assertFalse(check["ok"])
        self.assertEqual(check["license"], "MIT")
        self.assertEqual(check["problems"], ["LICENSE: contains unfilled template placeholders"])

    def test_empty_license(self) -> None:
        self.write("LICENSE", "\n\n")
        self.assertFalse(self.license()["ok"])


class TestArtifacts(ReleaseAuditTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write_ready_repo()

    def test_flags_each_artifact_pattern(self) -> None:
        files = [
            "src/demo/__pycache__/mod.cpython-312.pyc",
            "src/demo/__pycache__",
            "legacy/mod.pyc",
            "docs/.DS_Store",
            ".DS_Store",
            "src/demo/mod.py",
            "notes.pyc.txt",
            "pycache/readme.md",
        ]
        result = self.audit(files)
        self.assertFalse(result["ok"])
        self.assertEqual(
            result["checks"]["artifacts"]["matches"],
            [
                ".DS_Store",
                "docs/.DS_Store",
                "legacy/mod.pyc",
                "src/demo/__pycache__",
                "src/demo/__pycache__/mod.cpython-312.pyc",
            ],
        )
        self.assertIn("uncommitted artifact tracked: legacy/mod.pyc", result["problems"])

    def test_windows_separators_and_duplicates(self) -> None:
        matches = self.audit(["pkg\\__pycache__\\a.pyc", "pkg/__pycache__/a.pyc"])["checks"]["artifacts"]["matches"]
        self.assertEqual(matches, ["pkg/__pycache__/a.pyc"])

    def test_empty_file_list_is_clean(self) -> None:
        self.assertTrue(self.audit([])["checks"]["artifacts"]["ok"])

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.audit("a.pyc")

    def test_walks_root_when_file_list_omitted(self) -> None:
        self.write("pkg/__pycache__/a.cpython-312.pyc", "")
        self.write(".git/objects/x.pyc", "")
        result = audit_release_readiness(self.root)
        self.assertEqual(result["checks"]["artifacts"]["matches"], ["pkg/__pycache__/a.cpython-312.pyc"])


class TestErrors(unittest.TestCase):
    def test_missing_root_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                audit_release_readiness(Path(tmp) / "missing", [])


if __name__ == "__main__":
    unittest.main()
