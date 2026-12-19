import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.release_readiness_check import (
    ReadinessIssue,
    ReadinessReport,
    check_release_readiness,
    is_semver,
)

PYPROJECT = """\
[project]
name = "demo-pkg"
version = "1.2.0"
description = "A demo package"
readme = "README.md"
license = {text = "MIT"}
requires-python = ">=3.11"
"""
CHANGELOG = """\
# Changelog

## [Unreleased]

## [1.2.0] - 2026-12-01

### Added

- Release readiness check.

## [1.1.0] - 2026-11-01

- Older change.
"""


class ReadinessTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_ready_repo(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write("README.md", "# demo\n")
        self.write("CHANGELOG.md", CHANGELOG)
        self.write("LICENSE", "MIT License\n\nCopyright (c) 2026 Example\n")
        self.write("src/demo_pkg/__init__.py", '__version__ = "1.2.0"\n')

    def messages(self, report: ReadinessReport, check: str) -> list[str]:
        return [issue.message for issue in report.issues if issue.check == check]


class TestIsSemver(unittest.TestCase):
    def test_accepts_valid_versions(self) -> None:
        for value in ("0.0.0", "1.2.3", "10.20.30", "1.0.0-alpha.1", "1.0.0-rc.1+build.5", "1.0.0+20261219"):
            with self.subTest(value=value):
                self.assertTrue(is_semver(value))

    def test_rejects_invalid_versions(self) -> None:
        for value in ("1.2", "v1.2.3", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3+", "1.2.3.4", "", " 1.2.3", None, 123):
            with self.subTest(value=value):
                self.assertFalse(is_semver(value))


class TestHappyPath(ReadinessTestCase):
    def test_ready_repository_passes(self) -> None:
        self.write_ready_repo()
        report = check_release_readiness(self.root)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.version, "1.2.0")
        self.assertEqual(report.versions, {"pyproject.toml": "1.2.0", "src/demo_pkg/__init__.py": "1.2.0"})
        self.assertEqual(report.failed_checks(), [])

    def test_expected_version_with_v_prefix_matches(self) -> None:
        self.write_ready_repo()
        self.assertTrue(check_release_readiness(str(self.root), expected_version="v1.2.0").ok)

    def test_all_version_sources_agree(self) -> None:
        self.write_ready_repo()
        self.write("setup.cfg", "[metadata]\nversion = 1.2.0\n")
        self.write("package.json", json.dumps({"version": "1.2.0"}))
        report = check_release_readiness(self.root)
        self.assertTrue(report.ok)
        self.assertEqual(set(report.versions), {"pyproject.toml", "setup.cfg", "package.json", "src/demo_pkg/__init__.py"})

    def test_dynamic_version_from_flat_layout_package(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", PYPROJECT.replace('version = "1.2.0"', 'dynamic = ["version"]'))
        (self.root / "src/demo_pkg/__init__.py").unlink()
        self.write("demo_pkg/__init__.py", '"""Demo."""\n__version__ = "1.2.0"\n')
        report = check_release_readiness(self.root)
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.versions, {"demo_pkg/__init__.py": "1.2.0"})

    def test_setup_cfg_attr_directive_is_ignored(self) -> None:
        self.write_ready_repo()
        self.write("setup.cfg", "[metadata]\nversion = attr: demo_pkg.__version__\n")
        self.assertTrue(check_release_readiness(self.root).ok)

    def test_license_classifier_and_readme_table_accepted(self) -> None:
        self.write_ready_repo()
        text = PYPROJECT.replace('license = {text = "MIT"}\n', "").replace(
            'readme = "README.md"', 'readme = {file = "README.md", content-type = "text/markdown"}'
        )
        text += 'classifiers = ["License :: OSI Approved :: MIT License"]\n'
        self.write("pyproject.toml", text)
        self.assertTrue(check_release_readiness(self.root).ok)

    def test_alternative_license_and_changelog_names(self) -> None:
        self.write_ready_repo()
        (self.root / "LICENSE").rename(self.root / "COPYING")
        (self.root / "CHANGELOG.md").rename(self.root / "HISTORY.md")
        self.assertTrue(check_release_readiness(self.root).ok)

    def test_prerelease_version(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", PYPROJECT.replace("1.2.0", "2.0.0-rc.1"))
        self.write("src/demo_pkg/__init__.py", '__version__ = "2.0.0-rc.1"\n')
        self.write("CHANGELOG.md", "# Changelog\n\n## v2.0.0-rc.1\n\n- Candidate.\n\n" + CHANGELOG)
        report = check_release_readiness(self.root)
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.version, "2.0.0-rc.1")


class TestVersionCheck(ReadinessTestCase):
    def test_mismatched_versions(self) -> None:
        self.write_ready_repo()
        self.write("src/demo_pkg/__init__.py", '__version__ = "1.1.0"\n')
        report = check_release_readiness(self.root)
        self.assertIsNone(report.version)
        self.assertEqual(
            self.messages(report, "version"),
            ["versions disagree: pyproject.toml=1.2.0, src/demo_pkg/__init__.py=1.1.0"],
        )
        self.assertEqual(report.failed_checks(), ["version"])

    def test_invalid_semver_is_reported(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", PYPROJECT.replace("1.2.0", "1.2"))
        (self.root / "src/demo_pkg/__init__.py").unlink()
        report = check_release_readiness(self.root)
        self.assertIsNone(report.version)
        self.assertEqual(report.issues, (ReadinessIssue("version", "pyproject.toml", "version '1.2' is not valid semver"),))

    def test_non_string_version(self) -> None:
        self.write_ready_repo()
        self.write("package.json", json.dumps({"version": 1}))
        report = check_release_readiness(self.root)
        self.assertEqual(self.messages(report, "version"), ["version is not a string"])

    def test_expected_version_mismatch(self) -> None:
        self.write_ready_repo()
        report = check_release_readiness(self.root, expected_version="1.3.0")
        self.assertEqual(self.messages(report, "version"), ["declared version 1.2.0 does not match expected 1.3.0"])
        self.assertIsNone(report.version)

    def test_no_version_declared(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", PYPROJECT.replace('version = "1.2.0"\n', ""))
        (self.root / "src/demo_pkg/__init__.py").unlink()
        report = check_release_readiness(self.root)
        self.assertIn("no version declared in any known file", self.messages(report, "version"))
        self.assertIn("project.version is neither set nor declared dynamic", self.messages(report, "metadata"))

    def test_unparseable_sources(self) -> None:
        self.write_ready_repo()
        self.write("package.json", "{not json")
        self.write("setup.cfg", "no section header\n")
        self.write("src/demo_pkg/__init__.py", "def broken(:\n")
        report = check_release_readiness(self.root)
        paths = sorted(issue.path for issue in report.issues if issue.message == "could not be parsed")
        self.assertEqual(paths, ["package.json", "setup.cfg", "src/demo_pkg/__init__.py"])


class TestChangelogCheck(ReadinessTestCase):
    def test_missing_changelog(self) -> None:
        self.write_ready_repo()
        (self.root / "CHANGELOG.md").unlink()
        report = check_release_readiness(self.root)
        self.assertEqual(report.issues, (ReadinessIssue("changelog", "", "no changelog file found"),))

    def test_missing_entry(self) -> None:
        self.write_ready_repo()
        self.write("CHANGELOG.md", "# Changelog\n\n## 1.1.0\n\n- Older.\n")
        self.assertEqual(self.messages(check_release_readiness(self.root), "changelog"), ["no entry for version 1.2.0"])

    def test_version_prefix_does_not_count_as_entry(self) -> None:
        self.write_ready_repo()
        self.write("CHANGELOG.md", "# Changelog\n\n## 1.2.0.1\n\n- Odd.\n\n## 11.2.0\n\n- Other.\n")
        self.assertEqual(self.messages(check_release_readiness(self.root), "changelog"), ["no entry for version 1.2.0"])

    def test_empty_entry(self) -> None:
        self.write_ready_repo()
        self.write("CHANGELOG.md", "# Changelog\n\n## [1.2.0]\n\n### Added\n\n## [1.1.0]\n\n- Older.\n")
        self.assertEqual(self.messages(check_release_readiness(self.root), "changelog"), ["entry for 1.2.0 is empty"])

    def test_empty_entry_at_end_of_file(self) -> None:
        self.write_ready_repo()
        self.write("CHANGELOG.md", "# Changelog\n\n## 1.2.0\n\n")
        self.assertEqual(self.messages(check_release_readiness(self.root), "changelog"), ["entry for 1.2.0 is empty"])

    def test_entry_not_newest(self) -> None:
        self.write_ready_repo()
        self.write("CHANGELOG.md", "# Changelog\n\n## 1.3.0\n\n- Newer.\n\n## 1.2.0\n\n- Current.\n")
        self.assertEqual(
            self.messages(check_release_readiness(self.root), "changelog"),
            ["entry for 1.2.0 is not the newest version entry"],
        )

    def test_skipped_when_version_invalid(self) -> None:
        self.write_ready_repo()
        self.write("src/demo_pkg/__init__.py", '__version__ = "9.9.9"\n')
        (self.root / "CHANGELOG.md").unlink()
        self.assertEqual(check_release_readiness(self.root).failed_checks(), ["version"])


class TestLicenseCheck(ReadinessTestCase):
    def test_missing_license(self) -> None:
        self.write_ready_repo()
        (self.root / "LICENSE").unlink()
        report = check_release_readiness(self.root)
        self.assertEqual(report.issues, (ReadinessIssue("license", "", "no LICENSE file found"),))

    def test_blank_license(self) -> None:
        self.write_ready_repo()
        self.write("LICENSE", "  \n\n")
        report = check_release_readiness(self.root)
        self.assertEqual(report.issues, (ReadinessIssue("license", "LICENSE", "file is empty"),))


class TestMetadataCheck(ReadinessTestCase):
    def test_missing_pyproject(self) -> None:
        self.write_ready_repo()
        (self.root / "pyproject.toml").unlink()
        report = check_release_readiness(self.root)
        self.assertIn(ReadinessIssue("metadata", "pyproject.toml", "file is missing"), report.issues)
        self.assertIn("no version declared in any known file", self.messages(report, "version"))

    def test_invalid_toml(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", "[project\n")
        self.assertIn("could not be parsed", self.messages(check_release_readiness(self.root), "metadata"))

    def test_missing_project_table(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", "[tool.black]\nline-length = 100\n")
        self.assertIn("has no [project] table", self.messages(check_release_readiness(self.root), "metadata"))

    def test_incomplete_metadata(self) -> None:
        self.write_ready_repo()
        self.write("pyproject.toml", '[project]\nname = "-bad name"\nversion = "1.2.0"\ndescription = "TODO"\n')
        self.assertEqual(
            self.messages(check_release_readiness(self.root), "metadata"),
            [
                "project.description contains placeholder text",
                "project.license is not declared",
                "project.name is not a valid package name",
                "project.readme is not set",
                "project.requires-python is not set",
            ],
        )

    def test_missing_name_description_and_readme_file(self) -> None:
        self.write_ready_repo()
        text = PYPROJECT.replace('name = "demo-pkg"\n', "").replace('description = "A demo package"\n', "")
        self.write("pyproject.toml", text)
        (self.root / "README.md").unlink()
        self.assertEqual(
            self.messages(check_release_readiness(self.root), "metadata"),
            [
                "project.description is missing",
                "project.name is missing",
                "project.readme points to a missing file",
            ],
        )


class TestReportShape(ReadinessTestCase):
    def test_root_must_be_directory(self) -> None:
        with self.assertRaises(ValueError):
            check_release_readiness(self.root / "missing")

    def test_to_dict_is_json_serializable_and_sorted(self) -> None:
        self.write_ready_repo()
        (self.root / "LICENSE").unlink()
        self.write("src/demo_pkg/__init__.py", '__version__ = "1.1.0"\n')
        result = check_release_readiness(self.root).to_dict()
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed_checks"], ["version", "license"])
        self.assertEqual(result["issues"], sorted(result["issues"], key=lambda i: (i["check"], i["path"], i["message"])))

    def test_deterministic(self) -> None:
        self.write_ready_repo()
        self.write("README.md", "")
        (self.root / "CHANGELOG.md").unlink()
        self.assertEqual(check_release_readiness(self.root), check_release_readiness(self.root))


if __name__ == "__main__":
    unittest.main()
