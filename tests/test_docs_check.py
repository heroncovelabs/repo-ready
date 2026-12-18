import tempfile
import unittest
from pathlib import Path

from repo_ready.docs_check import check_repo_docs

README = "# Project\n\nSee [the guide](docs/guide.md) for details.\n"


class DocsCheckTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()

    def write(self, rel: str, text: str = "content\n") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_complete_repo(self) -> None:
        self.write("README.md", README)
        self.write("LICENSE", "MIT License\n")
        self.write("CONTRIBUTING.md", "# Contributing\n")
        self.write("docs/guide.md", "# Guide\n")

    def broken_targets(self, readme: str) -> list[str]:
        self.write("README.md", readme)
        return [link["target"] for link in check_repo_docs(self.root)["broken_links"]]


class TestHappyPath(DocsCheckTestCase):
    def test_complete_repository_passes(self) -> None:
        self.write_complete_repo()
        report = check_repo_docs(self.root)
        self.assertEqual(
            report,
            {
                "ok": True,
                "readme": {
                    "path": "README.md",
                    "exists": True,
                    "non_empty": True,
                    "has_heading": True,
                },
                "license": "LICENSE",
                "community_docs": ["CONTRIBUTING.md"],
                "broken_links": [],
                "errors": [],
                "warnings": [],
            },
        )

    def test_accepts_string_root(self) -> None:
        self.write_complete_repo()
        self.assertTrue(check_repo_docs(str(self.root))["ok"])

    def test_report_is_deterministic(self) -> None:
        self.write_complete_repo()
        self.write("README.md", "# P\n[a](missing-b.md) [b](missing-a.md)\n")
        self.assertEqual(check_repo_docs(self.root), check_repo_docs(self.root))


class TestReadme(DocsCheckTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("LICENSE")
        self.write("SECURITY.md")

    def test_missing_readme_is_error(self) -> None:
        report = check_repo_docs(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(
            report["readme"],
            {"path": None, "exists": False, "non_empty": False, "has_heading": False},
        )
        self.assertEqual(report["errors"], ["README.md is missing"])

    def test_whitespace_only_readme_is_empty(self) -> None:
        self.write("README.md", "  \n\t\n")
        report = check_repo_docs(self.root)
        self.assertTrue(report["readme"]["exists"])
        self.assertFalse(report["readme"]["non_empty"])
        self.assertEqual(report["errors"], ["README.md is empty"])

    def test_readme_without_heading_is_error(self) -> None:
        self.write("README.md", "Just some prose.\n#hashtag is not a heading\n")
        report = check_repo_docs(self.root)
        self.assertTrue(report["readme"]["non_empty"])
        self.assertFalse(report["readme"]["has_heading"])
        self.assertEqual(report["errors"], ["README.md has no markdown heading"])

    def test_heading_styles(self) -> None:
        for text in ("## Sub heading\n", "Title\n=====\n", "Title\n---\n", "#\n"):
            with self.subTest(text=text):
                self.write("README.md", text)
                self.assertTrue(check_repo_docs(self.root)["readme"]["has_heading"])

    def test_heading_inside_code_fence_does_not_count(self) -> None:
        self.write("README.md", "Intro\n\n```sh\n# comment\n```\n")
        self.assertFalse(check_repo_docs(self.root)["readme"]["has_heading"])

    def test_readme_name_is_case_insensitive(self) -> None:
        self.write("readme.md", "# Lower\n")
        report = check_repo_docs(self.root)
        self.assertEqual(report["readme"]["path"], "readme.md")
        self.assertTrue(report["ok"])

    def test_invalid_utf8_does_not_crash(self) -> None:
        (self.root / "README.md").write_bytes(b"# Title \xff\xfe\n")
        self.assertTrue(check_repo_docs(self.root)["ok"])


class TestLicense(DocsCheckTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("README.md", "# Project\n")
        self.write("CONTRIBUTING.md")

    def test_missing_license_is_error(self) -> None:
        report = check_repo_docs(self.root)
        self.assertIsNone(report["license"])
        self.assertEqual(report["errors"], ["LICENSE file is missing"])
        self.assertFalse(report["ok"])

    def test_license_name_variants(self) -> None:
        for name in ("LICENSE.md", "license.txt", "LICENCE", "COPYING"):
            with self.subTest(name=name):
                self.write(name)
                self.assertEqual(check_repo_docs(self.root)["license"], name)
                (self.root / name).unlink()

    def test_license_directory_does_not_count(self) -> None:
        (self.root / "LICENSE").mkdir()
        self.assertIsNone(check_repo_docs(self.root)["license"])

    def test_nested_license_does_not_count(self) -> None:
        self.write("vendor/LICENSE")
        self.assertIsNone(check_repo_docs(self.root)["license"])


class TestCommunityDocs(DocsCheckTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("README.md", "# Project\n")
        self.write("LICENSE")

    def test_missing_community_docs_is_only_warning(self) -> None:
        report = check_repo_docs(self.root)
        self.assertTrue(report["ok"])
        self.assertEqual(report["community_docs"], [])
        self.assertEqual(report["errors"], [])
        self.assertEqual(
            report["warnings"], ["no CONTRIBUTING or SECURITY document found"]
        )

    def test_found_in_supported_locations(self) -> None:
        self.write(".github/SECURITY.md")
        self.write("docs/contributing.rst")
        self.write("CONTRIBUTING")
        self.write("other/SECURITY.md")
        report = check_repo_docs(self.root)
        self.assertEqual(
            report["community_docs"],
            [".github/SECURITY.md", "CONTRIBUTING", "docs/contributing.rst"],
        )
        self.assertEqual(report["warnings"], [])


class TestBrokenLinks(DocsCheckTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("LICENSE")
        self.write("CONTRIBUTING.md")
        self.write("docs/guide.md")

    def test_missing_target_is_flagged_with_line(self) -> None:
        self.write("README.md", "# P\n\nRead [guide](docs/guide.md).\nSee [x](docs/x.md)\n")
        report = check_repo_docs(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["broken_links"], [{"line": 4, "target": "docs/x.md"}])
        self.assertEqual(
            report["errors"], ["README.md line 4: broken link to docs/x.md"]
        )

    def test_existing_targets_pass(self) -> None:
        readme = (
            "# P\n"
            "[file](docs/guide.md) [dir](docs/) [dot](./LICENSE)\n"
            "[anchor](docs/guide.md#usage) [query](LICENSE?plain=1)\n"
            '[titled](LICENSE "License") [angle](<docs/guide.md>)\n'
        )
        self.assertEqual(self.broken_targets(readme), [])

    def test_images_are_checked(self) -> None:
        self.assertEqual(self.broken_targets("# P\n![logo](img/logo.png)\n"), ["img/logo.png"])

    def test_url_encoded_target(self) -> None:
        self.write("docs/my guide.md")
        self.assertEqual(self.broken_targets("# P\n[g](docs/my%20guide.md)\n"), [])

    def test_non_relative_links_are_ignored(self) -> None:
        readme = (
            "# P\n"
            "[web](https://example.com/missing.md) [mail](mailto:a@example.com)\n"
            "[anchor](#section) [abs](/missing.md)\n"
        )
        self.assertEqual(self.broken_targets(readme), [])

    def test_links_in_code_are_ignored(self) -> None:
        readme = "# P\n`[x](inline.md)`\n```\n[y](fenced.md)\n```\n~~~\n[z](tilde.md)\n~~~\n"
        self.assertEqual(self.broken_targets(readme), [])

    def test_link_escaping_repository_is_flagged(self) -> None:
        (self.root.parent / "outside.md").write_text("x", encoding="utf-8")
        self.assertEqual(self.broken_targets("# P\n[o](../outside.md)\n"), ["../outside.md"])

    def test_multiple_broken_links_keep_document_order(self) -> None:
        readme = "# P\n[b](b.md) [a](a.md)\n[c](c.md)\n"
        self.assertEqual(self.broken_targets(readme), ["b.md", "a.md", "c.md"])

    def test_no_links_checked_without_readme(self) -> None:
        self.assertEqual(check_repo_docs(self.root)["broken_links"], [])


class TestInvalidRoot(DocsCheckTestCase):
    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            check_repo_docs(self.root / "absent")

    def test_file_root_raises(self) -> None:
        self.write("file.txt")
        with self.assertRaises(NotADirectoryError):
            check_repo_docs(self.root / "file.txt")


if __name__ == "__main__":
    unittest.main()
