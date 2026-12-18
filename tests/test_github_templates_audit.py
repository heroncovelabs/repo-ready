import tempfile
import unittest
from pathlib import Path

from repo_ready.github_templates_audit import (
    ISSUE_TEMPLATE_DIR,
    PR_TEMPLATE_PATH,
    audit_github_templates,
)

PR_TEMPLATE = """## Summary

Describe the change.

## Checklist

- [ ] Tests added
- [x] Docs updated
"""

BUG_TEMPLATE = """---
name: Bug report
about: Report a problem
---

# Bug report

## Before submitting

* [ ] I searched existing issues
"""


class GithubTemplatesAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, location: str, text: str) -> None:
        path = self.root / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_pr(self, text: str) -> None:
        self.write(PR_TEMPLATE_PATH, text)

    def write_issue(self, name: str, text: str) -> None:
        self.write(f"{ISSUE_TEMPLATE_DIR}/{name}", text)

    def audit_pr(self, text: str) -> dict:
        self.write_pr(text)
        return audit_github_templates(self.root)["pull_request_template"]


class TestHappyPath(GithubTemplatesAuditTestCase):
    def test_complete_templates_pass(self) -> None:
        self.write_pr(PR_TEMPLATE)
        self.write_issue("bug_report.md", BUG_TEMPLATE)
        self.assertEqual(
            audit_github_templates(str(self.root)),
            {
                "pull_request_template": {
                    "path": ".github/PULL_REQUEST_TEMPLATE.md",
                    "headings": ["Summary", "Checklist"],
                    "empty_headings": [],
                    "checklist_items": ["Tests added", "Docs updated"],
                    "empty_checklist_items": [],
                    "problems": [],
                    "ok": True,
                },
                "issue_templates": [
                    {
                        "path": ".github/ISSUE_TEMPLATE/bug_report.md",
                        "headings": ["Bug report", "Before submitting"],
                        "empty_headings": [],
                        "checklist_items": ["I searched existing issues"],
                        "empty_checklist_items": [],
                        "problems": [],
                        "ok": True,
                    }
                ],
                "missing": [],
                "failing": [],
                "ok": True,
            },
        )

    def test_issue_templates_sorted_and_non_markdown_skipped(self) -> None:
        self.write_pr(PR_TEMPLATE)
        self.write_issue("feature.md", PR_TEMPLATE)
        self.write_issue("bug.md", BUG_TEMPLATE)
        self.write_issue("config.yml", "blank_issues_enabled: false\n")
        self.write_issue("form.yml", "name: Form\n")
        result = audit_github_templates(self.root)
        self.assertEqual(
            [template["path"] for template in result["issue_templates"]],
            [".github/ISSUE_TEMPLATE/bug.md", ".github/ISSUE_TEMPLATE/feature.md"],
        )
        self.assertTrue(result["ok"])

    def test_checklist_marker_variants(self) -> None:
        template = self.audit_pr("# T\n- [ ] a\n* [x] b\n+ [X] c\n1. [ ] d\n2) [ ] e\n  - [ ] nested\n")
        self.assertEqual(template["checklist_items"], ["a", "b", "c", "d", "e", "nested"])

    def test_heading_levels_and_closing_hashes(self) -> None:
        template = self.audit_pr("# One #\n###### Six\n## C#\n   ### Indented\n- [ ] x\n")
        self.assertEqual(template["headings"], ["One", "Six", "C#", "Indented"])
        self.assertTrue(template["ok"])


class TestMissing(GithubTemplatesAuditTestCase):
    def test_empty_repository(self) -> None:
        self.assertEqual(
            audit_github_templates(self.root),
            {
                "pull_request_template": None,
                "issue_templates": [],
                "missing": ["pull_request_template", "issue_templates"],
                "failing": [],
                "ok": False,
            },
        )

    def test_only_pr_template(self) -> None:
        self.write_pr(PR_TEMPLATE)
        result = audit_github_templates(self.root)
        self.assertEqual(result["missing"], ["issue_templates"])
        self.assertFalse(result["ok"])

    def test_only_issue_templates(self) -> None:
        self.write_issue("bug.md", BUG_TEMPLATE)
        result = audit_github_templates(self.root)
        self.assertEqual(result["missing"], ["pull_request_template"])
        self.assertFalse(result["ok"])

    def test_issue_dir_without_markdown(self) -> None:
        self.write_pr(PR_TEMPLATE)
        self.write_issue("config.yml", "blank_issues_enabled: true\n")
        result = audit_github_templates(self.root)
        self.assertEqual(result["missing"], ["issue_templates"])

    def test_directory_named_like_template_is_ignored(self) -> None:
        (self.root / PR_TEMPLATE_PATH).mkdir(parents=True)
        (self.root / ISSUE_TEMPLATE_DIR / "dir.md").mkdir(parents=True)
        result = audit_github_templates(self.root)
        self.assertIsNone(result["pull_request_template"])
        self.assertEqual(result["issue_templates"], [])

    def test_root_must_be_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_github_templates(self.root / "nope")


class TestProblems(GithubTemplatesAuditTestCase):
    def test_empty_file(self) -> None:
        template = self.audit_pr("")
        self.assertEqual(template["problems"], ["headings", "checklist"])
        self.assertFalse(template["ok"])

    def test_empty_headings_reported_by_line(self) -> None:
        template = self.audit_pr("# Title\n##\n### ###\n#### \n- [ ] item\n")
        self.assertEqual(template["headings"], ["Title"])
        self.assertEqual(template["empty_headings"], [2, 3, 4])
        self.assertEqual(template["problems"], ["non_empty_headings"])

    def test_hashtag_without_space_is_not_heading(self) -> None:
        template = self.audit_pr("#notaheading\n- [ ] item\n")
        self.assertEqual(template["headings"], [])
        self.assertEqual(template["problems"], ["headings"])

    def test_plain_list_is_not_checklist(self) -> None:
        template = self.audit_pr("# Title\n- item\n- [] almost\n-[ ] tight\n")
        self.assertEqual(template["checklist_items"], [])
        self.assertEqual(template["problems"], ["checklist"])

    def test_empty_checklist_items_reported_by_line(self) -> None:
        template = self.audit_pr("# Title\n- [ ] ok\n- [ ]\n- [x]   \n")
        self.assertEqual(template["checklist_items"], ["ok"])
        self.assertEqual(template["empty_checklist_items"], [3, 4])
        self.assertEqual(template["problems"], ["non_empty_checklist_items"])

    def test_failing_lists_paths(self) -> None:
        self.write_pr("no structure\n")
        self.write_issue("bad.md", "# Only heading\n")
        self.write_issue("good.md", BUG_TEMPLATE)
        result = audit_github_templates(self.root)
        self.assertEqual(
            result["failing"],
            [".github/PULL_REQUEST_TEMPLATE.md", ".github/ISSUE_TEMPLATE/bad.md"],
        )
        self.assertEqual(result["missing"], [])
        self.assertFalse(result["ok"])


class TestIgnoredContent(GithubTemplatesAuditTestCase):
    def test_fenced_code_is_ignored(self) -> None:
        template = self.audit_pr("# Title\n```\n## Not heading\n- [ ] not item\n```\n")
        self.assertEqual(template["headings"], ["Title"])
        self.assertEqual(template["checklist_items"], [])

    def test_tilde_fence_not_closed_by_backticks(self) -> None:
        template = self.audit_pr("# Title\n~~~\n```\n- [ ] hidden\n~~~\n- [ ] shown\n")
        self.assertEqual(template["checklist_items"], ["shown"])

    def test_html_comments_ignored_and_line_numbers_kept(self) -> None:
        template = self.audit_pr("<!--\n# Hidden\n- [ ] hidden\n-->\n# Title\n##\n<!-- - [ ] inline --> \n- [ ] real\n")
        self.assertEqual(template["headings"], ["Title"])
        self.assertEqual(template["empty_headings"], [6])
        self.assertEqual(template["checklist_items"], ["real"])

    def test_front_matter_is_skipped(self) -> None:
        self.write_issue("bug.md", "---\nname: Bug\n# not: heading\n---\n# Bug\n- [ ] item\n")
        template = audit_github_templates(self.root)["issue_templates"][0]
        self.assertEqual(template["headings"], ["Bug"])
        self.assertTrue(template["ok"])

    def test_unterminated_front_matter_is_content(self) -> None:
        template = self.audit_pr("---\n# Title\n- [ ] item\n")
        self.assertEqual(template["headings"], ["Title"])
        self.assertTrue(template["ok"])

    def test_invalid_utf8_does_not_raise(self) -> None:
        path = self.root / PR_TEMPLATE_PATH
        path.parent.mkdir(parents=True)
        path.write_bytes(b"# Title \xff\n- [ ] item\n")
        template = audit_github_templates(self.root)["pull_request_template"]
        self.assertTrue(template["ok"])

    def test_result_is_deterministic(self) -> None:
        self.write_pr(PR_TEMPLATE)
        self.write_issue("b.md", BUG_TEMPLATE)
        self.write_issue("a.md", PR_TEMPLATE)
        self.assertEqual(audit_github_templates(self.root), audit_github_templates(self.root))


if __name__ == "__main__":
    unittest.main()
