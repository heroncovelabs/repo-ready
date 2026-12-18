import tempfile
import unittest
from pathlib import Path

from repo_ready.security_md_audit import SECURITY_MD_LOCATIONS, audit_security_policy

COMPLETE_POLICY = """# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 2.1.x   | :white_check_mark: |
| 2.0.x   | :white_check_mark: |
| < 2.0   | :x:                |

## Reporting a Vulnerability

Email security@example.org or use
https://github.com/acme/widget/security/advisories/new.

We will acknowledge your report within 48 hours.
"""


class SecurityPolicyAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, text: str, location: str = "SECURITY.md") -> None:
        path = self.root / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def audit(self, text: str) -> dict:
        self.write(text)
        return audit_security_policy(self.root)


class TestPresence(SecurityPolicyAuditTestCase):
    def test_complete_policy_passes(self) -> None:
        self.write(COMPLETE_POLICY)
        self.assertEqual(
            audit_security_policy(str(self.root)),
            {
                "security_md_present": True,
                "path": "SECURITY.md",
                "has_supported_versions_table": True,
                "supported_versions": ["2.1.x", "2.0.x", "< 2.0"],
                "contacts": ["https://github.com/acme/widget/security/advisories/new", "security@example.org"],
                "has_contact": True,
                "response_slas": ["48 hours"],
                "has_response_sla": True,
                "missing": [],
                "ok": True,
            },
        )

    def test_missing_file_fails_every_check(self) -> None:
        result = audit_security_policy(self.root)
        self.assertFalse(result["security_md_present"])
        self.assertIsNone(result["path"])
        self.assertEqual(result["supported_versions"], [])
        self.assertEqual(result["contacts"], [])
        self.assertEqual(result["response_slas"], [])
        self.assertEqual(result["missing"], ["security_md", "supported_versions_table", "contact", "response_sla"])
        self.assertFalse(result["ok"])

    def test_empty_file_is_present_but_incomplete(self) -> None:
        result = self.audit("")
        self.assertTrue(result["security_md_present"])
        self.assertEqual(result["missing"], ["supported_versions_table", "contact", "response_sla"])

    def test_github_and_docs_locations(self) -> None:
        self.write(COMPLETE_POLICY, "docs/SECURITY.md")
        self.assertEqual(audit_security_policy(self.root)["path"], "docs/SECURITY.md")
        self.write(COMPLETE_POLICY, ".github/SECURITY.md")
        self.assertEqual(audit_security_policy(self.root)["path"], ".github/SECURITY.md")

    def test_root_location_wins(self) -> None:
        self.write("nothing here", ".github/SECURITY.md")
        self.write(COMPLETE_POLICY)
        result = audit_security_policy(self.root)
        self.assertEqual(result["path"], "SECURITY.md")
        self.assertTrue(result["ok"])

    def test_directory_named_security_md_is_ignored(self) -> None:
        (self.root / "SECURITY.md").mkdir()
        self.assertFalse(audit_security_policy(self.root)["security_md_present"])

    def test_locations_constant(self) -> None:
        self.assertEqual(SECURITY_MD_LOCATIONS[0], "SECURITY.md")

    def test_root_must_be_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_security_policy(self.root / "missing")
        self.write("x", "file.txt")
        with self.assertRaises(NotADirectoryError):
            audit_security_policy(self.root / "file.txt")

    def test_is_deterministic(self) -> None:
        self.write(COMPLETE_POLICY)
        self.assertEqual(audit_security_policy(self.root), audit_security_policy(self.root))


class TestSupportedVersionsTable(SecurityPolicyAuditTestCase):
    def test_table_without_outer_pipes_and_alignment(self) -> None:
        result = self.audit("Release Version | Status\n:--- | :---:\n1.x | yes\n0.x | no\n")
        self.assertTrue(result["has_supported_versions_table"])
        self.assertEqual(result["supported_versions"], ["1.x", "0.x"])

    def test_table_ends_at_first_non_table_line(self) -> None:
        text = "| Versions |\n|---|\n| 3.0 |\n\n| 1.0 | not part of the table |\n"
        self.assertEqual(self.audit(text)["supported_versions"], ["3.0"])

    def test_header_only_table_counts_with_no_rows(self) -> None:
        result = self.audit("| Version | Supported |\n|---|---|\n")
        self.assertTrue(result["has_supported_versions_table"])
        self.assertEqual(result["supported_versions"], [])

    def test_empty_first_cells_are_skipped(self) -> None:
        self.assertEqual(self.audit("| Version |\n|---|\n|  |\n| 1.2 |\n")["supported_versions"], ["1.2"])

    def test_table_without_version_header_is_ignored(self) -> None:
        result = self.audit("| Name | Role |\n|---|---|\n| alice | maintainer |\n")
        self.assertFalse(result["has_supported_versions_table"])
        self.assertIn("supported_versions_table", result["missing"])

    def test_header_without_separator_is_not_a_table(self) -> None:
        self.assertFalse(self.audit("| Version | Supported |\n| 1.0 | yes |\n")["has_supported_versions_table"])

    def test_prose_mentioning_versions_is_not_a_table(self) -> None:
        self.assertFalse(self.audit("Only the latest version is supported.\n---\n")["has_supported_versions_table"])

    def test_first_version_table_is_used(self) -> None:
        text = "| Version |\n|---|\n| 2.x |\n\n| Version |\n|---|\n| 9.x |\n"
        self.assertEqual(self.audit(text)["supported_versions"], ["2.x"])

    def test_table_inside_code_fence_is_ignored(self) -> None:
        text = "```markdown\n| Version |\n|---|\n| 1.0 |\n```\n"
        self.assertFalse(self.audit(text)["has_supported_versions_table"])


class TestContact(SecurityPolicyAuditTestCase):
    def test_plain_and_mailto_emails_are_lowercased_and_deduplicated(self) -> None:
        text = "Write to [us](mailto:Security@Example.org) or security@example.org.\nAlso ops@example.co.uk\n"
        self.assertEqual(self.audit(text)["contacts"], ["ops@example.co.uk", "security@example.org"])

    def test_reporting_service_urls(self) -> None:
        text = (
            "Report via <https://hackerone.com/acme>, (https://github.com/acme/x/security/advisories/new).\n"
            "See https://semver.org for versioning.\n"
        )
        self.assertEqual(
            self.audit(text)["contacts"],
            ["https://github.com/acme/x/security/advisories/new", "https://hackerone.com/acme"],
        )

    def test_unrelated_urls_are_not_contacts(self) -> None:
        result = self.audit("Read https://example.org/docs and http://semver.org/.\n")
        self.assertEqual(result["contacts"], [])
        self.assertFalse(result["has_contact"])
        self.assertIn("contact", result["missing"])

    def test_bare_at_sign_is_not_an_email(self) -> None:
        self.assertEqual(self.audit("Ping @maintainer or user@localhost\n")["contacts"], [])

    def test_email_in_code_fence_is_ignored(self) -> None:
        self.assertEqual(self.audit("~~~\nsecurity@example.org\n~~~\n")["contacts"], [])

    def test_unclosed_fence_hides_the_rest(self) -> None:
        self.assertEqual(self.audit("```\nsecurity@example.org\n")["contacts"], [])

    def test_mismatched_fence_marker_does_not_close(self) -> None:
        text = "```\n~~~\nhidden@example.org\n```\nshown@example.org\n"
        self.assertEqual(self.audit(text)["contacts"], ["shown@example.org"])


class TestResponseSla(SecurityPolicyAuditTestCase):
    def test_various_duration_forms(self) -> None:
        text = (
            "We respond within 72 hours.\n"
            "Expect an acknowledgement in 5 business days.\n"
            "Triage takes 1-2 weeks.\n"
            "We aim to reply in 3 to 5 working days, with a 24-hour first response.\n"
        )
        self.assertEqual(
            self.audit(text)["response_slas"],
            ["72 hours", "5 business days", "1-2 weeks", "3 to 5 working days", "24-hour"],
        )

    def test_duration_without_response_wording_is_ignored(self) -> None:
        result = self.audit("Each release is supported for 90 days.\n")
        self.assertEqual(result["response_slas"], [])
        self.assertFalse(result["has_response_sla"])
        self.assertIn("response_sla", result["missing"])

    def test_response_wording_without_number_is_ignored(self) -> None:
        self.assertEqual(self.audit("We will respond as soon as possible.\n")["response_slas"], [])

    def test_case_insensitive(self) -> None:
        self.assertEqual(self.audit("RESPONSE TIME: 2 DAYS\n")["response_slas"], ["2 DAYS"])

    def test_sla_in_code_fence_is_ignored(self) -> None:
        self.assertEqual(self.audit("```\nWe respond within 48 hours.\n```\n")["response_slas"], [])

    def test_partial_policy_reports_only_missing_checks(self) -> None:
        result = self.audit("Contact security@example.org; we respond within 2 days.\n")
        self.assertEqual(result["missing"], ["supported_versions_table"])
        self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
