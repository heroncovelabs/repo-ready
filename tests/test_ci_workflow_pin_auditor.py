import unittest

from repo_ready.ci_workflow_pin_auditor import RULES, SEVERITIES, PinFinding, auditWorkflowPins

SHA = "0123abcd" * 5


def _rules(result: dict) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule, f.severity) for f in result["findings"]]


class TestAuditWorkflowPins(unittest.TestCase):
    def test_sha_pinned_actions_have_no_findings(self) -> None:
        text = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            f"      - uses: actions/checkout@{SHA} # v4.1.1\n"
            f"      - uses: 'pypa/gh-action-pypi-publish@{SHA.upper()}'\n"
        )
        result = auditWorkflowPins(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["summary"],
            {"actions": 2, "pinned": 2, "findings": 0, "error": 0, "warning": 0, "info": 0, "ok": True},
        )

    def test_empty_workflow(self) -> None:
        result = auditWorkflowPins("")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["actions"], 0)
        self.assertTrue(result["summary"]["ok"])

    def test_missing_ref_is_unpinned_action(self) -> None:
        result = auditWorkflowPins("steps:\n  - uses: actions/checkout\n")
        finding = result["findings"][0]
        self.assertEqual((finding.rule, finding.severity, finding.ref), ("unpinned_action", "error", ""))
        self.assertFalse(result["summary"]["ok"])

    def test_floating_refs_by_ownership(self) -> None:
        text = (
            "steps:\n"
            "  - uses: actions/checkout@v4\n"
            "  - uses: actions/setup-python@v5.1\n"
            "  - uses: acme/deploy@main\n"
            "  - uses: acme/release@latest\n"
        )
        self.assertEqual(
            _rules(auditWorkflowPins(text)),
            [
                (4, "floating_tag", "error"),
                (5, "floating_tag", "error"),
                (2, "floating_tag", "warning"),
                (3, "floating_tag", "warning"),
            ],
        )

    def test_exact_tags_are_missing_sha(self) -> None:
        text = "steps:\n  - uses: github/codeql-action/init@v3.25.0\n  - uses: acme/tool@1.2.3-rc1\n"
        result = auditWorkflowPins(text)
        self.assertEqual(_rules(result), [(3, "missing_sha", "warning"), (2, "missing_sha", "info")])
        self.assertTrue(result["summary"]["ok"])
        self.assertFalse(result["findings"][1].third_party)
        self.assertTrue(result["findings"][0].third_party)

    def test_findings_are_sorted_by_severity_then_line(self) -> None:
        text = (
            "steps:\n"
            "  - uses: actions/cache@v4.0.2\n"
            "  - uses: actions/checkout@v4\n"
            "  - uses: acme/a@v1.0.0\n"
            "  - uses: acme/b\n"
            "  - uses: acme/c@dev\n"
        )
        result = auditWorkflowPins(text)
        self.assertEqual(
            _rules(result),
            [
                (5, "unpinned_action", "error"),
                (6, "floating_tag", "error"),
                (3, "floating_tag", "warning"),
                (4, "missing_sha", "warning"),
                (2, "missing_sha", "info"),
            ],
        )
        self.assertEqual(
            result["summary"],
            {"actions": 5, "pinned": 0, "findings": 5, "error": 2, "warning": 2, "info": 1, "ok": False},
        )

    def test_output_is_deterministic(self) -> None:
        text = "steps:\n  - uses: acme/b@v1\n  - uses: acme/a@v1\n  - uses: actions/checkout\n"
        self.assertEqual(auditWorkflowPins(text), auditWorkflowPins(text))

    def test_reusable_workflow_at_job_level(self) -> None:
        text = "jobs:\n  call:\n    uses: acme/shared/.github/workflows/ci.yml@main\n"
        finding = auditWorkflowPins(text)["findings"][0]
        self.assertEqual(finding.action, "acme/shared/.github/workflows/ci.yml@main")
        self.assertEqual((finding.line, finding.rule, finding.ref), (3, "floating_tag", "main"))

    def test_skips_local_docker_and_expression_references(self) -> None:
        text = (
            "steps:\n"
            "  - uses: ./.github/actions/setup\n"
            "  - uses: ../shared/action\n"
            "  - uses: docker://alpine:3.19\n"
            "  - uses: ${{ matrix.action }}\n"
            "  - uses:\n"
            "  - name: uses: acme/fake@main\n"
            "# uses: acme/commented@main\n"
        )
        result = auditWorkflowPins(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["actions"], 0)

    def test_quotes_and_comments_are_stripped(self) -> None:
        text = 'steps:\n  - uses: "acme/tool@v2" # pinned later\n  - uses: acme/other@v2.0.1 # TODO\n'
        findings = auditWorkflowPins(text)["findings"]
        self.assertEqual([(f.action, f.ref) for f in findings], [("acme/tool@v2", "v2"), ("acme/other@v2.0.1", "v2.0.1")])

    def test_short_sha_is_not_a_pin(self) -> None:
        finding = auditWorkflowPins(f"steps:\n  - uses: acme/tool@{SHA[:7]}\n")["findings"][0]
        self.assertEqual(finding.rule, "missing_sha")

    def test_owner_match_is_case_insensitive(self) -> None:
        finding = auditWorkflowPins("steps:\n  - uses: Actions/checkout@v4\n")["findings"][0]
        self.assertFalse(finding.third_party)
        self.assertEqual(finding.severity, "warning")

    def test_finding_to_dict_and_message(self) -> None:
        finding = auditWorkflowPins("steps:\n  - uses: acme/tool@main\n")["findings"][0]
        self.assertIsInstance(finding, PinFinding)
        self.assertEqual(
            finding.to_dict(),
            {
                "line": 2,
                "action": "acme/tool@main",
                "ref": "main",
                "rule": "floating_tag",
                "severity": "error",
                "third_party": True,
                "message": "third-party action acme/tool@main uses the floating ref 'main'",
            },
        )

    def test_crlf_line_endings(self) -> None:
        result = auditWorkflowPins("steps:\r\n  - uses: acme/tool@v1\r\n")
        self.assertEqual(_rules(result), [(2, "floating_tag", "error")])

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            auditWorkflowPins(None)  # type: ignore[arg-type]

    def test_public_constants(self) -> None:
        self.assertEqual(RULES, ("unpinned_action", "floating_tag", "missing_sha"))
        self.assertEqual(SEVERITIES, ("error", "warning", "info"))


if __name__ == "__main__":
    unittest.main()
