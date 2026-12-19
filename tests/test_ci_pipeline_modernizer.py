import json
import unittest

from repo_ready.ci_pipeline_modernizer import (
    CURRENT_MAJORS,
    WorkflowAuditFinding,
    audit_github_workflow,
    summarize_ci_modernization,
)

SHA = "0123456789abcdef" * 2 + "01234567"

CLEAN = f"""\
name: CI
on: [push]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - uses: actions/setup-node@v4
      - uses: actions/upload-artifact@v4
      - uses: codecov/codecov-action@{SHA} # v4.0.0
      - run: pytest -q
"""


def rules(findings: list[WorkflowAuditFinding]) -> list[tuple[int, str]]:
    return [(f.line, f.rule) for f in findings]


def workflow(steps: str, *, permissions: str = "permissions:\n  contents: read\n") -> str:
    return (
        "on: push\n"
        + permissions
        + "jobs:\n  build:\n    runs-on: ubuntu-latest\n    timeout-minutes: 10\n    steps:\n"
        + steps
    )


class TestCleanWorkflow(unittest.TestCase):
    def test_modern_workflow_has_no_findings(self) -> None:
        self.assertEqual(audit_github_workflow("ci.yml", CLEAN), [])

    def test_empty_text_has_no_findings(self) -> None:
        self.assertEqual(audit_github_workflow("empty.yml", ""), [])


class TestDeprecatedActions(unittest.TestCase):
    def test_each_listed_deprecated_major_is_flagged(self) -> None:
        cases = [
            ("actions/checkout@v2", "v4"),
            ("actions/checkout@v3", "v4"),
            ("actions/setup-node@v2", "v4"),
            ("actions/setup-node@v3", "v4"),
            ("actions/setup-python@v3", "v5"),
            ("actions/setup-python@v4", "v5"),
            ("actions/upload-artifact@v2", "v4"),
            ("actions/upload-artifact@v3", "v4"),
        ]
        for reference, target in cases:
            with self.subTest(reference=reference):
                text = workflow(f"      - uses: {reference}\n")
                findings = audit_github_workflow("ci.yml", text)
                self.assertEqual(rules(findings), [(9, "deprecated-action")])
                finding = findings[0]
                self.assertEqual(finding.severity, "error")
                self.assertIn(reference, finding.message)
                self.assertTrue(finding.suggestion.endswith("@" + target))

    def test_current_and_newer_majors_pass(self) -> None:
        steps = (
            "      - uses: actions/checkout@v4\n"
            "      - uses: actions/checkout@v5\n"
            "      - uses: actions/setup-python@v5.1.0\n"
            "      - uses: actions/upload-artifact@v4.3.1\n"
        )
        self.assertEqual(audit_github_workflow("ci.yml", workflow(steps)), [])

    def test_full_version_tag_and_quotes(self) -> None:
        steps = "      - uses: 'actions/checkout@v3.5.2'\n      - name: x\n        uses: \"actions/setup-node@v3\"\n"
        findings = audit_github_workflow("ci.yml", workflow(steps))
        self.assertEqual(rules(findings), [(9, "deprecated-action"), (11, "deprecated-action")])

    def test_untracked_first_party_and_sha_refs_are_ignored(self) -> None:
        steps = (
            "      - uses: actions/cache@v2\n"
            f"      - uses: actions/checkout@{SHA}\n"
            "      - uses: github/codeql-action/init@v2\n"
        )
        self.assertEqual(audit_github_workflow("ci.yml", workflow(steps)), [])

    def test_commented_out_uses_is_ignored(self) -> None:
        steps = "      # - uses: actions/checkout@v2\n      - run: echo hi # uses: actions/checkout@v2\n"
        self.assertEqual(audit_github_workflow("ci.yml", workflow(steps)), [])

    def test_current_majors_table(self) -> None:
        self.assertEqual(CURRENT_MAJORS["actions/setup-python"], 5)
        self.assertEqual(CURRENT_MAJORS["actions/checkout"], 4)


class TestUnpinnedActions(unittest.TestCase):
    def test_third_party_tag_and_branch_are_flagged(self) -> None:
        steps = "      - uses: docker/build-push-action@v5\n      - uses: some-org/action@main\n"
        findings = audit_github_workflow("ci.yml", workflow(steps))
        self.assertEqual(rules(findings), [(9, "unpinned-action"), (10, "unpinned-action")])
        self.assertEqual({f.severity for f in findings}, {"warning"})
        self.assertIn("docker/build-push-action@v5", findings[0].message)

    def test_third_party_without_ref_is_flagged(self) -> None:
        findings = audit_github_workflow("ci.yml", workflow("      - uses: some-org/action\n"))
        self.assertEqual(rules(findings), [(9, "unpinned-action")])

    def test_short_or_uppercase_sha_is_not_a_pin(self) -> None:
        steps = f"      - uses: org/a@{SHA[:7]}\n      - uses: org/b@{SHA.upper()}\n"
        findings = audit_github_workflow("ci.yml", workflow(steps))
        self.assertEqual(rules(findings), [(9, "unpinned-action"), (10, "unpinned-action")])

    def test_pinned_local_docker_and_expression_refs_pass(self) -> None:
        steps = (
            f"      - uses: org/action/sub/path@{SHA}\n"
            "      - uses: ./.github/actions/setup\n"
            "      - uses: docker://alpine:3.20\n"
            "      - uses: ${{ matrix.action }}\n"
        )
        self.assertEqual(audit_github_workflow("ci.yml", workflow(steps)), [])


class TestTimeouts(unittest.TestCase):
    def test_each_job_without_timeout_is_flagged(self) -> None:
        text = (
            "permissions: read-all\n"
            "jobs:\n"
            "  lint:\n"
            "    runs-on: ubuntu-latest\n"
            "    steps:\n"
            "      - run: ruff .\n"
            "  test:\n"
            "    runs-on: ubuntu-latest\n"
            "    timeout-minutes: 20\n"
            "    steps:\n"
            "      - run: pytest\n"
            "  docs:\n"
            "    runs-on: ubuntu-latest\n"
            "    strategy:\n"
            "      timeout-minutes: 5\n"
        )
        findings = audit_github_workflow("ci.yml", text)
        self.assertEqual(rules(findings), [(3, "missing-timeout"), (12, "missing-timeout")])
        self.assertIn("'lint'", findings[0].message)
        self.assertIn("'docs'", findings[1].message)

    def test_step_level_timeout_does_not_count_for_the_job(self) -> None:
        steps = "      - run: make\n        timeout-minutes: 5\n"
        text = (
            "permissions: {}\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n" + steps
        )
        self.assertEqual(rules(audit_github_workflow("ci.yml", text)), [(3, "missing-timeout")])

    def test_reusable_workflow_jobs_are_skipped(self) -> None:
        text = "permissions: {}\njobs:\n  call:\n    uses: org/repo/.github/workflows/x.yml@" + SHA + "\n"
        self.assertEqual(audit_github_workflow("ci.yml", text), [])

    def test_four_space_indentation_and_blank_lines(self) -> None:
        text = (
            "permissions:\n    contents: read\n\njobs:\n\n    a:\n\n        runs-on: x\n"
            "        timeout-minutes: 3\n    b:\n        runs-on: x\n"
        )
        self.assertEqual(rules(audit_github_workflow("ci.yml", text)), [(10, "missing-timeout")])


class TestPermissions(unittest.TestCase):
    def test_missing_workflow_permissions_is_flagged_once(self) -> None:
        findings = audit_github_workflow("ci.yml", workflow("      - run: x\n", permissions=""))
        self.assertEqual(rules(findings), [(1, "missing-permissions")])
        self.assertEqual(findings[0].severity, "warning")
        self.assertIn("GITHUB_TOKEN", findings[0].message)

    def test_job_level_permissions_on_every_job_suffice(self) -> None:
        text = (
            "jobs:\n"
            "  a:\n    permissions:\n      contents: read\n    timeout-minutes: 5\n"
            "  b:\n    permissions: read-all\n    timeout-minutes: 5\n"
        )
        self.assertEqual(audit_github_workflow("ci.yml", text), [])

    def test_write_all_at_workflow_and_job_level(self) -> None:
        text = (
            "permissions: write-all\n"
            "jobs:\n"
            "  release:\n"
            "    permissions: 'write-all'\n"
            "    timeout-minutes: 5\n"
        )
        findings = audit_github_workflow("release.yml", text)
        self.assertEqual(rules(findings), [(1, "broad-permissions"), (4, "broad-permissions")])
        self.assertEqual({f.severity for f in findings}, {"error"})

    def test_nested_permissions_key_is_not_workflow_level(self) -> None:
        text = "on:\n  workflow_dispatch:\n    permissions: write-all\njobs:\n  a:\n    timeout-minutes: 1\n"
        self.assertEqual(rules(audit_github_workflow("ci.yml", text)), [(1, "missing-permissions")])


class TestFindingsOrder(unittest.TestCase):
    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = (
            "jobs:\n"
            "  build:\n"
            "    permissions: write-all\n"
            "    steps:\n"
            "      - uses: actions/checkout@v2\n"
            "      - uses: org/tool@v1\n"
        )
        findings = audit_github_workflow("ci.yml", text)
        self.assertEqual(
            rules(findings),
            [
                (2, "missing-timeout"),
                (3, "broad-permissions"),
                (5, "deprecated-action"),
                (6, "unpinned-action"),
            ],
        )
        self.assertTrue(all(f.workflow == "ci.yml" for f in findings))

    def test_audit_is_deterministic(self) -> None:
        text = workflow("      - uses: actions/checkout@v3\n      - uses: org/x@v1\n", permissions="")
        self.assertEqual(audit_github_workflow("a", text), audit_github_workflow("a", text))


class TestSummary(unittest.TestCase):
    def test_empty_summary_is_ok(self) -> None:
        self.assertEqual(
            summarize_ci_modernization([]),
            {
                "total": 0,
                "by_severity": {"error": 0, "warning": 0},
                "by_rule": {},
                "by_workflow": {},
                "workflows": [],
                "findings": [],
                "ok": True,
            },
        )

    def test_summary_aggregates_across_workflows(self) -> None:
        release = audit_github_workflow(
            "release.yml", workflow("      - uses: actions/checkout@v3\n", permissions="")
        )
        ci = audit_github_workflow("ci.yml", workflow("      - uses: org/tool@v2\n"))
        summary = summarize_ci_modernization(release + ci)
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["by_severity"], {"error": 1, "warning": 2})
        self.assertEqual(
            summary["by_rule"],
            {"deprecated-action": 1, "missing-permissions": 1, "unpinned-action": 1},
        )
        self.assertEqual(summary["by_workflow"], {"ci.yml": 1, "release.yml": 2})
        self.assertEqual(summary["workflows"], ["ci.yml", "release.yml"])
        self.assertEqual(
            [(f["workflow"], f["rule"]) for f in summary["findings"]],
            [
                ("ci.yml", "unpinned-action"),
                ("release.yml", "missing-permissions"),
                ("release.yml", "deprecated-action"),
            ],
        )
        self.assertFalse(summary["ok"])
        self.assertEqual(summary, summarize_ci_modernization(list(reversed(release + ci))))
        json.dumps(summary)

    def test_warnings_only_summary_is_ok(self) -> None:
        findings = audit_github_workflow("ci.yml", workflow("      - uses: org/tool@v2\n"))
        self.assertTrue(summarize_ci_modernization(findings)["ok"])


if __name__ == "__main__":
    unittest.main()
