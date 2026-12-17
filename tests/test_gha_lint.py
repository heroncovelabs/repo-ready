import tempfile
import unittest
from pathlib import Path

from repo_ready.gha_lint import Finding, lint_workflow_text, lint_workflows_dir

SHA = "b4ffde65f46336ab88eb53be808477a3936bae11"

CLEAN = f"""\
name: ci  # comment
on:
  push:
  pull_request:
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@{SHA}
      - uses: "actions/setup-python@{SHA}"  # v5
        with:
          python-version: "3.12"
      - uses: ./.github/actions/local
      - uses: docker://alpine@sha256:{"a" * 64}
      - run: |
          echo "uses: foo/bar@main"
          echo ${{{{ github.head_ref }}}}
  call:
    uses: org/repo/.github/workflows/reuse.yml@{SHA}
"""


def rules(findings: list[Finding]) -> list[tuple[int, str]]:
    return [(f.line, f.rule_id) for f in findings]


class TestLintWorkflowText(unittest.TestCase):
    def test_clean_pinned_workflow_has_no_findings(self) -> None:
        self.assertEqual(lint_workflow_text("ci.yml", CLEAN), [])

    def test_unpinned_actions_are_flagged(self) -> None:
        text = (
            "permissions: {}\n"
            "on: push\n"
            "jobs:\n"
            "  build:\n"
            "    timeout-minutes: 5\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "      - uses: owner/tool@main\n"
            "      - name: x\n"
            "        uses: 'owner/other@master'\n"
            "      - uses: owner/noref\n"
            "      - uses: docker://alpine:3.18\n"
            f"      - uses: owner/short@{SHA[:7]}\n"
            "  call:\n"
            "    uses: org/repo/.github/workflows/w.yml@v1\n"
        )
        findings = lint_workflow_text("w.yml", text)
        self.assertEqual(
            rules(findings),
            [(n, "unpinned-action") for n in (7, 8, 10, 11, 12, 13, 15)],
        )
        self.assertIn("'v4'", findings[0].message)
        self.assertIn("'actions/checkout'", findings[0].message)
        self.assertIn("no ref", findings[3].message)
        self.assertIn("sha256", findings[4].message)

    def test_missing_permissions_is_flagged_at_line_one(self) -> None:
        text = CLEAN.replace("permissions:\n  contents: read\n", "")
        self.assertEqual(
            lint_workflow_text("ci.yml", text),
            [
                Finding(
                    "ci.yml",
                    1,
                    "missing-permissions",
                    "workflow has no top-level permissions block",
                )
            ],
        )

    def test_job_level_permissions_do_not_count(self) -> None:
        text = (
            "on: push\n"
            "jobs:\n"
            "  a:\n"
            "    permissions:\n"
            "      contents: read\n"
            "    timeout-minutes: 1\n"
        )
        self.assertEqual(
            rules(lint_workflow_text("w.yml", text)), [(1, "missing-permissions")]
        )

    def test_missing_timeout_is_flagged_per_job(self) -> None:
        text = (
            "permissions: read-all\n"
            "on: push\n"
            "jobs:\n"
            "  lint:\n"
            "    runs-on: ubuntu-latest\n"
            "    steps:\n"
            "      - run: echo\n"
            "        timeout-minutes: 3\n"
            "  test:\n"
            "    timeout-minutes: 5\n"
            "  'build':\n"
            "    runs-on: ubuntu-latest\n"
        )
        findings = lint_workflow_text("w.yml", text)
        self.assertEqual(
            rules(findings), [(4, "missing-timeout"), (11, "missing-timeout")]
        )
        self.assertEqual(findings[0].message, "job 'lint' has no timeout-minutes")
        self.assertEqual(findings[1].message, "job 'build' has no timeout-minutes")

    def test_pull_request_target_checking_out_head_is_flagged(self) -> None:
        for trigger in (
            "on: pull_request_target\n",
            "on: [push, pull_request_target]\n",
            "on:\n  - pull_request_target\n",
            '"on":\n  pull_request_target:\n    types: [opened]\n',
        ):
            with self.subTest(trigger=trigger):
                offset = trigger.count("\n")
                text = (
                    trigger
                    + "permissions:\n"
                    "  contents: read\n"
                    "jobs:\n"
                    "  t:\n"
                    "    timeout-minutes: 5\n"
                    "    steps:\n"
                    f"      - uses: actions/checkout@{SHA}\n"
                    "        with:\n"
                    "          ref: ${{ github.event.pull_request.head.sha }}\n"
                    "      - run: |\n"
                    '          echo "${{ github.head_ref }}"\n'
                    "      # ${{ github.head_ref }} in a comment is ignored\n"
                )
                findings = lint_workflow_text("w.yml", text)
                self.assertEqual(
                    rules(findings),
                    [
                        (offset + 9, "pull-request-target"),
                        (offset + 11, "pull-request-target"),
                    ],
                )
                self.assertIn("github.event.pull_request.head.sha", findings[0].message)
                self.assertIn("github.head_ref", findings[1].message)

    def test_pull_request_target_without_head_reference_is_clean(self) -> None:
        text = CLEAN.replace("  push:\n", "  pull_request_target:\n").replace(
            "          echo ${{ github.head_ref }}\n", ""
        )
        self.assertEqual(lint_workflow_text("ci.yml", text), [])

    def test_head_reference_without_pull_request_target_is_clean(self) -> None:
        self.assertNotIn("pull_request_target", CLEAN)
        self.assertIn("github.head_ref", CLEAN)
        self.assertEqual(lint_workflow_text("ci.yml", CLEAN), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        text = (
            "on: pull_request_target\n"
            "jobs:\n"
            "  b:\n"
            "    steps:\n"
            "      - uses: actions/checkout@v4\n"
            "        with: {ref: '${{ github.head_ref }}'}\n"
        )
        first = lint_workflow_text("w.yml", text)
        self.assertEqual(first, lint_workflow_text("w.yml", text))
        self.assertEqual(
            rules(first),
            [
                (1, "missing-permissions"),
                (3, "missing-timeout"),
                (5, "unpinned-action"),
                (6, "pull-request-target"),
            ],
        )
        self.assertEqual(
            first[0].to_dict(),
            {
                "file": "w.yml",
                "line": 1,
                "rule_id": "missing-permissions",
                "message": "workflow has no top-level permissions block",
            },
        )


class TestLintWorkflowsDir(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_missing_directory_yields_no_findings(self) -> None:
        self.assertEqual(lint_workflows_dir(self.root), [])

    def test_lints_yml_and_yaml_files_sorted_by_path(self) -> None:
        bad = "on: push\njobs:\n  a:\n    timeout-minutes: 1\n"
        self.write(".github/workflows/z.yaml", bad)
        self.write(".github/workflows/a.yml", bad)
        self.write(".github/workflows/clean.yml", CLEAN)
        self.write(".github/workflows/notes.txt", bad)
        findings = lint_workflows_dir(str(self.root))
        self.assertEqual(
            [(f.file, f.line, f.rule_id) for f in findings],
            [
                (".github/workflows/a.yml", 1, "missing-permissions"),
                (".github/workflows/z.yaml", 1, "missing-permissions"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
