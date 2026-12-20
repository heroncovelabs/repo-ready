import unittest

from repo_ready.workflow_secret_exposure_scanner import (
    RULES,
    SEVERITIES,
    SecretExposureFinding,
    scanWorkflowSecretExposure,
)

# Credential-shaped values are assembled from parts so no literal appears in source.
GITHUB_TOKEN = "ghp" + "_" + "Ab1" * 12
AWS_KEY = "AKIA" + "ABCD" * 4


def _rules(findings: list[SecretExposureFinding]) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule, f.secret) for f in findings]


class TestScanWorkflowSecretExposure(unittest.TestCase):
    def test_clean_workflow_has_no_findings(self) -> None:
        text = (
            "on: push\n"
            "jobs:\n"
            "  build:\n"
            "    runs-on: ubuntu-latest\n"
            "    env:\n"
            "      API_TOKEN: ${{ secrets.API_TOKEN }}\n"
            "    steps:\n"
            "      - run: ./deploy.sh --token \"$API_TOKEN\"\n"
        )
        self.assertEqual(scanWorkflowSecretExposure(text), [])

    def test_empty_text(self) -> None:
        self.assertEqual(scanWorkflowSecretExposure(""), [])

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            scanWorkflowSecretExposure(None)  # type: ignore[arg-type]

    def test_known_token_in_block_run_is_masked(self) -> None:
        text = (
            "on: push\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - run: |\n"
            "          echo start\n"
            f"          curl -H \"Authorization: token {GITHUB_TOKEN}\" https://api.github.com\n"
        )
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(_rules(findings), [(7, "plaintext_token", "ghp_****")])
        finding = findings[0]
        self.assertEqual(finding.severity, "error")
        self.assertNotIn(GITHUB_TOKEN, finding.evidence)
        self.assertNotIn(GITHUB_TOKEN, repr(finding))
        self.assertEqual(finding.evidence, 'curl -H "Authorization: token ghp_****" https://api.github.com')

    def test_unquoted_assignment_and_flag(self) -> None:
        text = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - run: export DB_PASSWORD=hunter2\n"
            "      - run: login --token hunter22 --user bob\n"
            f"      - run: aws configure set aws_access_key_id {AWS_KEY}\n"
        )
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(
            _rules(findings),
            [(4, "plaintext_token", "****"), (5, "plaintext_token", "****"), (6, "plaintext_token", "AKIA****")],
        )
        self.assertEqual(findings[0].evidence, "export DB_PASSWORD=****")
        self.assertEqual(findings[1].evidence, "login --token **** --user bob")
        self.assertNotIn(AWS_KEY, findings[2].evidence)

    def test_quoted_or_variable_values_are_not_plaintext(self) -> None:
        text = (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - run: |\n"
            "          export TOKEN=$OTHER_TOKEN\n"
            "          export PASSWORD=\"$(cat pw.txt)\"\n"
            "          export SECRET='hunter2'\n"
            "          export TOKEN=abc\n"
        )
        self.assertEqual(scanWorkflowSecretExposure(text), [])

    def test_echo_of_secret_env_var(self) -> None:
        text = (
            "on: push\n"
            "env:\n"
            "  DEPLOY_KEY: ${{ secrets.DEPLOY_KEY }}\n"
            "  REGION: us-east-1\n"
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - run: |\n"
            "          echo \"key is $DEPLOY_KEY\"\n"
            "          printf '%s\\n' ${DEPLOY_KEY}\n"
            "          echo $REGION\n"
        )
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(_rules(findings), [(9, "echo_secret", "DEPLOY_KEY"), (10, "echo_secret", "DEPLOY_KEY")])
        self.assertEqual(findings[0].message, "run script prints DEPLOY_KEY to the job log")

    def test_echo_of_secret_expression_also_flags_secret_in_run(self) -> None:
        text = "steps:\n  - run: echo ${{ secrets.NPM_TOKEN }}\n"
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(
            [(f.line, f.rule, f.severity, f.secret) for f in findings],
            [(2, "echo_secret", "error", "secrets.NPM_TOKEN"), (2, "secret_in_run", "warning", "secrets.NPM_TOKEN")],
        )

    def test_piped_or_redirected_echo_is_not_logged(self) -> None:
        text = (
            "env:\n"
            "  TOKEN: ${{ secrets.TOKEN }}\n"
            "steps:\n"
            "  - run: |\n"
            "      echo \"$TOKEN\" | docker login --password-stdin\n"
            "      echo \"$TOKEN\" > token.txt\n"
            "      echo \"$TOKEN\" >&2\n"
            "      echo \"$TOKEN\" || true\n"
        )
        self.assertEqual(_rules(scanWorkflowSecretExposure(text)), [(7, "echo_secret", "TOKEN"), (8, "echo_secret", "TOKEN")])

    def test_secret_expression_directly_in_run(self) -> None:
        text = "steps:\n  - run: ./publish --key ${{ secrets.KEY }}\n"
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(_rules(findings), [(2, "secret_in_run", "secrets.KEY")])
        self.assertEqual(findings[0].evidence, "./publish --key ${{ secrets.KEY }}")

    def test_pull_request_target_secrets(self) -> None:
        text = (
            "on:\n"
            "  pull_request_target:\n"
            "    types: [opened]\n"
            "jobs:\n"
            "  test:\n"
            "    uses: ./.github/workflows/test.yml\n"
            "    secrets: inherit\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: some/action@v1\n"
            "        with:\n"
            "          token: ${{ secrets.BOT_TOKEN }}\n"
        )
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(
            _rules(findings),
            [(7, "pull_request_target_secret", "secrets: inherit"), (12, "pull_request_target_secret", "secrets.BOT_TOKEN")],
        )
        self.assertTrue(all(f.severity == "error" for f in findings))

    def test_pull_request_target_inline_trigger_forms(self) -> None:
        for trigger in ("on: pull_request_target", "on: [push, pull_request_target]", '"on": pull_request_target'):
            with self.subTest(trigger=trigger):
                text = f"{trigger}\nenv:\n  T: ${{{{ secrets.T }}}}\n"
                self.assertEqual(_rules(scanWorkflowSecretExposure(text)), [(3, "pull_request_target_secret", "secrets.T")])

    def test_pull_request_without_target_or_in_comment_is_ignored(self) -> None:
        text = (
            "on:\n"
            "  pull_request:  # not pull_request_target\n"
            "  # pull_request_target:\n"
            "env:\n"
            "  T: ${{ secrets.T }}\n"
            "# job named pull_request_target below\n"
        )
        self.assertEqual(scanWorkflowSecretExposure(text), [])

    def test_comment_lines_in_run_are_ignored(self) -> None:
        text = (
            "steps:\n"
            "  - run: |\n"
            "      # echo ${{ secrets.T }}\n"
            "      # export TOKEN=hunter2\n"
            "      true\n"
        )
        self.assertEqual(scanWorkflowSecretExposure(text), [])

    def test_block_scalar_ends_at_dedent(self) -> None:
        text = (
            "steps:\n"
            "  - run: >-\n"
            "      echo ok\n"
            "\n"
            "      ./build\n"
            "    name: export TOKEN=hunter2\n"
            "  - name: next\n"
            "    run: export TOKEN=hunter2\n"
        )
        self.assertEqual(_rules(scanWorkflowSecretExposure(text)), [(8, "plaintext_token", "****")])

    def test_findings_sorted_and_deduplicated(self) -> None:
        text = (
            "on: pull_request_target\n"
            "env:\n"
            "  T: ${{ secrets.T }}\n"
            "steps:\n"
            "  - run: echo ${{ secrets.T }} $T $T\n"
            "  - run: export PASSWORD=hunter2\n"
        )
        findings = scanWorkflowSecretExposure(text)
        self.assertEqual(
            [(f.severity, f.line, f.rule, f.secret) for f in findings],
            [
                ("error", 3, "pull_request_target_secret", "secrets.T"),
                ("error", 5, "echo_secret", "T"),
                ("error", 5, "echo_secret", "secrets.T"),
                ("error", 5, "pull_request_target_secret", "secrets.T"),
                ("error", 6, "plaintext_token", "****"),
                ("warning", 5, "secret_in_run", "secrets.T"),
            ],
        )
        self.assertEqual(findings, scanWorkflowSecretExposure(text))

    def test_constants_and_to_dict(self) -> None:
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertEqual(RULES, ("plaintext_token", "echo_secret", "pull_request_target_secret", "secret_in_run"))
        finding = scanWorkflowSecretExposure("steps:\n  - run: echo ${{ secrets.X }}\n")[0]
        self.assertEqual(
            finding.to_dict(),
            {
                "line": 2,
                "rule": "echo_secret",
                "severity": "error",
                "secret": "secrets.X",
                "evidence": "echo ${{ secrets.X }}",
                "message": "run script prints secrets.X to the job log",
            },
        )


if __name__ == "__main__":
    unittest.main()
