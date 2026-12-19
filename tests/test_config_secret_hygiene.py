import unittest

from repo_ready.config_secret_hygiene import REDACTED, HygieneFinding, redact_snippet, scan_config_hygiene

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-5678-" + "abcdEFGH" * 2
PASSWORD = "hunter2"
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"

SAFE_GITIGNORE = ".env\n*.pem\n*.key\n"


def scan(files: dict[str, str]) -> list[HygieneFinding]:
    return scan_config_hygiene({".gitignore": SAFE_GITIGNORE, **files})


def rules(findings: list[HygieneFinding]) -> list[str]:
    return [finding.rule for finding in findings]


class TestRedactSnippet(unittest.TestCase):
    def test_redacts_secret_named_assignment_values(self) -> None:
        self.assertEqual(redact_snippet(f"DB_PASSWORD={PASSWORD}"), f"DB_PASSWORD={REDACTED}")
        self.assertEqual(redact_snippet(f"api_key: '{PASSWORD}'"), f"api_key: '{REDACTED}'")
        self.assertEqual(redact_snippet(f'  "clientSecret": "{PASSWORD}",  '), f'"clientSecret": "{REDACTED}",')

    def test_redacts_token_shapes_anywhere(self) -> None:
        line = f"aws = {AWS_KEY} gh {GITHUB_TOKEN} slack {SLACK_TOKEN}"
        self.assertEqual(redact_snippet(line), f"aws = {REDACTED} gh {REDACTED} slack {REDACTED}")

    def test_redacts_url_password_but_keeps_user_and_host(self) -> None:
        redacted = redact_snippet(f"DATABASE_URL=postgres://app:{PASSWORD}@db:5432/app")
        self.assertEqual(redacted, f"DATABASE_URL=postgres://app:{REDACTED}@db:5432/app")

    def test_redacts_every_secret_on_a_line(self) -> None:
        redacted = redact_snippet(f"token={PASSWORD} secret={PASSWORD}xyz")
        self.assertNotIn(PASSWORD, redacted)
        self.assertEqual(redacted.count(REDACTED), 2)

    def test_leaves_non_secret_lines_unchanged(self) -> None:
        self.assertEqual(redact_snippet("  PORT=8080  "), "PORT=8080")
        self.assertEqual(redact_snippet(""), "")

    def test_empty_secret_value_is_not_marked(self) -> None:
        self.assertEqual(redact_snippet('PASSWORD=""'), 'PASSWORD=""')


class TestSecretDetection(unittest.TestCase):
    def test_token_shapes_are_reported_with_specific_rules(self) -> None:
        findings = scan({"config.yaml": f"aws: {AWS_KEY}\ngh: {GITHUB_TOKEN}\nslack: {SLACK_TOKEN}\n"})
        self.assertEqual(rules(findings), ["aws-access-key-id", "github-token", "slack-token"])
        self.assertEqual([finding.line for finding in findings], [1, 2, 3])
        self.assertTrue(all(finding.severity == "high" for finding in findings))

    def test_secret_named_key_with_real_value(self) -> None:
        findings = scan({".env.example": f"PORT=8080\nexport API_TOKEN={PASSWORD}\n"})
        self.assertEqual(findings, [
            HygieneFinding(
                ".env.example", 2, "hardcoded-secret", "high",
                "secret-named key 'API_TOKEN' has a hardcoded value", f"export API_TOKEN={REDACTED}",
            )
        ])

    def test_placeholders_are_not_reported(self) -> None:
        text = "\n".join([
            "SECRET_KEY=",
            "API_KEY=changeme",
            "DB_PASSWORD=<db-password>",
            "AUTH_TOKEN=${AUTH_TOKEN}",
            "GITHUB_TOKEN=$GITHUB_TOKEN",
            "SESSION_SECRET=xxxxxxxx",
            "TOKEN_TTL=3600",
            "password: '{{ vault_password }}'",
            'client_secret = "your-client-secret"',
            "USE_TOKEN=false",
        ])
        self.assertEqual(scan({".env.sample": text}), [])

    def test_specific_token_suppresses_generic_duplicate(self) -> None:
        findings = scan({"settings.json": f'{{"aws_access_key": "{AWS_KEY}"}}'})
        self.assertEqual(rules(findings), ["aws-access-key-id"])

    def test_url_credentials(self) -> None:
        findings = scan({"app.ini": f"url = mysql://root:{PASSWORD}@localhost/db\nother = https://example.org/path\n"})
        self.assertEqual(rules(findings), ["url-credentials"])
        self.assertEqual(findings[0].snippet, f"url = mysql://root:{REDACTED}@localhost/db")

    def test_url_with_placeholder_password_is_ignored(self) -> None:
        self.assertEqual(scan({"app.ini": "url = postgres://user:${DB_PASSWORD}@db/app\n"}), [])

    def test_private_key_block(self) -> None:
        findings = scan({"deploy.conf": f"{PRIVATE_KEY_HEADER}\nMIIEowIBAAKCAQEA\n"})
        self.assertEqual(rules(findings), ["private-key-block"])
        self.assertEqual(findings[0].line, 1)

    def test_secrets_in_comment_lines_are_still_reported(self) -> None:
        findings = scan({"config.toml": f"# old key: {AWS_KEY}\n"})
        self.assertEqual(rules(findings), ["aws-access-key-id"])

    def test_no_raw_secret_in_any_report_field(self) -> None:
        text = f"PASSWORD={PASSWORD}\nAWS={AWS_KEY}\nDSN=redis://u:{PASSWORD}@r\nDEBUG=1 # token={PASSWORD}\n"
        findings = scan({".env": text})
        self.assertTrue(findings)
        for finding in findings:
            for value in (finding.path, finding.message, finding.snippet):
                for secret in (PASSWORD, AWS_KEY):
                    self.assertNotIn(secret, value)


class TestPermissiveFlags(unittest.TestCase):
    def test_wildcard_cors_variants(self) -> None:
        lines = [
            "CORS_ORIGINS=*",
            'allow_origins = ["*"]',
            "Access-Control-Allow-Origin: *",
            '"allowedOrigins": ["*"],',
            "CORS_ALLOW_ALL_ORIGINS = True",
            "CORS_ORIGIN_ALLOW_ALL: yes",
        ]
        findings = scan({"server.yml": "\n".join(lines)})
        self.assertEqual(rules(findings), ["permissive-cors"] * len(lines))
        self.assertTrue(all(finding.severity == "medium" for finding in findings))

    def test_specific_cors_origins_are_fine(self) -> None:
        text = "CORS_ORIGINS=https://app.example.com\nallowed_origins: '*.example.com'\nCORS_ALLOW_ALL_ORIGINS=false\n"
        self.assertEqual(scan({"server.yml": text}), [])

    def test_debug_enabled_variants(self) -> None:
        lines = ["DEBUG=true", "APP_DEBUG=1", '"debug": true,', "debug: on", "DEBUG = True  # dev only"]
        findings = scan({"settings.py": "\n".join(lines)})
        self.assertEqual(rules(findings), ["debug-enabled"] * len(lines))

    def test_debug_disabled_or_unrelated_keys_are_fine(self) -> None:
        text = "DEBUG=false\nDEBUG=0\nDEBUG_LEVEL=10\ndebugger: true\nlog_level: debug\n"
        self.assertEqual(scan({".env.example": text}), [])

    def test_commented_flags_are_ignored(self) -> None:
        text = "# DEBUG=true\n; cors_origins = *\n// \"debug\": true\n"
        self.assertEqual(scan({"app.conf": text}), [])


class TestGitignore(unittest.TestCase):
    def test_missing_gitignore(self) -> None:
        self.assertEqual(scan_config_hygiene({}), [
            HygieneFinding(".gitignore", 0, "gitignore-missing", "medium", "no root .gitignore protects secrets")
        ])

    def test_complete_gitignore_has_no_findings(self) -> None:
        self.assertEqual(scan_config_hygiene({".gitignore": SAFE_GITIGNORE}), [])

    def test_wildcards_anchors_and_globstar_count(self) -> None:
        text = "# secrets\n/.env*\n**/*.pem\n*.key/\n!.env.example\n"
        self.assertEqual(scan_config_hygiene({".gitignore": text}), [])

    def test_missing_protections_are_listed_individually(self) -> None:
        findings = scan_config_hygiene({".gitignore": "node_modules/\n*.pem\n"})
        self.assertEqual(rules(findings), ["gitignore-unprotected", "gitignore-unprotected"])
        self.assertEqual(
            sorted(finding.message for finding in findings),
            [".gitignore does not ignore '*.key'", ".gitignore does not ignore '.env'"],
        )

    def test_later_negation_unignores(self) -> None:
        findings = scan_config_hygiene({".gitignore": SAFE_GITIGNORE + "!.env\n"})
        self.assertEqual([finding.message for finding in findings], [".gitignore does not ignore '.env'"])

    def test_nested_gitignore_does_not_count_as_root(self) -> None:
        self.assertEqual(rules(scan_config_hygiene({"sub/.gitignore": SAFE_GITIGNORE})), ["gitignore-missing"])

    def test_dot_slash_prefix_is_normalised(self) -> None:
        self.assertEqual(scan_config_hygiene({"./.gitignore": SAFE_GITIGNORE}), [])


class TestScanScopeAndOrdering(unittest.TestCase):
    def test_non_config_files_are_skipped(self) -> None:
        files = {"src/app.py": f"PASSWORD = '{PASSWORD}'\nDEBUG = True\n", "README.md": "CORS_ORIGINS=*\n"}
        self.assertEqual(scan(files), [])

    def test_config_file_kinds_are_scanned(self) -> None:
        names = [".env", ".env.production", "prod.env", "a.cfg", "b.ini", "c.json", "d.properties", "e.toml", "f.YAML"]
        findings = scan({name: "DEBUG=true\n" for name in names})
        self.assertEqual(sorted(finding.path for finding in findings), sorted(names))

    def test_backslash_paths_are_normalised(self) -> None:
        findings = scan({"config\\dev.yml": "debug: true\n"})
        self.assertEqual([finding.path for finding in findings], ["config/dev.yml"])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        files = {
            "z.yml": "debug: true\n",
            "a.env": f"CORS_ORIGINS=*\nSECRET={PASSWORD}\nDEBUG=yes\n",
        }
        first = scan_config_hygiene({".gitignore": "", **files})
        second = scan_config_hygiene({**dict(reversed(list(files.items()))), ".gitignore": ""})
        self.assertEqual(first, second)
        self.assertEqual(
            [(finding.path, finding.line, finding.rule) for finding in first],
            [
                (".gitignore", 0, "gitignore-unprotected"),
                (".gitignore", 0, "gitignore-unprotected"),
                (".gitignore", 0, "gitignore-unprotected"),
                ("a.env", 1, "permissive-cors"),
                ("a.env", 2, "hardcoded-secret"),
                ("a.env", 3, "debug-enabled"),
                ("z.yml", 1, "debug-enabled"),
            ],
        )

    def test_one_line_can_carry_several_findings(self) -> None:
        findings = scan({"x.json": f'{{"debug": true, "cors_origins": "*", "token": "{PASSWORD}"}}'})
        self.assertEqual(rules(findings), ["debug-enabled", "hardcoded-secret", "permissive-cors"])

    def test_crlf_and_empty_files(self) -> None:
        findings = scan({"a.ini": "A=1\r\nDEBUG=on\r\n", "b.ini": ""})
        self.assertEqual([(finding.path, finding.line) for finding in findings], [("a.ini", 2)])

    def test_findings_are_immutable(self) -> None:
        finding = HygieneFinding("a", 1, "r", "low", "m")
        with self.assertRaises(AttributeError):
            finding.line = 2  # type: ignore[misc]
        self.assertEqual(finding.snippet, "")


if __name__ == "__main__":
    unittest.main()
