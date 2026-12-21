import tempfile
import unittest
from pathlib import Path

from repo_ready.repo_ops_env_template_validator import (
    ENV_TEMPLATE,
    FINDING_CODES,
    EnvTemplateReport,
    Finding,
    validate_env_template,
    validate_env_template_file,
)

# Credential-shaped values are assembled from parts so no full literal sits in the source.
CLOUD_KEY_ID = "AKIA" + "ABCD" * 4
SOURCE_HOST_TOKEN = "ghp" + "_" + "a1B2" * 9
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"


def codes(report: EnvTemplateReport) -> list[tuple[int, str, str]]:
    return [(f.line, f.code, f.key) for f in report.findings]


class TestCleanTemplates(unittest.TestCase):
    def test_empty_text_is_ok(self) -> None:
        report = validate_env_template("")
        self.assertTrue(report.ok)
        self.assertEqual(report.keys, ())
        self.assertEqual(report.findings, ())

    def test_described_placeholders_are_ok(self) -> None:
        text = (
            "# Base URL of the private repo mirror\n"
            "MIRROR_URL=https://mirror.invalid\n"
            "\n"
            "# Token used to read the public repo\n"
            "export READ_TOKEN=<read-token>\n"
            "API_KEY=${API_KEY}  # key for the Graded review service\n"
            "# Database connection\n"
            "DATABASE_URL=postgres://app:<password>@db:5432/app\n"
        )
        report = validate_env_template(text)
        self.assertTrue(report.ok, report.findings)
        self.assertEqual(report.keys, ("MIRROR_URL", "READ_TOKEN", "API_KEY", "DATABASE_URL"))

    def test_multi_line_comment_block_describes_next_key(self) -> None:
        text = "# Port to bind.\n# Defaults to 8080.\nPORT=8080\n"
        self.assertTrue(validate_env_template(text).ok)


class TestDuplicateKeys(unittest.TestCase):
    def test_repeats_are_reported_against_first_line(self) -> None:
        text = "# a\nHOST=a\n# b\nHOST=b\n# c\nexport HOST=c\n"
        dupes = validate_env_template(text).by_code("duplicate_key")
        self.assertEqual([(f.line, f.key) for f in dupes], [(4, "HOST"), (6, "HOST")])
        self.assertIn("line 2", dupes[0].message)

    def test_keys_are_case_sensitive(self) -> None:
        report = validate_env_template("# a\nhost=a\n# b\nHOST=b\n")
        self.assertEqual(report.by_code("duplicate_key"), ())
        self.assertEqual(report.keys, ("host", "HOST"))


class TestMissingDescriptions(unittest.TestCase):
    def test_key_without_comment_is_reported(self) -> None:
        report = validate_env_template("PORT=8080\n")
        self.assertEqual(codes(report), [(1, "missing_description", "PORT")])

    def test_blank_line_breaks_description(self) -> None:
        report = validate_env_template("# Port\n\nPORT=8080\n")
        self.assertEqual(codes(report), [(3, "missing_description", "PORT")])

    def test_empty_comment_does_not_describe(self) -> None:
        report = validate_env_template("#\n#   \nPORT=8080\n")
        self.assertEqual(codes(report), [(3, "missing_description", "PORT")])

    def test_comment_describes_only_the_next_key(self) -> None:
        report = validate_env_template("# Host\nHOST=a\nPORT=1\n")
        self.assertEqual(codes(report), [(3, "missing_description", "PORT")])

    def test_trailing_comment_counts_as_description(self) -> None:
        self.assertTrue(validate_env_template("PORT=8080 # listen port\n").ok)
        self.assertTrue(validate_env_template("NAME='a # b' # display name\n").ok)
        self.assertTrue(validate_env_template("EMPTY=# left blank on purpose\n").ok)

    def test_hash_inside_quotes_is_not_a_description(self) -> None:
        report = validate_env_template('NAME="a # b"\n')
        self.assertEqual(codes(report), [(1, "missing_description", "NAME")])

    def test_invalid_line_resets_description(self) -> None:
        report = validate_env_template("# Port\nnot valid\nPORT=1\n")
        self.assertEqual(
            codes(report), [(2, "invalid_line", ""), (3, "missing_description", "PORT")]
        )


class TestSecretValues(unittest.TestCase):
    def assert_secret(self, line: str, key: str) -> None:
        report = validate_env_template(f"# described\n{line}\n")
        self.assertEqual(codes(report), [(2, "secret_value", key)], line)

    def assert_clean(self, line: str) -> None:
        report = validate_env_template(f"# described\n{line}\n")
        self.assertTrue(report.ok, (line, report.findings))

    def test_secret_named_key_with_real_value(self) -> None:
        self.assert_secret("DB_PASSWORD=hunter2", "DB_PASSWORD")
        self.assert_secret("SESSION_SECRET='s3cr3t-value'", "SESSION_SECRET")

    def test_secret_named_key_with_placeholders(self) -> None:
        for value in (
            "",
            "''",
            "<password>",
            "${DB_PASSWORD}",
            "changeme",
            "CHANGE_ME",
            "your-password-here",
            "xxxxxxxx",
            "********",
            "replace-with-real-value",
            "example",
            "placeholder",
            "REDACTED",
            "dummy",
            "todo",
        ):
            self.assert_clean(f"DB_PASSWORD={value}")

    def test_non_secret_names_are_not_judged_by_value(self) -> None:
        self.assert_clean("LOG_LEVEL=debug")
        self.assert_clean("KEYBOARD_LAYOUT=us")

    def test_credential_shapes_flag_any_key(self) -> None:
        self.assert_secret(f"CLOUD_ID={CLOUD_KEY_ID}", "CLOUD_ID")
        self.assert_secret(f"BOT_AUTH={SOURCE_HOST_TOKEN}", "BOT_AUTH")
        self.assert_secret(f'CERT="{PEM_HEADER}"', "CERT")

    def test_url_with_embedded_password(self) -> None:
        self.assert_secret("DATABASE_URL=postgres://app:" + "hunter2" + "@db/app", "DATABASE_URL")
        self.assert_clean("DATABASE_URL=postgres://app:${DB_PASSWORD}@db/app")
        self.assert_clean("DATABASE_URL=postgres://db/app")

    def test_secret_value_is_never_echoed(self) -> None:
        report = validate_env_template("# described\nDB_PASSWORD=hunter2\n")
        rendered = repr(report) + repr(report.to_dict())
        self.assertNotIn("hunter2", rendered)


class TestInvalidInput(unittest.TestCase):
    def test_non_string_text_raises(self) -> None:
        for bad in (None, b"A=1", 42, ["A=1"]):
            with self.assertRaises(TypeError):
                validate_env_template(bad)  # type: ignore[arg-type]

    def test_malformed_lines_are_reported(self) -> None:
        text = "just words\n1BAD=x\n=novalue\nexport\nQUOTE=\"unterminated\nJUNK='a' b\n"
        report = validate_env_template(text)
        self.assertEqual([f.line for f in report.by_code("invalid_line")], [1, 2, 3, 4, 5, 6])
        self.assertEqual(report.keys, ())

    def test_unknown_code_raises(self) -> None:
        with self.assertRaises(ValueError):
            validate_env_template("").by_code("nope")

    def test_crlf_and_indentation_are_tolerated(self) -> None:
        report = validate_env_template("  # Port\r\n  PORT = 8080\r\n")
        self.assertTrue(report.ok, report.findings)
        self.assertEqual(report.keys, ("PORT",))


class TestReportShape(unittest.TestCase):
    def test_findings_are_sorted_and_deterministic(self) -> None:
        text = "TOKEN=hunter2\n# b\nTOKEN=<t>\nbad line\n"
        first = validate_env_template(text)
        self.assertEqual(first, validate_env_template(text))
        self.assertEqual(
            codes(first),
            [
                (1, "missing_description", "TOKEN"),
                (1, "secret_value", "TOKEN"),
                (3, "duplicate_key", "TOKEN"),
                (4, "invalid_line", ""),
            ],
        )
        self.assertTrue(all(f.code in FINDING_CODES for f in first.findings))

    def test_to_dict(self) -> None:
        report = validate_env_template("PORT=1\n")
        self.assertEqual(
            report.to_dict(),
            {
                "ok": False,
                "keys": ["PORT"],
                "findings": [
                    {
                        "line": 1,
                        "code": "missing_description",
                        "key": "PORT",
                        "message": "PORT has no description comment",
                    }
                ],
            },
        )

    def test_finding_is_immutable(self) -> None:
        finding = Finding(1, "invalid_line", "", "x")
        with self.assertRaises(AttributeError):
            finding.line = 2  # type: ignore[misc]


class TestValidateFile(unittest.TestCase):
    def test_reads_template_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ENV_TEMPLATE
            path.write_text("# Port\nPORT=1\nPORT=2 # again\n", encoding="utf-8")
            report = validate_env_template_file(path)
            self.assertEqual(codes(report), [(3, "duplicate_key", "PORT")])
            self.assertEqual(validate_env_template_file(str(path)), report)

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                validate_env_template_file(Path(tmp) / ENV_TEMPLATE)
            with self.assertRaises(FileNotFoundError):
                validate_env_template_file(tmp)

    def test_non_utf8_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ENV_TEMPLATE
            path.write_bytes(b"# Port\nPORT=\xff\n")
            with self.assertRaises(UnicodeDecodeError):
                validate_env_template_file(path)


if __name__ == "__main__":
    unittest.main()
