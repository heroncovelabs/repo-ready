import unittest

from repo_ready.env_contract_checker_d27o9a_118 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContractParseError,
    EnvSpec,
    check_env_contract,
    format_findings,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"  # the display name
PORT=8000  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_KEY=  # type: secret
API_TOKEN=changeme
GREETING="say \\"hi\\" # not a comment"
"""

SECRET_VALUE = "hunter2"

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": SECRET_VALUE,
    "API_TOKEN": SECRET_VALUE + "-token",
    "GREETING": "hello",
}


def kinds_and_keys(findings):
    return [(finding.kind, finding.key) for finding in findings]


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "API_TOKEN", "GREETING"],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", "str", "demo app", True, 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8000")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertEqual(specs["SIGNING_KEY"].example, "")
        self.assertEqual(specs["API_TOKEN"].type, "str")
        self.assertEqual(specs["GREETING"].example, 'say "hi" # not a comment')

    def test_inline_comment_starts_at_value_start_or_after_whitespace(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].example, "")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb'  # type: str\n")
        self.assertEqual(specs["RAW"].example, "a\\nb")

    def test_blank_and_comment_lines_are_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n   \n# only comments\n  # indented\n"), {})

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "NO_EQUALS\n": "expected KEY=value",
            "1BAD=x\n": "invalid key name",
            'A="open\n': "unterminated double-quoted",
            "A='open\n": "unterminated single-quoted",
            'A="x" trailing\n': "unexpected text",
            "A=1\nA=2\n": "duplicate key",
            "A=1  # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(EnvContractParseError, fragment):
                    parse_env_example(text)

    def test_parse_errors_do_not_echo_line_content(self) -> None:
        with self.assertRaises(EnvContractParseError) as caught:
            parse_env_example(f'PASSWORD="{SECRET_VALUE}\n')
        self.assertNotIn(SECRET_VALUE, str(caught.exception))
        self.assertIn("line 1", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(EXAMPLE, VALID)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_missing(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key != "DEBUG"}
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in {"PORT", "SIGNING_KEY"}}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(kinds_and_keys(findings), [(MISSING_KEY, "PORT"), (MISSING_KEY, "SIGNING_KEY")])
        self.assertIsNone(findings[0].value)

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(kinds_and_keys(findings), [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertEqual(findings[0].value, "2")

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SIGNING_KEY=""
        )
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            kinds_and_keys(findings),
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        self.assertIn("expects type int", findings[2].message)
        self.assertIn("'eighty'", findings[2].message)

    def test_type_validation_accepts_supported_forms(self) -> None:
        contract = "N=0 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for number in ("0", "-12", "+7"):
            for flag in ("true", "FALSE", "1", "0", "on", "Off", "yes", "no"):
                with self.subTest(number=number, flag=flag):
                    candidate = {"N": number, "B": flag, "U": "https://example.com/x"}
                    self.assertEqual(check_env_contract(contract, candidate), [])

    def test_url_type_rejects_missing_scheme_or_host(self) -> None:
        contract = "U=x # type: url\n"
        for value in ("example.com", "http://", "/relative/path", ""):
            with self.subTest(value=value):
                self.assertEqual(
                    kinds_and_keys(check_env_contract(contract, {"U": value})), [(TYPE_MISMATCH, "U")]
                )

    def test_findings_are_sorted_deterministically(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        reordered = dict(reversed(list(candidate.items())))
        first = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered))
        self.assertEqual(
            kinds_and_keys(first),
            [(MISSING_KEY, "APP_NAME"), (EXTRA_KEY, "EXTRA"), (TYPE_MISMATCH, "PORT")],
        )


class SecretMaskingTest(unittest.TestCase):
    def test_secret_annotated_value_is_masked_in_type_mismatch(self) -> None:
        contract = "SIGNING_MATERIAL=  # type: secret\nLIMIT=1 # type: int\n"
        findings = check_env_contract(contract, {"SIGNING_MATERIAL": "", "LIMIT": "1"})
        self.assertEqual(findings[0].value, MASK)

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        contract = "DB_PASSWORD=1  # type: int\n"
        findings = check_env_contract(contract, {"DB_PASSWORD": SECRET_VALUE})
        self.assertEqual(kinds_and_keys(findings), [(TYPE_MISMATCH, "DB_PASSWORD")])
        self.assertEqual(findings[0].value, MASK)
        self.assertNotIn(SECRET_VALUE, findings[0].message)

    def test_sensitive_extra_keys_are_masked(self) -> None:
        candidate = dict(
            VALID,
            GITHUB_TOKEN=SECRET_VALUE + "a",
            AWS_SECRET_ACCESS_KEY=SECRET_VALUE + "b",
            STRIPE_API_KEY=SECRET_VALUE + "c",
        )
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([finding.value for finding in findings], [MASK, MASK, MASK])

    def test_url_password_is_redacted(self) -> None:
        contract = "DATABASE_URL=x # type: int\n"
        value = f"postgres://app:{SECRET_VALUE}@db:5432/app"
        findings = check_env_contract(contract, {"DATABASE_URL": value})
        self.assertEqual(findings[0].value, f"postgres://app:{MASK}@db:5432/app")

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        contract = "SIGNING_KEY=  # type: secret\nSESSION_SALT=1 # type: int\nREDIS_URL=x # type: int\n"
        candidate = {
            "SIGNING_KEY": SECRET_VALUE,
            "SESSION_SALT": SECRET_VALUE,
            "REDIS_URL": f"redis://:{SECRET_VALUE}@cache:6379",
            "OAUTH_CLIENT_SECRET": SECRET_VALUE,
            "MY_PRIVATE_KEY": SECRET_VALUE,
        }
        findings = check_env_contract(contract, candidate)
        self.assertEqual(len(findings), 4)
        output = format_findings(findings) + repr(findings)
        self.assertNotIn(SECRET_VALUE, output)

    def test_is_sensitive_and_mask_value(self) -> None:
        for key in ("PASSWORD", "db_passwd", "API_KEY", "APIKEY", "AUTH_HEADER", "X_TOKEN", "SECRET"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive(key))
        for key in ("PORT", "DEBUG", "APP_NAME", "DATABASE_URL"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive(key))
        self.assertEqual(mask_value(SECRET_VALUE, sensitive=True), MASK)
        self.assertEqual(mask_value("", sensitive=True), MASK)
        self.assertEqual(mask_value("plain", sensitive=False), "plain")
        self.assertEqual(mask_value("https://example.com", sensitive=False), "https://example.com")


if __name__ == "__main__":
    unittest.main()
