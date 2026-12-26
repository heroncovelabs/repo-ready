import unittest

from repo_ready.env_contract_checker_d26o7b_130 import (
    MASK,
    ContractError,
    EnvSpec,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # display name
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
export GREETING="hello world"
QUOTED='single # not a comment'
"""

VALID = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "abc123-real-token",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        self.assertEqual(set(self.spec), {"APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "GREETING", "QUOTED"})

    def test_inline_comment_stripped_from_default(self) -> None:
        self.assertEqual(self.spec["APP_NAME"].default, "demo")
        self.assertEqual(self.spec["PORT"].default, "8080")

    def test_double_quoted_value_keeps_spaces(self) -> None:
        self.assertEqual(self.spec["GREETING"].default, "hello world")

    def test_single_quoted_value_keeps_hash(self) -> None:
        self.assertEqual(self.spec["QUOTED"].default, "single # not a comment")

    def test_type_annotations_parsed(self) -> None:
        self.assertEqual(self.spec["PORT"].type, "int")
        self.assertEqual(self.spec["DEBUG"].type, "bool")
        self.assertEqual(self.spec["DATABASE_URL"].type, "url")
        self.assertEqual(self.spec["API_TOKEN"].type, "secret")
        self.assertEqual(self.spec["APP_NAME"].type, "str")

    def test_empty_value_is_required_and_default_is_optional(self) -> None:
        self.assertTrue(self.spec["DATABASE_URL"].required)
        self.assertFalse(self.spec["PORT"].required)

    def test_line_numbers_recorded(self) -> None:
        self.assertEqual(self.spec["APP_NAME"].line, 2)

    def test_unknown_type_annotation_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("X= # type: float\n")

    def test_malformed_line_rejected_without_leaking_value(self) -> None:
        with self.assertRaises(ContractError) as ctx:
            parse_env_example("not a valid line secret-value-123\n")
        self.assertNotIn("secret-value-123", str(ctx.exception))

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example('X="abc\n')

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("A=1\nA=2\n")

    def test_spec_repr_masks_sensitive_default(self) -> None:
        spec = parse_env_example("API_TOKEN=example-default-xyz\n")["API_TOKEN"]
        self.assertNotIn("example-default-xyz", repr(spec))
        self.assertIn(MASK, repr(spec))


class TestValidConfig(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        spec = parse_env_example(EXAMPLE)
        candidate = dict(VALID, PORT="9000", DEBUG="yes")
        self.assertEqual(validate_env(spec, candidate), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_optional_keys_may_be_omitted(self) -> None:
        spec = parse_env_example(EXAMPLE)
        self.assertEqual(validate_env(spec, VALID), [])


class TestMissingKeys(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_missing_required_key_reported(self) -> None:
        findings = validate_env(self.spec, {"API_TOKEN": "t"})
        self.assertEqual([(f.kind, f.key) for f in findings], [("missing", "DATABASE_URL")])

    def test_missing_secret_required_key_reported(self) -> None:
        findings = validate_env(self.spec, {"DATABASE_URL": "postgres://h/x"})
        self.assertEqual([(f.kind, f.key) for f in findings], [("missing", "API_TOKEN")])

    def test_empty_required_value_counts_as_missing(self) -> None:
        findings = validate_env(self.spec, dict(VALID, DATABASE_URL=""))
        self.assertEqual([(f.kind, f.key) for f in findings], [("missing", "DATABASE_URL")])

    def test_all_required_missing_reported_sorted(self) -> None:
        findings = validate_env(self.spec, {})
        self.assertEqual([f.key for f in findings], ["API_TOKEN", "DATABASE_URL"])

    def test_extra_undocumented_key_reported(self) -> None:
        findings = validate_env(self.spec, dict(VALID, UNDOCUMENTED="x"))
        self.assertEqual([(f.kind, f.key) for f in findings], [("extra", "UNDOCUMENTED")])

    def test_extra_key_reported_alongside_missing(self) -> None:
        findings = validate_env(self.spec, {"EXTRA_ONE": "1"})
        self.assertEqual([(f.kind, f.key) for f in findings], [("missing", "API_TOKEN"), ("missing", "DATABASE_URL"), ("extra", "EXTRA_ONE")])


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def check(self, key: str, value: str) -> list:
        return validate_env(self.spec, dict(VALID, **{key: value}))

    def test_int_accepts_signed_digits(self) -> None:
        self.assertEqual(self.check("PORT", "-1"), [])

    def test_int_rejects_text(self) -> None:
        findings = self.check("PORT", "eighty")
        self.assertEqual([(f.kind, f.key) for f in findings], [("type", "PORT")])

    def test_bool_accepts_known_words(self) -> None:
        for value in ("true", "False", "1", "0", "YES", "off"):
            self.assertEqual(self.check("DEBUG", value), [], value)

    def test_bool_rejects_other_words(self) -> None:
        findings = self.check("DEBUG", "maybe")
        self.assertEqual([(f.kind, f.key) for f in findings], [("type", "DEBUG")])

    def test_url_rejects_schemeless_host(self) -> None:
        findings = self.check("DATABASE_URL", "db.internal:5432")
        self.assertEqual([(f.kind, f.key) for f in findings], [("type", "DATABASE_URL")])

    def test_url_rejects_missing_host(self) -> None:
        findings = self.check("DATABASE_URL", "https://")
        self.assertEqual([f.kind for f in findings], ["type"])

    def test_url_accepts_http(self) -> None:
        self.assertEqual(self.check("DATABASE_URL", "https://example.com/x"), [])

    def test_type_error_message_names_expected_type(self) -> None:
        findings = self.check("PORT", "eighty")
        self.assertIn("integer", findings[0].message)

    def test_str_type_never_fails(self) -> None:
        self.assertEqual(self.check("APP_NAME", "anything at all !"), [])


class TestSecretMasking(unittest.TestCase):
    RAW_SECRET = "s3cr3t-value-XYZ"

    def setUp(self) -> None:
        self.spec = parse_env_example(
            "API_TOKEN= # type: secret\n"
            "DB_PASSWORD=\n"
            "PORT=8080 # type: int\n"
            "SIGNING_KEY= # type: secret\n"
        )

    def test_secret_annotated_value_masked_in_type_error(self) -> None:
        # secret type fails only when empty, so use int-typed sensitive name instead
        spec = parse_env_example("DB_PORT_TOKEN= # type: int\n")
        findings = validate_env(spec, {"DB_PORT_TOKEN": self.RAW_SECRET})
        self.assertEqual(findings[0].display, MASK)
        self.assertNotIn(self.RAW_SECRET, format_report(findings))

    def test_secret_annotated_key_value_masked_when_extra(self) -> None:
        spec = parse_env_example("PORT=8080\n")
        findings = validate_env(spec, {"SIGNING_KEY": self.RAW_SECRET})
        self.assertEqual(findings[0].display, MASK)
        self.assertNotIn(self.RAW_SECRET, repr(findings))
        self.assertNotIn(self.RAW_SECRET, format_report(findings))

    def test_sensitive_named_extra_value_masked(self) -> None:
        spec = parse_env_example("PORT=8080\n")
        findings = validate_env(spec, {"PORT": "8080", "ADMIN_PASSWORD": self.RAW_SECRET})
        self.assertEqual(len(findings), 1)
        self.assertNotIn(self.RAW_SECRET, format_report(findings))

    def test_sensitive_name_with_type_error_masked(self) -> None:
        spec = parse_env_example("AUTH_TOKEN= # type: url\n")
        findings = validate_env(spec, {"AUTH_TOKEN": self.RAW_SECRET})
        self.assertEqual([f.kind for f in findings], ["type"])
        self.assertNotIn(self.RAW_SECRET, format_report(findings))
        self.assertNotIn(self.RAW_SECRET, findings[0].message)

    def test_non_sensitive_value_still_shown(self) -> None:
        spec = parse_env_example("PORT=8080 # type: int\n")
        findings = validate_env(spec, {"PORT": "oops"})
        self.assertEqual(findings[0].display, "oops")

    def test_secret_type_empty_value_reports_missing_not_leak(self) -> None:
        findings = validate_env(self.spec, {"SIGNING_KEY": ""})
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "API_TOKEN"), ("missing", "DB_PASSWORD"), ("missing", "SIGNING_KEY")],
        )

    def test_is_sensitive_name(self) -> None:
        for name in ("API_KEY", "db_password", "client-secret", "GITHUB_TOKEN", "PRIVATE_KEY", "AWS_ACCESS_KEY_ID", "SIGNING_KEY", "DB_PWD"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "DEBUG", "MONKEY", "KEYBOARD_LAYOUT"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "x"), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")
        self.assertEqual(mask_value("PORT", "x", "secret"), MASK)

    def test_report_format_is_deterministic(self) -> None:
        spec = parse_env_example("A=\nB= # type: int\n")
        findings = validate_env(spec, {"B": "x", "Z": "1"})
        self.assertEqual(format_report(findings), format_report(list(findings)))
        self.assertIn("[missing] required key A is missing", format_report(findings))


class TestEnvSpecValidation(unittest.TestCase):
    def test_validate_accepts_handmade_spec(self) -> None:
        spec = {"PORT": EnvSpec(name="PORT", default="", type="int", line=1)}
        findings = validate_env(spec, {"PORT": "1.5"})
        self.assertEqual([(f.kind, f.key) for f in findings], [("type", "PORT")])


if __name__ == "__main__":
    unittest.main()
