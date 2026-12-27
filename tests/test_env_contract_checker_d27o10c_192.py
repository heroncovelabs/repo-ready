import unittest
from pathlib import Path
import tempfile

from repo_ready.env_contract_checker_d27o10c_192 import (
    MASK,
    ContractError,
    ContractReport,
    EnvSpec,
    load_env_example,
    mask_value,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo          # plain default
export DEBUG=false     # type: bool
PORT=8080              # type: int

# Upstream
UPSTREAM_URL="https://api.example.com/v1"  # type: url
DB_PASSWORD=           # type: secret
API_TOKEN='placeholder-token'
REGION=eu-west-1
"""

SECRET_RAW = "sup3r-s3cret-value"


def spec() -> dict[str, EnvSpec]:
    return parse_env_example(EXAMPLE)


def valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "DEBUG": "true",
        "PORT": "9000",
        "UPSTREAM_URL": "https://api.example.com/v2",
        "DB_PASSWORD": SECRET_RAW,
        "API_TOKEN": SECRET_RAW + "-tok",
        "REGION": "us-east-1",
    }


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_ignored(self) -> None:
        specs = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_inline_comment_is_dropped_from_unquoted_default(self) -> None:
        specs = parse_env_example("PORT=8080   # listen port\n")
        self.assertEqual(specs["PORT"].default, "8080")

    def test_hash_without_leading_space_is_part_of_value(self) -> None:
        specs = parse_env_example("COLOR=#ff00aa\n")
        self.assertEqual(specs["COLOR"].default, "#ff00aa")

    def test_quoted_value_after_space_is_parsed(self) -> None:
        specs = parse_env_example('NAME= "spaced value"\n')
        self.assertEqual(specs["NAME"].default, "spaced value")

    def test_export_prefix_is_accepted(self) -> None:
        specs = parse_env_example("export REGION=eu-west-1\n")
        self.assertEqual(specs["REGION"].default, "eu-west-1")

    def test_output_is_sorted_by_name(self) -> None:
        specs = parse_env_example("B=1\nA=2\n")
        self.assertEqual(list(specs), ["A", "B"])


class TestParseQuotedValues(unittest.TestCase):
    def test_double_quoted_value_keeps_spaces_and_hashes(self) -> None:
        specs = parse_env_example('GREETING="hello # world"\n')
        self.assertEqual(specs["GREETING"].default, "hello # world")

    def test_single_quoted_value_is_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb'\n")
        self.assertEqual(specs["RAW"].default, "a\\nb")

    def test_double_quoted_escapes_are_honoured(self) -> None:
        specs = parse_env_example('Q="say \\"hi\\" \\\\ ok"\n')
        self.assertEqual(specs["Q"].default, 'say "hi" \\ ok')

    def test_comment_after_closing_quote_is_allowed(self) -> None:
        specs = parse_env_example('URL="http://x"  # type: url\n')
        self.assertEqual(specs["URL"].default, "http://x")
        self.assertEqual(specs["URL"].type_hint, "url")

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example('BAD="never closed\n')

    def test_text_after_closing_quote_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example('BAD="x"trailing\n')


class TestParseTypeAnnotations(unittest.TestCase):
    def test_int_annotation(self) -> None:
        self.assertEqual(parse_env_example("N=1  # type: int\n")["N"].type_hint, "int")

    def test_bool_annotation(self) -> None:
        self.assertEqual(parse_env_example("N=1  # type: bool\n")["N"].type_hint, "bool")

    def test_url_annotation(self) -> None:
        self.assertEqual(parse_env_example("N=x  # type: url\n")["N"].type_hint, "url")

    def test_secret_annotation_marks_secret(self) -> None:
        entry = parse_env_example("NOTE=x  # type: secret\n")["NOTE"]
        self.assertEqual(entry.type_hint, "secret")
        self.assertTrue(entry.secret)

    def test_unknown_annotation_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("N=1  # type: float\n")

    def test_plain_comment_is_not_an_annotation(self) -> None:
        entry = parse_env_example("N=1  # the number of workers\n")["N"]
        self.assertIsNone(entry.type_hint)

    def test_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1  # TYPE: INT\n")["N"].type_hint, "int")

    def test_malformed_line_is_rejected_without_echoing_it(self) -> None:
        with self.assertRaises(ContractError) as ctx:
            parse_env_example("just some words\n")
        self.assertIn("line 1", str(ctx.exception))
        self.assertNotIn("just some words", str(ctx.exception))

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(ContractError):
            parse_env_example("A=1\nA=2\n")


class TestParseRequiredAndSecret(unittest.TestCase):
    def test_empty_value_is_required(self) -> None:
        self.assertTrue(parse_env_example("NAME=\n")["NAME"].required)

    def test_value_makes_key_optional(self) -> None:
        entry = parse_env_example("NAME=x\n")["NAME"]
        self.assertFalse(entry.required)
        self.assertEqual(entry.default, "x")

    def test_sensitive_name_is_secret(self) -> None:
        self.assertTrue(parse_env_example("GITHUB_TOKEN=abc\n")["GITHUB_TOKEN"].secret)

    def test_plain_name_is_not_secret(self) -> None:
        self.assertFalse(parse_env_example("REGION=abc\n")["REGION"].secret)

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("PORT=8080  # type: int\n", encoding="utf-8")
            specs = load_env_example(path)
        self.assertEqual(specs["PORT"].type_hint, "int")


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_produces_clean_report(self) -> None:
        report = validate_env(spec(), valid_candidate())
        self.assertTrue(report.ok)
        self.assertEqual(report.lines(), [])

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = valid_candidate()
        del candidate["APP_NAME"]
        del candidate["REGION"]
        self.assertTrue(validate_env(spec(), candidate).ok)

    def test_empty_optional_value_is_not_type_checked(self) -> None:
        candidate = valid_candidate()
        candidate["PORT"] = ""
        self.assertTrue(validate_env(spec(), candidate).ok)

    def test_report_defaults_to_ok(self) -> None:
        self.assertTrue(ContractReport().ok)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        candidate = valid_candidate()
        del candidate["DB_PASSWORD"]
        report = validate_env(spec(), candidate)
        self.assertEqual(report.missing, ("DB_PASSWORD",))
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        candidate = valid_candidate()
        candidate["DB_PASSWORD"] = ""
        self.assertEqual(validate_env(spec(), candidate).missing, ("DB_PASSWORD",))

    def test_missing_required_key_line_names_key(self) -> None:
        candidate = valid_candidate()
        del candidate["DB_PASSWORD"]
        self.assertIn("missing required: DB_PASSWORD", validate_env(spec(), candidate).lines())

    def test_extra_undocumented_key_is_reported(self) -> None:
        candidate = valid_candidate()
        candidate["SURPRISE"] = "x"
        report = validate_env(spec(), candidate)
        self.assertEqual(report.extra, ("SURPRISE",))
        self.assertIn("extra undocumented: SURPRISE", report.lines())

    def test_extra_keys_are_sorted(self) -> None:
        candidate = valid_candidate()
        candidate["ZED"] = "1"
        candidate["ALPHA"] = "1"
        self.assertEqual(validate_env(spec(), candidate).extra, ("ALPHA", "ZED"))

    def test_lines_are_deterministic(self) -> None:
        candidate = {"EXTRA_B": "1", "EXTRA_A": "1", "PORT": "x"}
        first = validate_env(spec(), candidate).lines()
        second = validate_env(spec(), dict(reversed(list(candidate.items())))).lines()
        self.assertEqual(first, second)


class TestTypeErrors(unittest.TestCase):
    def assert_type_error(self, key: str, value: str, expected: str) -> None:
        candidate = valid_candidate()
        candidate[key] = value
        report = validate_env(spec(), candidate)
        self.assertEqual(len(report.type_errors), 1)
        issue = report.type_errors[0]
        self.assertEqual((issue.name, issue.expected), (key, expected))
        self.assertFalse(report.ok)

    def test_int_rejects_non_numeric(self) -> None:
        self.assert_type_error("PORT", "eighty", "int")

    def test_int_rejects_float(self) -> None:
        self.assert_type_error("PORT", "80.5", "int")

    def test_int_accepts_signed(self) -> None:
        self.assertTrue(validate_env(spec(), {**valid_candidate(), "PORT": "-3"}).ok)

    def test_bool_rejects_unknown_word(self) -> None:
        self.assert_type_error("DEBUG", "maybe", "bool")

    def test_bool_accepts_common_spellings(self) -> None:
        for word in ("true", "False", "1", "0", "YES", "off"):
            with self.subTest(word=word):
                self.assertTrue(validate_env(spec(), {**valid_candidate(), "DEBUG": word}).ok)

    def test_url_rejects_missing_scheme(self) -> None:
        self.assert_type_error("UPSTREAM_URL", "api.example.com", "url")

    def test_url_rejects_missing_host(self) -> None:
        self.assert_type_error("UPSTREAM_URL", "https://", "url")

    def test_url_accepts_absolute_url(self) -> None:
        self.assertTrue(validate_env(spec(), {**valid_candidate(), "UPSTREAM_URL": "postgres://h/db"}).ok)

    def test_type_error_describe_shows_plain_value_for_non_secret(self) -> None:
        candidate = valid_candidate()
        candidate["PORT"] = "eighty"
        self.assertIn("type error: PORT expected int, got 'eighty'", validate_env(spec(), candidate).lines())


class TestSecretMasking(unittest.TestCase):
    def assert_no_raw(self, report: ContractReport, raw: str) -> None:
        rendered = "\n".join(report.lines())
        self.assertNotIn(raw, rendered)

    def test_secret_flagged_typed_value_is_masked_in_type_error(self) -> None:
        custom = {"KEY_HOLDER": EnvSpec("KEY_HOLDER", "", "int", True, True)}
        report = validate_env(custom, {"KEY_HOLDER": SECRET_RAW})
        self.assert_no_raw(report, SECRET_RAW)
        self.assertIn(f"got {MASK}", report.lines()[0])

    def test_sensitive_named_value_is_masked_in_type_error(self) -> None:
        custom = {"API_PORT_TOKEN": EnvSpec("API_PORT_TOKEN", "", "int", True, True)}
        report = validate_env(custom, {"API_PORT_TOKEN": SECRET_RAW})
        self.assert_no_raw(report, SECRET_RAW)

    def test_secret_key_value_never_appears_in_clean_report(self) -> None:
        report = validate_env(spec(), valid_candidate())
        self.assertNotIn(SECRET_RAW, "\n".join(report.lines()))

    def test_secret_with_bad_type_message_contains_mask(self) -> None:
        custom = {"PASS_WORD": EnvSpec("PASS_WORD", "", "bool", True, True)}
        report = validate_env(custom, {"PASS_WORD": SECRET_RAW})
        self.assertEqual(report.lines(), [f"type error: PASS_WORD expected bool, got {MASK}"])

    def test_missing_secret_is_reported_by_name_only(self) -> None:
        candidate = valid_candidate()
        del candidate["DB_PASSWORD"]
        report = validate_env(spec(), candidate)
        self.assertEqual(report.lines(), ["missing required: DB_PASSWORD"])

    def test_extra_sensitive_key_value_is_never_printed(self) -> None:
        candidate = valid_candidate()
        candidate["LEAKED_PASSWORD"] = SECRET_RAW
        report = validate_env(spec(), candidate)
        self.assertEqual(report.extra, ("LEAKED_PASSWORD",))
        self.assert_no_raw(report, SECRET_RAW)

    def test_extra_plain_key_value_is_never_printed(self) -> None:
        candidate = valid_candidate()
        candidate["SOMETHING"] = SECRET_RAW
        report = validate_env(spec(), candidate)
        self.assert_no_raw(report, SECRET_RAW)

    def test_mask_value_hides_sensitive_names(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", SECRET_RAW), MASK)

    def test_mask_value_hides_when_secret_flag_forced(self) -> None:
        self.assertEqual(mask_value("NOTE", SECRET_RAW, secret=True), MASK)

    def test_mask_value_passes_plain_values(self) -> None:
        self.assertEqual(mask_value("REGION", "eu-west-1"), "eu-west-1")

    def test_mask_value_passes_plain_values_when_flag_false(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "visible", secret=False), "visible")

    def test_secret_annotation_masked_when_name_is_plain(self) -> None:
        spec_map = parse_env_example("SESSION_DATA=  # type: secret\n")
        entry = spec_map["SESSION_DATA"]
        self.assertTrue(entry.secret)
        self.assertEqual(mask_value(entry.name, SECRET_RAW, secret=entry.secret), MASK)
        self.assertNotEqual(mask_value("PLAIN_NAME", SECRET_RAW), MASK)


if __name__ == "__main__":
    unittest.main()
