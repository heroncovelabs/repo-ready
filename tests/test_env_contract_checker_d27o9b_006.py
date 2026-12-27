import unittest

from repo_ready.env_contract_checker_d27o9b_006 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo  # display name
PORT=8080 # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com" # type: url
DATABASE_URL=
API_TOKEN= # type: secret
SESSION_SECRET=changeme
"""


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_ignored(self) -> None:
        specs = parse_env_example("# only a comment\n\n   \n# another\n")
        self.assertEqual(specs, {})

    def test_bare_value_strips_inline_comment(self) -> None:
        specs = parse_env_example("APP_NAME=demo  # display name\n")
        self.assertEqual(specs["APP_NAME"].required, False)
        self.assertIsNone(specs["APP_NAME"].type)

    def test_hash_inside_bare_value_is_kept(self) -> None:
        specs = parse_env_example("COLOR=ff#00ff\n")
        self.assertFalse(specs["COLOR"].required)
        self.assertEqual(specs["COLOR"].line, 1)

    def test_empty_value_is_required(self) -> None:
        specs = parse_env_example("DATABASE_URL=\n")
        self.assertTrue(specs["DATABASE_URL"].required)

    def test_double_quoted_value_with_escapes_and_hash(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\" # not comment" # type: secret\n')
        self.assertEqual(specs["GREETING"].type, "secret")
        self.assertFalse(specs["GREETING"].required)

    def test_single_quoted_value(self) -> None:
        specs = parse_env_example("NAME='  spaced  '\n")
        self.assertFalse(specs["NAME"].required)

    def test_quoted_empty_value_is_not_required(self) -> None:
        # a quoted empty string is an explicit default, not a missing value
        specs = parse_env_example('OPTIONAL_TAG=""\n')
        self.assertFalse(specs["OPTIONAL_TAG"].required)

    def test_export_prefix_accepted(self) -> None:
        specs = parse_env_example("export PORT=8080\n")
        self.assertIn("PORT", specs)

    def test_type_annotations_parsed(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)

    def test_line_numbers_recorded(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].line, 2)
        self.assertEqual(specs["SESSION_SECRET"].line, 8)

    def test_required_and_optional_tags_override(self) -> None:
        specs = parse_env_example("A=  # required\nB=x # optional\n")
        self.assertTrue(specs["A"].required)
        self.assertFalse(specs["B"].required)

    def test_unknown_type_annotation_rejected(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1"):
            parse_env_example("PORT=1 # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1"):
            parse_env_example("this is not env\n")

    def test_secret_flag_from_annotation_and_name(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["API_TOKEN"].secret)
        self.assertTrue(specs["SESSION_SECRET"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_sensitive_name_detection(self) -> None:
        self.assertTrue(is_sensitive_name("DB_PASSWORD"))
        self.assertTrue(is_sensitive_name("github_token"))
        self.assertTrue(is_sensitive_name("CLIENT-SECRET"))
        self.assertTrue(is_sensitive_name("STRIPE_API_KEY"))
        self.assertFalse(is_sensitive_name("PORT"))
        self.assertFalse(is_sensitive_name("APP_NAME"))


CANDIDATE_OK = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "API_URL": "https://api.example.com/v1",
    "DATABASE_URL": "postgres://db/app",
    "API_TOKEN": "tok-live-123",
    "SESSION_SECRET": "s3cr3t-value",
}


class TestValidConfig(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, CANDIDATE_OK)
        self.assertTrue(report.ok)
        self.assertEqual(report.missing_required, ())
        self.assertEqual(report.extra_undocumented, ())
        self.assertEqual(report.type_errors, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = dict(CANDIDATE_OK)
        del candidate["APP_NAME"]
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_empty_optional_value_skips_type_check(self) -> None:
        candidate = dict(CANDIDATE_OK, PORT="")
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_bool_words_accepted(self) -> None:
        for word in ("true", "FALSE", "1", "0", "yes", "no", "on", "Off"):
            with self.subTest(word=word):
                self.assertTrue(check_env_contract(EXAMPLE, dict(CANDIDATE_OK, DEBUG=word)).ok)

    def test_int_signs_accepted(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, dict(CANDIDATE_OK, PORT="+42")).ok)
        self.assertTrue(check_env_contract(EXAMPLE, dict(CANDIDATE_OK, PORT="-1")).ok)


class TestMissingRequired(unittest.TestCase):
    def test_absent_required_key_reported(self) -> None:
        candidate = {k: v for k, v in CANDIDATE_OK.items() if k != "DATABASE_URL"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(report.missing_required, ("DATABASE_URL",))

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, DATABASE_URL=""))
        self.assertEqual(report.missing_required, ("DATABASE_URL",))

    def test_missing_reported_sorted(self) -> None:
        example = "B=\nA=\nC=x\n"
        report = check_env_contract(example, {})
        self.assertEqual(report.missing_required, ("A", "B"))


class TestExtraKeys(unittest.TestCase):
    def test_extra_undocumented_key_reported(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, ZZZ_FLAG="1", AAA="x"))
        self.assertEqual(report.extra_undocumented, ("AAA", "ZZZ_FLAG"))
        self.assertEqual(report.missing_required, ())
        self.assertFalse(report.ok)

    def test_extra_secret_named_key_value_masked(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, LEAKED_TOKEN="ghp_rawvalue123"))
        self.assertEqual(report.extra_undocumented, ("LEAKED_TOKEN",))
        self.assertNotIn("ghp_rawvalue123", report.render())


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, PORT="8080x"))
        self.assertEqual(len(report.type_errors), 1)
        issue = report.type_errors[0]
        self.assertEqual((issue.key, issue.expected, issue.shown), ("PORT", "int", "'8080x'"))

    def test_bool_mismatch(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, DEBUG="maybe"))
        self.assertEqual([i.key for i in report.type_errors], ["DEBUG"])
        self.assertEqual(report.type_errors[0].expected, "bool")

    def test_url_missing_scheme_rejected(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, API_URL="api.example.com"))
        self.assertEqual([i.key for i in report.type_errors], ["API_URL"])

    def test_url_with_whitespace_rejected(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, API_URL="https://exa mple.com"))
        self.assertEqual([i.key for i in report.type_errors], ["API_URL"])

    def test_type_errors_sorted_by_key(self) -> None:
        report = check_env_contract(EXAMPLE, dict(CANDIDATE_OK, PORT="x", DEBUG="y"))
        self.assertEqual([i.key for i in report.type_errors], ["DEBUG", "PORT"])

    def test_render_lists_all_problem_kinds(self) -> None:
        candidate = {k: v for k, v in CANDIDATE_OK.items() if k != "DATABASE_URL"}
        candidate.update(PORT="nope", ROGUE="1")
        text = check_env_contract(EXAMPLE, candidate).render()
        self.assertIn("missing required: DATABASE_URL", text)
        self.assertIn("extra undocumented: ROGUE", text)
        self.assertIn("type error: PORT expected int, got 'nope'", text)


class TestSecretMasking(unittest.TestCase):
    RAW = "SUPER-RAW-VALUE-9931"

    def test_secret_annotated_type_error_masked(self) -> None:
        example = "API_KEY_X=abc # type: secret\nFLAG=1 # type: int\n"
        report = check_env_contract(example, {"API_KEY_X": self.RAW, "FLAG": "bad"})
        rendered = report.render()
        self.assertNotIn(self.RAW, rendered)

    def test_secret_named_bad_type_masked(self) -> None:
        example = "DB_PASSWORD= # type: int\n"
        report = check_env_contract(example, {"DB_PASSWORD": self.RAW})
        self.assertEqual(report.type_errors[0].shown, MASK)
        self.assertNotIn(self.RAW, report.render())

    def test_sensitive_name_without_annotation_masked_on_type_error(self) -> None:
        example = "SERVICE_TOKEN=abc # type: url\n"
        report = check_env_contract(example, {"SERVICE_TOKEN": self.RAW})
        self.assertEqual(report.type_errors[0].shown, MASK)
        self.assertNotIn(self.RAW, report.render())

    def test_secret_annotated_value_never_in_render_even_when_valid(self) -> None:
        example = "API_TOKEN= # type: secret\nPORT=1 # type: int\n"
        report = check_env_contract(example, {"API_TOKEN": self.RAW, "PORT": "bad", "OTHER": "1"})
        rendered = report.render()
        self.assertNotIn(self.RAW, rendered)
        self.assertIn("type error: PORT expected int, got 'bad'", rendered)

    def test_non_secret_value_shown_for_diagnostics(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "bad"})
        self.assertEqual(report.type_errors[0].shown, "'bad'")

    def test_default_values_never_rendered(self) -> None:
        example = "SESSION_SECRET=default-secret-xyz\nPORT=1 # type: int\n"
        report = check_env_contract(example, {"SESSION_SECRET": "", "PORT": "x"})
        self.assertNotIn("default-secret-xyz", report.render())
        self.assertEqual(report.missing_required, ())

    def test_masked_placeholder_for_secret_with_missing_required(self) -> None:
        example = "API_TOKEN= # type: secret\n"
        report = check_env_contract(example, {})
        self.assertEqual(report.missing_required, ("API_TOKEN",))
        self.assertNotIn(MASK, report.render())


if __name__ == "__main__":
    unittest.main()
