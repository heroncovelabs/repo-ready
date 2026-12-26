import unittest

from repo_ready.env_contract_checker_d25o6b_018 import (
    MASK,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
QUOTED="hello # not a comment"
SINGLE='it s'
"""

SECRET_VALUE = "s3cr3t-VALUE-xyz"


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        specs = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_export_prefix_accepted(self):
        specs = parse_env_example("export PORT=8080\n")
        self.assertEqual(specs["PORT"].example, "8080")

    def test_inline_type_annotations_parsed(self):
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["APP_NAME"].type, "str")

    def test_inline_comment_stripped_from_bare_value(self):
        specs = parse_env_example("PORT=8080 # type: int\n")
        self.assertEqual(specs["PORT"].example, "8080")

    def test_hash_without_leading_space_is_part_of_value(self):
        specs = parse_env_example("COLOR=#fff\n")
        self.assertEqual(specs["COLOR"].example, "#fff")

    def test_double_quoted_value_keeps_hash_and_escapes(self):
        specs = parse_env_example('MSG="a # b \\"c\\""\n')
        self.assertEqual(specs["MSG"].example, 'a # b "c"')

    def test_single_quoted_value_is_literal(self):
        specs = parse_env_example("RAW='$HOME \\n'\n")
        self.assertEqual(specs["RAW"].example, "$HOME \\n")

    def test_quoted_value_with_type_annotation(self):
        specs = parse_env_example('TTL="60" # type: int\n')
        self.assertEqual(specs["TTL"].type, "int")
        self.assertEqual(specs["TTL"].example, "60")

    def test_empty_value_is_required_and_example_value_is_optional(self):
        specs = parse_env_example("NEEDED=\nOPTIONAL=x\n")
        self.assertTrue(specs["NEEDED"].required)
        self.assertFalse(specs["OPTIONAL"].required)

    def test_line_numbers_recorded(self):
        specs = parse_env_example("# c\n\nA=1\nB=2\n")
        self.assertEqual(specs["B"].line, 4)

    def test_unknown_type_annotation_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: float\n")

    def test_duplicate_key_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_line_without_equals_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("JUSTAKEY\n")

    def test_unterminated_quote_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="x" junk\n')

    def test_invalid_key_name_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=x\n")

    def test_parse_error_does_not_echo_line_text(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example(f"API_TOKEN=\"{SECRET_VALUE}\n")
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))


class TestValidConfig(unittest.TestCase):
    def test_complete_valid_config_passes(self):
        report = check_env_contract(
            EXAMPLE,
            {
                "APP_NAME": "demo",
                "PORT": "8080",
                "DEBUG": "yes",
                "DATABASE_URL": "postgres://db.internal:5432/app",
                "API_TOKEN": "abc",
                "QUOTED": "x",
                "SINGLE": "y",
            },
        )
        self.assertTrue(report.ok, report.format())
        self.assertEqual(report.format(), "env contract: ok")

    def test_optional_key_may_be_omitted(self):
        report = check_env_contract("OPTIONAL=x\n", {})
        self.assertTrue(report.ok)

    def test_empty_optional_typed_value_is_unset(self):
        report = check_env_contract("PORT=8080 # type: int\n", {"PORT": ""})
        self.assertTrue(report.ok)

    def test_mapping_spec_accepted(self):
        specs = parse_env_example("A=1 # type: int\n")
        self.assertTrue(check_env_contract(specs, {"A": "2"}).ok)

    def test_non_string_values_coerced(self):
        report = check_env_contract("PORT=8080 # type: int\n", {"PORT": 9000})
        self.assertTrue(report.ok)

    def test_none_value_treated_as_absent(self):
        report = check_env_contract("NEEDED=\n", {"NEEDED": None})
        self.assertEqual([i.kind for i in report.issues], ["missing_required"])


class TestMissingRequired(unittest.TestCase):
    def test_missing_required_key_reported(self):
        report = check_env_contract("NEEDED=\n", {})
        self.assertFalse(report.ok)
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("missing_required", "NEEDED")])

    def test_empty_required_value_counts_as_missing(self):
        report = check_env_contract("NEEDED=\n", {"NEEDED": ""})
        self.assertEqual(report.by_kind("missing_required")[0].key, "NEEDED")

    def test_missing_required_secret_reported_without_value(self):
        report = check_env_contract("API_TOKEN= # type: secret\n", {})
        self.assertEqual(report.by_kind("missing_required")[0].key, "API_TOKEN")

    def test_missing_issues_sorted_by_name(self):
        report = check_env_contract("ZED=\nALPHA=\n", {})
        self.assertEqual([i.key for i in report.by_kind("missing_required")], ["ALPHA", "ZED"])


class TestExtraKeys(unittest.TestCase):
    def test_extra_undocumented_key_reported(self):
        report = check_env_contract("A=1\n", {"A": "1", "ROGUE": "x"})
        self.assertEqual([(i.kind, i.key) for i in report.issues], [("extra_undocumented", "ROGUE")])

    def test_extra_secret_named_key_reported_without_value(self):
        report = check_env_contract("A=1\n", {"A": "1", "LEAKED_PASSWORD": SECRET_VALUE})
        self.assertEqual(report.by_kind("extra_undocumented")[0].key, "LEAKED_PASSWORD")
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_extra_keys_sorted(self):
        report = check_env_contract("A=1\n", {"A": "1", "Z": "1", "B": "1"})
        self.assertEqual([i.key for i in report.by_kind("extra_undocumented")], ["B", "Z"])

    def test_missing_and_extra_both_reported(self):
        report = check_env_contract("NEEDED=\n", {"OTHER": "1"})
        self.assertEqual(
            [i.kind for i in report.issues],
            ["missing_required", "extra_undocumented"],
        )


class TestTypeErrors(unittest.TestCase):
    def assertTypeMismatch(self, example, value):
        report = check_env_contract(example, {"K": value})
        mismatches = report.by_kind("type_mismatch")
        self.assertEqual(len(mismatches), 1, report.format())
        self.assertEqual(mismatches[0].key, "K")
        return report

    def test_int_rejects_text(self):
        self.assertTypeMismatch("K=1 # type: int\n", "eight")

    def test_int_rejects_float(self):
        self.assertTypeMismatch("K=1 # type: int\n", "1.5")

    def test_int_accepts_signed(self):
        self.assertTrue(check_env_contract("K=1 # type: int\n", {"K": "-7"}).ok)

    def test_bool_rejects_word(self):
        self.assertTypeMismatch("K=false # type: bool\n", "maybe")

    def test_bool_accepts_all_words_case_insensitive(self):
        for word in ["true", "FALSE", "1", "0", "Yes", "no", "ON", "off"]:
            with self.subTest(word=word):
                self.assertTrue(check_env_contract("K=false # type: bool\n", {"K": word}).ok)

    def test_url_rejects_missing_scheme(self):
        self.assertTypeMismatch("K= # type: url\n", "example.com/path")

    def test_url_rejects_missing_host(self):
        self.assertTypeMismatch("K= # type: url\n", "https://")

    def test_url_rejects_whitespace(self):
        self.assertTypeMismatch("K= # type: url\n", "https://exa mple.com")

    def test_url_accepts_absolute(self):
        self.assertTrue(check_env_contract("K= # type: url\n", {"K": "https://example.com/x"}).ok)

    def test_secret_type_mismatch_is_not_a_value_check(self):
        # a non-empty secret is always a valid secret
        self.assertTrue(check_env_contract("K= # type: secret\n", {"K": SECRET_VALUE}).ok)

    def test_type_error_message_names_expected_type_only(self):
        report = self.assertTypeMismatch("K=1 # type: int\n", "not-a-number")
        self.assertIn("integer", report.format())
        self.assertNotIn("not-a-number", report.format())

    def test_sensitive_mismatch_does_not_leak_value(self):
        report = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": SECRET_VALUE})
        self.assertEqual(report.by_kind("type_mismatch")[0].key, "DB_PASSWORD")
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_str_type_never_mismatches(self):
        self.assertTrue(check_env_contract("K=abc\n", {"K": "anything at all"}).ok)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_never_in_output(self):
        report = check_env_contract("API_TOKEN= # type: secret\n", {"API_TOKEN": SECRET_VALUE})
        self.assertTrue(report.ok)
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_secret_annotated_type_error_never_leaks_value(self):
        report = check_env_contract("TOKEN_COUNT=1 # type: int\n", {"TOKEN_COUNT": SECRET_VALUE})
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_sensitive_named_extra_key_value_masked(self):
        report = check_env_contract("A=1\n", {"A": "1", "AWS_SECRET_ACCESS_KEY": SECRET_VALUE})
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_every_issue_detail_is_free_of_raw_values(self):
        candidate = {"DB_PASSWORD": SECRET_VALUE, "API_TOKEN": SECRET_VALUE, "PORT": SECRET_VALUE}
        report = check_env_contract(
            "DB_PASSWORD= \nAPI_TOKEN= # type: secret\nPORT=1 # type: int\n",
            candidate,
        )
        for issue in report.issues:
            self.assertNotIn(SECRET_VALUE, issue.detail)
            self.assertNotIn(SECRET_VALUE, issue.key)
        self.assertNotIn(SECRET_VALUE, report.format())

    def test_sensitive_name_detection(self):
        for name in ["DB_PASSWORD", "api-key", "APIKEY", "clientSecret", "GITHUB_TOKEN", "private_key", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "APP_NAME", "DEBUG", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value_hides_sensitive_and_passes_plain(self):
        self.assertEqual(mask_value("DB_PASSWORD", SECRET_VALUE), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")
        self.assertEqual(mask_value("PORT", "8080", sensitive=True), MASK)
        self.assertEqual(mask_value("DB_PASSWORD", ""), "")

    def test_format_is_deterministic(self):
        candidate = {"Z": "1", "B": "2", "API_TOKEN": SECRET_VALUE}
        spec = "NEEDED=\nAPI_TOKEN= # type: secret\n"
        first = check_env_contract(spec, candidate).format()
        second = check_env_contract(spec, dict(reversed(list(candidate.items())))).format()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
