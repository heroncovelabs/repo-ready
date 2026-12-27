import unittest

from repo_ready.env_contract_checker_d27o10c_131 import (
    MASK,
    EnvContractError,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # display name, optional
export PORT=8080  # type: int
DEBUG="false"  # type: bool
DATABASE_URL=  # type: url
API_TOKEN=     # type: secret
QUOTED='a # not a comment'
"""


def spec_map(text=EXAMPLE):
    return {s.key: s for s in parse_env_example(text)}


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        specs = parse_env_example("# header\n\n   # indented\nA=1\n")
        self.assertEqual([s.key for s in specs], ["A"])

    def test_export_prefix_and_whitespace(self):
        spec = spec_map()["PORT"]
        self.assertEqual(spec.example, "8080")
        self.assertEqual(spec.type, "int")

    def test_inline_comment_stripped_from_unquoted_value(self):
        self.assertEqual(spec_map()["APP_NAME"].example, "demo")
        self.assertIsNone(spec_map()["APP_NAME"].type)

    def test_quoted_value_keeps_hash_and_strips_quotes(self):
        self.assertEqual(spec_map()["QUOTED"].example, "a # not a comment")

    def test_quoted_value_with_type_annotation(self):
        spec = spec_map()["DEBUG"]
        self.assertEqual((spec.example, spec.type), ("false", "bool"))

    def test_type_annotation_parsed_for_each_supported_type(self):
        specs = spec_map(
            "A=1 # type: int\nB=x # type: BOOL\nC= # type: url\nD= # type: secret\n"
        )
        self.assertEqual(
            {k: v.type for k, v in specs.items()},
            {"A": "int", "B": "bool", "C": "url", "D": "secret"},
        )

    def test_unknown_type_annotation_rejected(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("A=1  # type: float\n")
        self.assertIn("line 1", str(ctx.exception))

    def test_empty_value_is_required_and_filled_value_is_optional(self):
        specs = spec_map()
        self.assertTrue(specs["DATABASE_URL"].required)
        self.assertFalse(specs["PORT"].required)

    def test_specs_sorted_by_key_and_carry_line_numbers(self):
        specs = parse_env_example("ZED=1\nALPHA=2\n")
        self.assertEqual([s.key for s in specs], ["ALPHA", "ZED"])
        self.assertEqual({s.key: s.line for s in specs}, {"ALPHA": 2, "ZED": 1})

    def test_malformed_line_rejected_without_leaking_content(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("OK=1\nsecret-looking-value-xyz\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("secret-looking", str(ctx.exception))

    def test_invalid_key_name_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("BAD KEY=1\n")

    def test_duplicate_key_rejected(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("duplicate", str(ctx.exception))

    def test_unterminated_quote_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops\n')


class TestValidConfigs(unittest.TestCase):
    def valid_candidate(self):
        return {
            "APP_NAME": "prod",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "postgres://db.internal/app",
            "API_TOKEN": "tok-123",
            "QUOTED": "x",
        }

    def test_valid_candidate_passes(self):
        report = check_env_contract(parse_env_example(EXAMPLE), self.valid_candidate())
        self.assertTrue(report.ok)
        self.assertEqual(render_report(report), "env contract: OK\n")

    def test_optional_keys_may_be_omitted(self):
        candidate = self.valid_candidate()
        del candidate["APP_NAME"]
        del candidate["PORT"]
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), candidate).ok)

    def test_none_values_count_as_absent(self):
        candidate = self.valid_candidate()
        candidate["APP_NAME"] = None
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertTrue(report.ok)

    def test_empty_example_and_empty_candidate_is_ok(self):
        self.assertTrue(check_env_contract((), {}).ok)

    def test_int_accepts_signed_values(self):
        for value in ("0", "-5", "+7"):
            report = check_env_contract(parse_env_example("N= # type: int\n"), {"N": value})
            self.assertTrue(report.ok, value)

    def test_bool_accepts_all_words(self):
        for value in ("1", "0", "true", "FALSE", "Yes", "off"):
            report = check_env_contract(parse_env_example("B= # type: bool\n"), {"B": value})
            self.assertTrue(report.ok, value)

    def test_url_accepts_scheme_and_path_forms(self):
        specs = parse_env_example("U= # type: url\n")
        for value in ("https://example.com", "sqlite:///tmp/app.db"):
            self.assertTrue(check_env_contract(specs, {"U": value}).ok, value)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_required_key_reported(self):
        candidate = {"PORT": "1", "DEBUG": "true", "API_TOKEN": "t"}
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual(report.missing_required, ("DATABASE_URL",))
        self.assertFalse(report.ok)

    def test_blank_required_value_counts_as_missing(self):
        candidate = {"DATABASE_URL": "   ", "API_TOKEN": "t"}
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertIn("DATABASE_URL", report.missing_required)

    def test_missing_keys_sorted(self):
        specs = parse_env_example("B=\nA=\nC=ok\n")
        report = check_env_contract(specs, {})
        self.assertEqual(report.missing_required, ("A", "B"))

    def test_extra_undocumented_key_reported(self):
        candidate = {"DATABASE_URL": "https://x.io", "API_TOKEN": "t", "ZZZ": "1", "AAA": "2"}
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual(report.extra_undocumented, ("AAA", "ZZZ"))
        self.assertFalse(report.ok)

    def test_extra_key_names_listed_in_render(self):
        report = check_env_contract((), {"UNDOCUMENTED": "v"})
        self.assertIn("extra undocumented: UNDOCUMENTED", render_report(report))

    def test_missing_key_listed_in_render(self):
        report = check_env_contract(parse_env_example("NEEDED=\n"), {})
        self.assertIn("missing required: NEEDED", render_report(report))


class TestTypeErrors(unittest.TestCase):
    def check(self, text, value):
        specs = parse_env_example(text)
        return check_env_contract(specs, {"K": value})

    def test_int_mismatch_reported(self):
        report = self.check("K=1 # type: int\n", "12x")
        self.assertEqual([i.key for i in report.type_errors], ["K"])
        self.assertEqual(report.type_errors[0].expected, "int")
        self.assertEqual(report.type_errors[0].reason, "not an integer")

    def test_bool_mismatch_reported(self):
        report = self.check("K=true # type: bool\n", "maybe")
        self.assertEqual(report.type_errors[0].reason, "not a boolean")

    def test_url_without_scheme_reported(self):
        report = self.check("K= # type: url\n", "example.com/path")
        self.assertEqual(report.type_errors[0].reason, "URL has no scheme")

    def test_url_without_host_or_path_reported(self):
        report = self.check("K= # type: url\n", "https:")
        self.assertEqual(report.type_errors[0].reason, "URL has no host or path")

    def test_secret_type_accepts_any_present_value(self):
        specs = parse_env_example("K=x # type: secret\n")
        self.assertTrue(check_env_contract(specs, {"K": "anything"}).ok)
        report = check_env_contract(specs, {"K": ""})
        self.assertEqual(report.missing_required, ())  # example value non-empty => optional
        self.assertEqual(report.type_errors, ())

    def test_untyped_key_accepts_any_string(self):
        self.assertTrue(self.check("K=x\n", "anything at all").ok)

    def test_multiple_type_errors_sorted_by_key(self):
        specs = parse_env_example("B= # type: int\nA= # type: int\n")
        report = check_env_contract(specs, {"A": "x", "B": "y"})
        self.assertEqual([i.key for i in report.type_errors], ["A", "B"])

    def test_ordinary_type_error_shows_raw_value(self):
        report = self.check("K= # type: int\n", "oops")
        self.assertEqual(report.type_errors[0].display, repr("oops"))

    def test_render_includes_type_error(self):
        report = self.check("K= # type: int\n", "oops")
        self.assertIn("type error: K expected int (not an integer)", render_report(report))


class TestSecretMasking(unittest.TestCase):
    SECRET = "s3cr3t-VALUE-9931"

    def test_secret_annotated_value_never_rendered_on_type_error(self):
        # secret type never fails on content, so force a failure via empty check path:
        # use a sensitive-named int key whose value is not an integer.
        specs = parse_env_example("DB_PASSWORD= # type: int\n")
        report = check_env_contract(specs, {"DB_PASSWORD": self.SECRET + "x"})
        rendered = render_report(report)
        self.assertNotIn(self.SECRET, rendered)
        self.assertIn(MASK, rendered)
        self.assertEqual(report.type_errors[0].display, MASK)

    def test_sensitive_named_value_masked_in_type_error(self):
        specs = parse_env_example("API_KEY= # type: url\n")
        report = check_env_contract(specs, {"API_KEY": self.SECRET})
        self.assertNotIn(self.SECRET, render_report(report))
        self.assertEqual(report.type_errors[0].display, MASK)

    def test_secret_annotation_masks_even_with_innocent_name(self):
        specs = parse_env_example("FEATURE_FLAG= # type: secret\n")
        self.assertTrue(specs[0].is_secret)
        spec = EnvSpec(key="X", example="", type="int", required=False, line=1)
        self.assertFalse(spec.is_secret)

    def test_secret_annotated_value_masked_when_other_errors_present(self):
        specs = parse_env_example("ORG_CODE= # type: secret\nN= # type: int\nGONE=\n")
        report = check_env_contract(specs, {"ORG_CODE": "hunter2", "N": "abc"})
        rendered = render_report(report)
        self.assertIn("type error: N", rendered)
        self.assertIn("missing required: GONE", rendered)
        self.assertNotIn("hunter2", rendered)
        self.assertNotIn("hunter2", repr(report))

    def test_extra_sensitive_key_name_shown_but_value_not(self):
        report = check_env_contract((), {"PRIVATE_KEY": self.SECRET})
        rendered = render_report(report)
        self.assertIn("extra undocumented: PRIVATE_KEY", rendered)
        self.assertNotIn(self.SECRET, rendered)

    def test_missing_sensitive_required_key_never_shows_value(self):
        report = check_env_contract(parse_env_example("AUTH_TOKEN=\n"), {"AUTH_TOKEN": ""})
        self.assertNotIn(self.SECRET, render_report(report))

    def test_sensitive_name_detection(self):
        for name in ("DB_PASSWORD", "api_token", "API_KEY", "STRIPE_SECRET", "SESSION_COOKIE", "KEY", "APP_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "MONKEY", "DEBUG"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_parse_error_does_not_leak_secret(self):
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example(f"API_TOKEN={self.SECRET}\nBAD LINE {self.SECRET}\n")
        self.assertNotIn(self.SECRET, str(ctx.exception))

    def test_report_has_no_raw_secret_in_any_field(self):
        specs = parse_env_example("DB_PASSWORD= # type: int\nPORT= # type: int\n")
        report = check_env_contract(specs, {"DB_PASSWORD": self.SECRET, "PORT": "p", "EXTRA_SECRET": self.SECRET})
        self.assertNotIn(self.SECRET, repr(report))
        self.assertNotIn(self.SECRET, render_report(report))


if __name__ == "__main__":
    unittest.main()
