import unittest

from repo_ready.env_contract_checker_d26o7a_081 import (
    MASK,
    ContractReport,
    EnvExampleError,
    EnvSpec,
    check_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://localhost:5432/app" # type: url
API_TOKEN=changeme # type: secret
OPTIONAL_HOST=localhost # optional
export REGION='eu-west-1'
"""

SECRET_VALUE = "s3cr3t-value-XYZ"


def valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "false",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "API_TOKEN": SECRET_VALUE,
        "REGION": "us-east-1",
    }


def specs() -> dict[str, EnvSpec]:
    return parse_env_example(EXAMPLE)


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_file_order_with_lines(self) -> None:
        parsed = specs()
        self.assertEqual(list(parsed), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "OPTIONAL_HOST", "REGION"])
        self.assertEqual(parsed["PORT"].line, 3)
        self.assertEqual(parsed["REGION"].line, 8)

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        parsed = parse_env_example("# only a comment\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(parsed), ["A"])

    def test_export_prefix_is_accepted(self) -> None:
        self.assertEqual(parse_env_example("export REGION=eu\n")["REGION"].default, "eu")

    def test_single_quoted_value_keeps_hash_and_spaces(self) -> None:
        spec = parse_env_example("GREETING='hello # world'\n")["GREETING"]
        self.assertEqual(spec.default, "hello # world")

    def test_double_quoted_value_with_escaped_quote(self) -> None:
        spec = parse_env_example('MSG="say \\"hi\\""\n')["MSG"]
        self.assertEqual(spec.default, 'say "hi"')

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("COLOR=#ffffff\n")["COLOR"].default, "")
        self.assertEqual(parse_env_example("TAG=v1#beta\n")["TAG"].default, "v1#beta")

    def test_inline_type_annotations_are_read(self) -> None:
        parsed = specs()
        self.assertEqual(parsed["PORT"].type, "int")
        self.assertEqual(parsed["DEBUG"].type, "bool")
        self.assertEqual(parsed["DATABASE_URL"].type, "url")
        self.assertEqual(parsed["API_TOKEN"].type, "secret")
        self.assertEqual(parsed["APP_NAME"].type, "str")

    def test_default_type_is_str_and_keys_are_required(self) -> None:
        self.assertEqual(parse_env_example("A=x\n")["A"].type, "str")
        self.assertTrue(parse_env_example("A=x\n")["A"].required)

    def test_optional_annotation_clears_required(self) -> None:
        self.assertFalse(specs()["OPTIONAL_HOST"].required)

    def test_secret_type_and_sensitive_names_are_secret(self) -> None:
        parsed = specs()
        self.assertTrue(parsed["API_TOKEN"].secret)
        self.assertFalse(parsed["PORT"].secret)
        self.assertTrue(parse_env_example("DB_PASSWORD=x\n")["DB_PASSWORD"].secret)

    def test_unknown_type_annotation_is_an_error(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1: unknown type annotation 'float'"):
            parse_env_example("RATE=1 # type: float\n")

    def test_malformed_line_is_an_error(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 2"):
            parse_env_example("A=1\nthis is not an assignment\n")

    def test_unterminated_quote_is_an_error(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_is_an_error(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "after quoted value"):
            parse_env_example('A="x" junk\n')

    def test_duplicate_key_is_an_error(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_parse_error_never_echoes_values(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example(f"API_TOKEN={SECRET_VALUE} # type: nope\n")
        self.assertNotIn(SECRET_VALUE, str(ctx.exception))


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_passes(self) -> None:
        report = check_contract(specs(), valid_candidate())
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "")

    def test_optional_key_may_be_absent(self) -> None:
        self.assertNotIn("OPTIONAL_HOST", valid_candidate())
        self.assertTrue(check_contract(specs(), valid_candidate()).ok)

    def test_optional_key_may_be_present(self) -> None:
        candidate = {**valid_candidate(), "OPTIONAL_HOST": "example.org"}
        self.assertTrue(check_contract(specs(), candidate).ok)

    def test_int_accepts_signed_values(self) -> None:
        self.assertTrue(check_contract(specs(), {**valid_candidate(), "PORT": "-1"}).ok)

    def test_bool_accepts_common_spellings(self) -> None:
        for value in ("true", "False", "1", "0", "yes", "NO", "on", "off"):
            with self.subTest(value=value):
                self.assertTrue(check_contract(specs(), {**valid_candidate(), "DEBUG": value}).ok)

    def test_empty_contract_and_empty_candidate_pass(self) -> None:
        self.assertTrue(check_contract({}, {}).ok)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"]
        report = check_contract(specs(), candidate)
        self.assertEqual(report.missing, ("PORT",))
        self.assertFalse(report.ok)

    def test_blank_required_value_counts_as_missing(self) -> None:
        report = check_contract(specs(), {**valid_candidate(), "APP_NAME": "   "})
        self.assertEqual(report.missing, ("APP_NAME",))

    def test_missing_secret_is_reported_by_name_only(self) -> None:
        candidate = valid_candidate()
        del candidate["API_TOKEN"]
        report = check_contract(specs(), candidate)
        self.assertEqual(report.missing, ("API_TOKEN",))
        self.assertNotIn(SECRET_VALUE, report.render())

    def test_extra_undocumented_key_is_reported(self) -> None:
        report = check_contract(specs(), {**valid_candidate(), "ZZZ_NEW": "1"})
        self.assertEqual(report.extra, ("ZZZ_NEW",))
        self.assertEqual(report.render(), "undocumented key: ZZZ_NEW")

    def test_extra_keys_are_sorted(self) -> None:
        report = check_contract(specs(), {**valid_candidate(), "B_X": "1", "A_X": "1"})
        self.assertEqual(report.extra, ("A_X", "B_X"))

    def test_extra_sensitive_key_value_is_not_printed(self) -> None:
        report = check_contract(specs(), {**valid_candidate(), "LEGACY_PASSWORD": "hunter2-raw"})
        self.assertEqual(report.extra, ("LEGACY_PASSWORD",))
        self.assertNotIn("hunter2-raw", report.render())

    def test_missing_keys_are_sorted_and_multiple(self) -> None:
        report = check_contract(specs(), {})
        self.assertEqual(report.missing, ("API_TOKEN", "APP_NAME", "DATABASE_URL", "DEBUG", "PORT", "REGION"))


class TestTypeErrors(unittest.TestCase):
    def assert_mismatch(self, key: str, value: str, expected: str) -> ContractReport:
        report = check_contract(specs(), {**valid_candidate(), key: value})
        self.assertEqual([m.name for m in report.mismatches], [key])
        self.assertEqual(report.mismatches[0].expected, expected)
        self.assertFalse(report.ok)
        return report

    def test_int_rejects_non_numeric(self) -> None:
        report = self.assert_mismatch("PORT", "8080x", "int")
        self.assertEqual(report.render(), "type mismatch: PORT expected int, got '8080x'")

    def test_int_rejects_float(self) -> None:
        self.assert_mismatch("PORT", "80.5", "int")

    def test_bool_rejects_unknown_word(self) -> None:
        self.assert_mismatch("DEBUG", "maybe", "bool")

    def test_url_requires_scheme_and_host(self) -> None:
        self.assert_mismatch("DATABASE_URL", "not a url", "url")
        self.assert_mismatch("DATABASE_URL", "localhost:5432", "url")

    def test_optional_key_with_type_still_checked_when_present(self) -> None:
        parsed = parse_env_example("RETRIES=3 # type: int # optional\n")
        self.assertFalse(parsed["RETRIES"].required)
        report = check_contract(parsed, {"RETRIES": "many"})
        self.assertEqual([m.name for m in report.mismatches], ["RETRIES"])
        self.assertTrue(check_contract(parsed, {}).ok)

    def test_secret_type_accepts_any_non_blank_value(self) -> None:
        self.assertTrue(check_contract(specs(), {**valid_candidate(), "API_TOKEN": "!!"}).ok)

    def test_multiple_mismatches_are_sorted_by_name(self) -> None:
        report = check_contract(specs(), {**valid_candidate(), "PORT": "x", "DEBUG": "y"})
        self.assertEqual([m.name for m in report.mismatches], ["DEBUG", "PORT"])

    def test_mismatch_and_missing_together(self) -> None:
        candidate = {**valid_candidate(), "PORT": "nope"}
        del candidate["APP_NAME"]
        report = check_contract(specs(), candidate)
        self.assertEqual(report.missing, ("APP_NAME",))
        self.assertEqual([m.name for m in report.mismatches], ["PORT"])
        self.assertEqual(len(report.render().splitlines()), 2)


class TestSecretMasking(unittest.TestCase):
    def test_secret_typed_mismatch_is_masked(self) -> None:
        # A secret-typed key never mismatches, so use a sensitive-named int-typed key.
        example = "DB_PASSWORD=0 # type: int\n"
        report = check_contract(parse_env_example(example), {"DB_PASSWORD": SECRET_VALUE})
        self.assertEqual(report.mismatches[0].display, MASK)
        self.assertNotIn(SECRET_VALUE, report.render())

    def test_sensitive_name_mismatch_is_masked(self) -> None:
        report = check_contract(parse_env_example("API_KEY=0 # type: url\n"), {"API_KEY": SECRET_VALUE})
        self.assertNotIn(SECRET_VALUE, report.render())
        self.assertIn(MASK, report.render())

    def test_secret_value_never_appears_in_report_repr(self) -> None:
        candidate = {**valid_candidate(), "API_TOKEN": "", "PORT": "x", "LEAK_SECRET": SECRET_VALUE}
        candidate["DB_PASSWORD"] = SECRET_VALUE
        report = check_contract(specs(), candidate)
        self.assertNotIn(SECRET_VALUE, repr(report))
        self.assertNotIn(SECRET_VALUE, report.render())

    def test_secret_default_from_template_is_not_reported(self) -> None:
        parsed = parse_env_example("API_TOKEN=template-literal-value # type: secret\nPORT=abc # type: int\n")
        report = check_contract(parsed, {"API_TOKEN": "", "PORT": "x"})
        self.assertNotIn("template-literal-value", report.render())
        self.assertNotIn("template-literal-value", repr(report))

    def test_non_secret_mismatch_value_is_shown(self) -> None:
        report = check_contract(specs(), {**valid_candidate(), "PORT": "abc"})
        self.assertIn("'abc'", report.render())

    def test_sensitive_name_detection(self) -> None:
        for name in ("API_TOKEN", "db_password", "CLIENT_SECRET", "APIKEY", "PRIVATE_KEY", "STRIPE_KEY", "ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "MONKEY_BUSINESS_MODE", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class TestRenderDeterminism(unittest.TestCase):
    def test_render_is_stable_across_runs(self) -> None:
        candidate = {"ZED": "1", "PORT": "x"}
        first = check_contract(specs(), candidate).render()
        second = check_contract(specs(), dict(reversed(list(candidate.items())))).render()
        self.assertEqual(first, second)

    def test_render_lists_missing_then_extra_then_mismatch(self) -> None:
        report = check_contract(specs(), {"PORT": "x", "ZED": "1"})
        lines = report.render().splitlines()
        self.assertTrue(lines[0].startswith("missing required key:"))
        self.assertEqual(lines[-2], "undocumented key: ZED")
        self.assertTrue(lines[-1].startswith("type mismatch: PORT"))


if __name__ == "__main__":
    unittest.main()
