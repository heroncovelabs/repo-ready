import unittest

from repo_ready.env_contract_checker_d25o5_166 import (
    MASK,
    EnvContractError,
    check_env,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL=https://db.example.test/app # type: url
API_TOKEN= # type: secret
DB_PASSWORD=
"""


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        variables = parse_env_example("# only a comment\n\n   \n# another\nA=1\n")
        self.assertEqual(list(variables), ["A"])

    def test_export_prefix_is_accepted(self) -> None:
        variables = parse_env_example("export PORT=8080\n")
        self.assertEqual(variables["PORT"].default, "8080")

    def test_double_quoted_value_keeps_hash_and_spaces(self) -> None:
        variables = parse_env_example('GREETING="hello # world"\n')
        self.assertEqual(variables["GREETING"].default, "hello # world")

    def test_single_quoted_value(self) -> None:
        variables = parse_env_example("NAME='a b'\n")
        self.assertEqual(variables["NAME"].default, "a b")

    def test_quoted_value_with_trailing_comment_annotation(self) -> None:
        variables = parse_env_example('PORT="8080"  # type: int\n')
        self.assertEqual(variables["PORT"].default, "8080")
        self.assertEqual(variables["PORT"].type, "int")

    def test_inline_type_annotations_are_read(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertEqual(variables["PORT"].type, "int")
        self.assertEqual(variables["DEBUG"].type, "bool")
        self.assertEqual(variables["DATABASE_URL"].type, "url")
        self.assertEqual(variables["API_TOKEN"].type, "secret")

    def test_annotation_is_case_insensitive(self) -> None:
        variables = parse_env_example("PORT=1  # Type: INT\n")
        self.assertEqual(variables["PORT"].type, "int")

    def test_unannotated_variable_defaults_to_str(self) -> None:
        variables = parse_env_example("APP_NAME=demo\n")
        self.assertEqual(variables["APP_NAME"].type, "str")

    def test_empty_default_is_required(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertTrue(variables["DB_PASSWORD"].required)
        self.assertFalse(variables["APP_NAME"].required)

    def test_line_numbers_are_recorded(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertEqual(variables["APP_NAME"].line, 2)
        self.assertEqual(variables["DB_PASSWORD"].line, 7)

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unknown type annotation"):
            parse_env_example("PORT=1  # type: float\n")

    def test_line_without_equals_is_rejected_without_content(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("A=1\nsecret-looking-value\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("secret-looking-value", str(ctx.exception))

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_text_after_quoted_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "after quoted value"):
            parse_env_example('A="x" junk\n')

    def test_invalid_key_name_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=value\n")


class TestValidConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_candidate_has_no_findings(self) -> None:
        candidate = {
            "APP_NAME": "demo",
            "PORT": "8080",
            "DEBUG": "yes",
            "DATABASE_URL": "https://db.example.test/app",
            "API_TOKEN": "tok-123",
            "DB_PASSWORD": "pw",
        }
        report = check_env(self.contract, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(render_report(report), "env contract: ok")

    def test_optional_variable_may_be_omitted(self) -> None:
        candidate = {"API_TOKEN": "t", "DB_PASSWORD": "p"}
        self.assertTrue(check_env(self.contract, candidate).ok)

    def test_empty_optional_value_skips_type_check(self) -> None:
        candidate = {"PORT": "", "API_TOKEN": "t", "DB_PASSWORD": "p"}
        self.assertTrue(check_env(self.contract, candidate).ok)

    def test_empty_contract_accepts_empty_candidate(self) -> None:
        self.assertTrue(check_env({}, {}).ok)


class TestMissingKeys(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_missing_required_key_is_reported(self) -> None:
        report = check_env(self.contract, {"API_TOKEN": "t"})
        kinds = [(f.kind, f.name) for f in report.findings]
        self.assertEqual(kinds, [("missing", "DB_PASSWORD")])
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env(self.contract, {"API_TOKEN": "t", "DB_PASSWORD": ""})
        self.assertEqual([(f.kind, f.name) for f in report.findings], [("missing", "DB_PASSWORD")])

    def test_extra_undocumented_key_is_reported(self) -> None:
        candidate = {"API_TOKEN": "t", "DB_PASSWORD": "p", "UNKNOWN_FLAG": "1"}
        report = check_env(self.contract, candidate)
        self.assertEqual([(f.kind, f.name) for f in report.findings], [("extra", "UNKNOWN_FLAG")])

    def test_extra_key_detail_does_not_include_value(self) -> None:
        candidate = {"API_TOKEN": "t", "DB_PASSWORD": "p", "SCRATCH": "visible-value-xyz"}
        text = render_report(check_env(self.contract, candidate))
        self.assertIn("SCRATCH", text)
        self.assertNotIn("visible-value-xyz", text)

    def test_findings_are_sorted_deterministically(self) -> None:
        candidate = {"Z_EXTRA": "1", "A_EXTRA": "1", "PORT": "x"}
        report = check_env(self.contract, candidate)
        self.assertEqual(
            [(f.kind, f.name) for f in report.findings],
            [
                ("missing", "API_TOKEN"),
                ("missing", "DB_PASSWORD"),
                ("extra", "A_EXTRA"),
                ("extra", "Z_EXTRA"),
                ("type", "PORT"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)
        self.base = {"API_TOKEN": "t", "DB_PASSWORD": "p"}

    def _type_findings(self, **overrides: str):
        candidate = {**self.base, **overrides}
        return [f for f in check_env(self.contract, candidate).findings if f.kind == "type"]

    def test_int_rejects_non_numeric(self) -> None:
        findings = self._type_findings(PORT="80a")
        self.assertEqual([f.name for f in findings], ["PORT"])
        self.assertIn("expected int", findings[0].detail)

    def test_int_accepts_signed_integers(self) -> None:
        self.assertEqual(self._type_findings(PORT="-5"), [])
        self.assertEqual(self._type_findings(PORT="+7"), [])

    def test_int_rejects_float(self) -> None:
        self.assertEqual(len(self._type_findings(PORT="1.5")), 1)

    def test_bool_rejects_unknown_word(self) -> None:
        findings = self._type_findings(DEBUG="maybe")
        self.assertEqual([f.name for f in findings], ["DEBUG"])
        self.assertIn("expected bool", findings[0].detail)

    def test_bool_accepts_all_documented_spellings(self) -> None:
        for value in ("true", "FALSE", "1", "0", "yes", "No", "on", "OFF"):
            with self.subTest(value=value):
                self.assertEqual(self._type_findings(DEBUG=value), [])

    def test_url_rejects_missing_scheme(self) -> None:
        findings = self._type_findings(DATABASE_URL="db.example.test/app")
        self.assertEqual([f.name for f in findings], ["DATABASE_URL"])
        self.assertIn("expected http(s) url", findings[0].detail)

    def test_url_rejects_non_http_scheme(self) -> None:
        self.assertEqual(len(self._type_findings(DATABASE_URL="ftp://host/x")), 1)

    def test_url_rejects_missing_host(self) -> None:
        self.assertEqual(len(self._type_findings(DATABASE_URL="https://")), 1)

    def test_str_and_secret_types_are_not_checked(self) -> None:
        self.assertEqual(self._type_findings(APP_NAME="anything goes", API_TOKEN="x y z"), [])

    def test_type_error_on_plain_value_shows_value(self) -> None:
        findings = self._type_findings(PORT="oops")
        self.assertIn("oops", findings[0].detail)

    def test_secret_annotated_value_is_not_rendered_in_any_finding(self) -> None:
        contract = parse_env_example("LICENSE_BLOB=  # type: secret\nPORT=1  # type: int\n")
        report = check_env(contract, {"LICENSE_BLOB": "lic-raw-999", "PORT": "x", "OTHER": "1"})
        self.assertEqual(sorted(f.kind for f in report.findings), ["extra", "type"])
        self.assertNotIn("lic-raw-999", render_report(report))

    def test_type_error_on_sensitive_named_int_is_masked(self) -> None:
        contract = parse_env_example("DB_TOKEN=1  # type: int\n")
        report = check_env(contract, {"DB_TOKEN": "abc-raw-value"})
        self.assertEqual([f.kind for f in report.findings], ["type"])
        self.assertNotIn("abc-raw-value", render_report(report))
        self.assertIn(MASK, render_report(report))


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_masked_in_type_error(self) -> None:
        contract = parse_env_example("LICENSE_KEY=  # type: secret\nPORT=1  # type: int\n")
        self.assertEqual(contract["LICENSE_KEY"].type, "secret")
        report = check_env(contract, {"LICENSE_KEY": "lic-raw-999", "PORT": "x"})
        text = render_report(report)
        self.assertNotIn("lic-raw-999", text)

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_token", "CLIENT_SECRET", "STRIPE_API_KEY", "PRIVATE_KEY", "AWS_ACCESS_KEY", "DB_CREDENTIAL"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_plain_names_are_not_sensitive(self) -> None:
        for name in ("PORT", "APP_NAME", "DATABASE_URL", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value_hides_sensitive_and_passes_plain(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")

    def test_mask_value_explicit_secret_flag_overrides_name(self) -> None:
        self.assertEqual(mask_value("PORT", "8080", secret=True), MASK)

    def test_mask_is_fixed_length(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "a"), mask_value("API_TOKEN", "a" * 40))

    def test_sensitive_missing_key_never_leaks_value_in_report(self) -> None:
        contract = parse_env_example("DB_PASSWORD=\n")
        report = check_env(contract, {"DB_PASSWORD": ""})
        self.assertEqual([f.kind for f in report.findings], ["missing"])
        self.assertNotIn("DB_PASSWORD=", render_report(report))

    def test_sensitive_value_in_extra_key_is_not_rendered(self) -> None:
        contract = parse_env_example("PORT=1\n")
        report = check_env(contract, {"PORT": "1", "GITHUB_TOKEN": "ghp-raw-secret"})
        text = render_report(report)
        self.assertIn("GITHUB_TOKEN", text)
        self.assertNotIn("ghp-raw-secret", text)

    def test_secret_default_in_example_is_not_rendered(self) -> None:
        contract = parse_env_example("API_TOKEN=default-raw-token  # type: secret\nPORT=1  # type: int\n")
        report = check_env(contract, {"API_TOKEN": "x", "PORT": "bad"})
        text = render_report(report)
        self.assertNotIn("default-raw-token", text)

    def test_no_raw_secret_in_full_report(self) -> None:
        contract = parse_env_example(EXAMPLE)
        candidate = {
            "PORT": "port-raw",
            "DEBUG": "dbg-raw",
            "DATABASE_URL": "not-a-url-raw-secret",
            "API_TOKEN": "tok-raw-abc",
            "DB_PASSWORD": "pw-raw-xyz",
            "EXTRA_SECRET": "extra-raw-qqq",
        }
        text = render_report(check_env(contract, candidate))
        for raw in ("tok-raw-abc", "pw-raw-xyz", "extra-raw-qqq"):
            self.assertNotIn(raw, text)
        self.assertIn("not-a-url-raw-secret", text)


class TestRenderReport(unittest.TestCase):
    def test_render_lists_each_problem(self) -> None:
        contract = parse_env_example(EXAMPLE)
        text = render_report(check_env(contract, {"PORT": "x", "EXTRA": "1"}))
        self.assertTrue(text.startswith("env contract: 4 problem(s)"))
        self.assertIn("- [missing] API_TOKEN", text)
        self.assertIn("- [extra] EXTRA", text)
        self.assertIn("- [type] PORT", text)


if __name__ == "__main__":
    unittest.main()
