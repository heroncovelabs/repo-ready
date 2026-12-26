import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d26o7b_018 import (
    KINDS,
    MASK,
    TYPES,
    EnvContractCheckReport,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG="false"  # type: bool
APP_NAME="Repo Ready"
API_TOKEN='abc123'  # type: secret
SESSION_KEY=s3cr3t-value
"""

GOOD = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "PORT": "8080",
    "DEBUG": "yes",
    "APP_NAME": "Other",
    "API_TOKEN": "tok-live-XYZ",
    "SESSION_KEY": "live-session-VALUE",
}


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)

    def test_names_in_template_order(self):
        self.assertEqual(
            self.spec.names(),
            ("DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN", "SESSION_KEY"),
        )

    def test_comments_and_blank_lines_skipped(self):
        self.assertNotIn("Service", self.spec.names())

    def test_inline_annotation_unquoted(self):
        self.assertEqual(self.spec.variables["DATABASE_URL"].type, "url")
        self.assertEqual(self.spec.variables["PORT"].type, "int")

    def test_annotation_after_quoted_value(self):
        self.assertEqual(self.spec.variables["DEBUG"].type, "bool")
        self.assertEqual(self.spec.variables["API_TOKEN"].type, "secret")

    def test_no_annotation_defaults_to_string(self):
        self.assertEqual(self.spec.variables["APP_NAME"].type, "string")

    def test_quoted_value_with_hash_is_not_comment(self):
        spec = parse_env_example('GREETING="hello # world"\n')
        self.assertEqual(spec.variables["GREETING"].type, "string")
        self.assertEqual(spec.variables["GREETING"].line, 1)

    def test_export_prefix_accepted(self):
        self.assertIn("DEBUG", self.spec.names())

    def test_line_numbers_recorded(self):
        self.assertEqual(self.spec.variables["DATABASE_URL"].line, 2)
        self.assertEqual(self.spec.variables["SESSION_KEY"].line, 7)

    def test_empty_template(self):
        self.assertEqual(parse_env_example("").names(), ())

    def test_unknown_annotation_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("X=1  # type: float\n")

    def test_duplicate_key_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("X=1\nX=2\n")

    def test_malformed_line_rejected_without_echoing_content(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("just some words hunter2\n")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_unterminated_quote_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('X="abc\n')

    def test_text_after_closing_quote_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('X="abc" junk\n')

    def test_spec_is_frozen(self):
        var = self.spec.variables["PORT"]
        with self.assertRaises(FrozenInstanceError):
            var.type = "string"

    def test_types_constant(self):
        self.assertEqual(TYPES, ("string", "int", "bool", "url", "secret"))


class ValidConfigTests(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)

    def test_valid_config_is_ok(self):
        report = check_env_contract(self.spec, GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_mapping_values_may_be_non_strings(self):
        candidate = dict(GOOD, PORT=8080, DEBUG=False)
        self.assertTrue(check_env_contract(self.spec, candidate).ok)

    def test_bool_spellings_accepted(self):
        for value in ("true", "FALSE", "1", "0", "Yes", "off"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(self.spec, dict(GOOD, DEBUG=value)).ok)

    def test_int_signs_accepted(self):
        for value in ("0", "-5", "+7"):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(self.spec, dict(GOOD, PORT=value)).ok)

    def test_empty_string_type_accepts_empty(self):
        self.assertTrue(check_env_contract(self.spec, dict(GOOD, APP_NAME="")).ok)

    def test_empty_template_accepts_empty_candidate(self):
        spec = parse_env_example("# nothing\n")
        self.assertTrue(check_env_contract(spec, {}).ok)


class MissingExtraTests(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)

    def test_missing_required_key_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "APP_NAME"}
        report = check_env_contract(self.spec, candidate)
        self.assertEqual(len(report.of_kind("missing")), 1)
        self.assertEqual(report.of_kind("missing")[0].variable, "APP_NAME")

    def test_each_missing_key_reported(self):
        report = check_env_contract(self.spec, {})
        self.assertEqual(
            [f.variable for f in report.of_kind("missing")],
            sorted(self.spec.names()),
        )
        self.assertEqual(report.of_kind("type"), ())

    def test_extra_undocumented_key_reported(self):
        report = check_env_contract(self.spec, dict(GOOD, ZETA="1", ALPHA="2"))
        self.assertEqual([f.variable for f in report.of_kind("extra")], ["ALPHA", "ZETA"])
        self.assertEqual(report.of_kind("missing"), ())

    def test_extra_key_is_not_masked_name_based(self):
        report = check_env_contract(self.spec, dict(GOOD, EXTRA_TOKEN="x"))
        self.assertEqual(len(report.of_kind("extra")), 1)

    def test_findings_sorted_by_kind_then_variable(self):
        candidate = dict(GOOD, PORT="abc", ZZ="1")
        del candidate["APP_NAME"]
        report = check_env_contract(self.spec, candidate)
        order = [f.kind for f in report.findings]
        self.assertEqual(order, sorted(order, key=KINDS.index))
        self.assertEqual(order, ["missing", "extra", "type"])

    def test_report_is_deterministic(self):
        candidate = {"ZZ": "1", "AA": "2", "PORT": "x"}
        first = check_env_contract(self.spec, candidate)
        second = check_env_contract(self.spec, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first.render(), second.render())


class TypeErrorTests(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)

    def _type_findings(self, **overrides):
        report = check_env_contract(self.spec, dict(GOOD, **overrides))
        return {f.variable: f for f in report.of_kind("type")}

    def test_int_rejects_text(self):
        self.assertIn("PORT", self._type_findings(PORT="eighty"))

    def test_int_rejects_float(self):
        self.assertIn("PORT", self._type_findings(PORT="80.5"))

    def test_bool_rejects_other_words(self):
        self.assertIn("DEBUG", self._type_findings(DEBUG="maybe"))

    def test_url_rejects_missing_scheme(self):
        self.assertIn("DATABASE_URL", self._type_findings(DATABASE_URL="db.internal:5432"))

    def test_url_rejects_missing_host(self):
        self.assertIn("DATABASE_URL", self._type_findings(DATABASE_URL="postgres:///app"))

    def test_secret_rejects_empty(self):
        self.assertIn("API_TOKEN", self._type_findings(API_TOKEN=""))

    def test_none_value_fails_typed_check(self):
        self.assertIn("PORT", self._type_findings(PORT=None))

    def test_type_finding_names_declared_type(self):
        finding = self._type_findings(PORT="x")["PORT"]
        self.assertIn("declared type int", finding.message)
        self.assertEqual(finding.kind, "type")

    def test_multiple_type_errors_reported_in_name_order(self):
        report = check_env_contract(
            self.spec, dict(GOOD, PORT="x", DEBUG="maybe", DATABASE_URL="nope")
        )
        self.assertEqual(
            [f.variable for f in report.of_kind("type")],
            ["DATABASE_URL", "DEBUG", "PORT"],
        )

    def test_render_lists_each_finding(self):
        report = check_env_contract(self.spec, dict(GOOD, PORT="x"))
        self.assertEqual(report.render().count("\n"), 0)
        self.assertTrue(report.render().startswith("[type] PORT:"))


class MaskingTests(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)

    def test_sensitive_name_tokens(self):
        for name in ("DB_PASSWORD", "api_token", "PRIVATE_KEY", "SESSION_KEY", "CLIENT_SECRET"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_non_sensitive_names(self):
        for name in ("PORT", "MONKEY_COUNT", "DATABASE_URL", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_type_value_masked_in_type_error(self):
        report = check_env_contract(self.spec, dict(GOOD, API_TOKEN=""))
        self.assertNotIn("tok-live", report.render())
        self.assertIn(MASK, report.render())

    def test_sensitive_named_value_masked_in_type_error(self):
        spec = parse_env_example("DB_PASSWORD=x  # type: int\n")
        report = check_env_contract(spec, {"DB_PASSWORD": "hunter2-raw"})
        rendered = report.render()
        self.assertNotIn("hunter2-raw", rendered)
        self.assertIn(MASK, rendered)

    def test_sensitive_value_never_in_findings(self):
        spec = parse_env_example("API_KEY=example-key\nPORT=1  # type: int\n")
        report = check_env_contract(spec, {"API_KEY": "", "PORT": "pw-leak", "EXTRA_SECRET": "leakme"})
        blob = repr(report) + report.render()
        self.assertNotIn("leakme", blob)
        self.assertNotIn("example-key", blob)

    def test_template_example_value_never_echoed(self):
        report = check_env_contract(self.spec, {})
        self.assertNotIn("s3cr3t-value", repr(report))
        self.assertNotIn("abc123", repr(report))

    def test_non_sensitive_value_shown_in_type_error(self):
        report = check_env_contract(self.spec, dict(GOOD, PORT="eighty"))
        self.assertIn("'eighty'", report.render())

    def test_mask_value_helper(self):
        spec = parse_env_example("TOKEN_VALUE=a  # type: secret\nPLAIN=b\n")
        self.assertEqual(mask_value(spec.variables["TOKEN_VALUE"], "raw"), MASK)
        self.assertEqual(mask_value(spec.variables["PLAIN"], "raw"), "'raw'")
        self.assertEqual(mask_value("DB_PASSWORD", "raw"), MASK)

    def test_empty_report_render(self):
        self.assertEqual(EnvContractCheckReport().render(), "env contract OK")


if __name__ == "__main__":
    unittest.main()
