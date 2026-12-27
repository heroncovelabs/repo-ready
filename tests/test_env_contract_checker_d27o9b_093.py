import unittest

from repo_ready.env_contract_checker_d27o9b_093 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
export PORT=8000 # type: int
DEBUG="false" # type: bool
DATABASE_URL=
  CACHE_URL='https://cache.example.com' # type: url
API_KEY=changeme # type: secret
REQUIRED_TOKEN= # type: secret
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db/app",
    "CACHE_URL": "redis://cache:6379",
    "API_KEY": "abc123",
    "REQUIRED_TOKEN": "tok-xyz",
}


def _vars():
    return parse_env_example(TEMPLATE)


def _kinds(report):
    return [(f.kind, f.name) for f in report.findings]


class TestParseEnvExample(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        names = [v.name for v in _vars()]
        self.assertEqual(names, ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "CACHE_URL", "API_KEY", "REQUIRED_TOKEN"])

    def test_export_prefix_is_accepted(self):
        var = {v.name: v for v in _vars()}["PORT"]
        self.assertEqual(var.default, "8000")

    def test_double_quoted_value_is_unquoted(self):
        var = {v.name: v for v in _vars()}["DEBUG"]
        self.assertEqual(var.default, "false")
        self.assertEqual(var.type, "bool")

    def test_single_quoted_value_with_inline_type_annotation(self):
        var = {v.name: v for v in _vars()}["CACHE_URL"]
        self.assertEqual(var.default, "https://cache.example.com")
        self.assertEqual(var.type, "url")

    def test_type_annotation_int(self):
        self.assertEqual({v.name: v for v in _vars()}["PORT"].type, "int")

    def test_type_annotation_secret_marks_secret(self):
        self.assertTrue({v.name: v for v in _vars()}["API_KEY"].secret)

    def test_unannotated_plain_variable_has_no_type_or_secret(self):
        var = {v.name: v for v in _vars()}["APP_NAME"]
        self.assertIsNone(var.type)
        self.assertFalse(var.secret)

    def test_empty_value_is_required_and_filled_value_is_optional(self):
        by_name = {v.name: v for v in _vars()}
        self.assertTrue(by_name["DATABASE_URL"].required)
        self.assertFalse(by_name["APP_NAME"].required)

    def test_sensitive_name_is_secret_without_annotation(self):
        var = parse_env_example("DB_PASSWORD=\n")[0]
        self.assertTrue(var.secret)
        self.assertIsNone(var.type)

    def test_hash_without_space_is_part_of_value(self):
        var = parse_env_example("COLOR=a#fff\n")[0]
        self.assertEqual(var.default, "a#fff")

    def test_unknown_type_annotation_raises(self):
        with self.assertRaises(ValueError):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_line_raises_with_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot a pair\n")

    def test_duplicate_key_raises(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_raises(self):
        with self.assertRaises(ValueError):
            parse_env_example('A="oops\n')


class TestCheckContract(unittest.TestCase):
    def test_valid_config_is_ok(self):
        report = check_env_contract(_vars(), VALID)
        self.assertTrue(report.ok)
        self.assertEqual(render_report(report), "env contract: ok")

    def test_missing_required_key_is_reported(self):
        candidate = dict(VALID)
        del candidate["DATABASE_URL"]
        self.assertEqual(_kinds(check_env_contract(_vars(), candidate)), [("missing", "DATABASE_URL")])

    def test_empty_required_value_counts_as_missing(self):
        candidate = dict(VALID, REQUIRED_TOKEN="")
        self.assertEqual(_kinds(check_env_contract(_vars(), candidate)), [("missing", "REQUIRED_TOKEN")])

    def test_missing_optional_key_is_accepted(self):
        candidate = dict(VALID)
        del candidate["APP_NAME"]
        self.assertTrue(check_env_contract(_vars(), candidate).ok)

    def test_extra_undocumented_key_is_reported(self):
        candidate = dict(VALID, UNDOCUMENTED="x")
        self.assertEqual(_kinds(check_env_contract(_vars(), candidate)), [("extra", "UNDOCUMENTED")])

    def test_extra_key_does_not_show_its_value(self):
        candidate = dict(VALID, UNDOCUMENTED="plain-visible-value")
        self.assertNotIn("plain-visible-value", render_report(check_env_contract(_vars(), candidate)))

    def test_int_type_mismatch_is_reported(self):
        candidate = dict(VALID, PORT="eighty")
        report = check_env_contract(_vars(), candidate)
        self.assertEqual(_kinds(report), [("type", "PORT")])
        self.assertEqual(report.findings[0].shown, "eighty")

    def test_bool_type_mismatch_is_reported(self):
        candidate = dict(VALID, DEBUG="maybe")
        self.assertEqual(_kinds(check_env_contract(_vars(), candidate)), [("type", "DEBUG")])

    def test_url_type_mismatch_is_reported(self):
        candidate = dict(VALID, CACHE_URL="not a url")
        self.assertEqual(_kinds(check_env_contract(_vars(), candidate)), [("type", "CACHE_URL")])

    def test_url_with_bad_port_is_reported(self):
        candidate = dict(VALID, CACHE_URL="redis://cache:notaport")
        self.assertEqual(_kinds(check_env_contract(_vars(), candidate)), [("type", "CACHE_URL")])

    def test_empty_optional_typed_value_is_not_a_type_error(self):
        candidate = dict(VALID, PORT="")
        self.assertTrue(check_env_contract(_vars(), candidate).ok)

    def test_findings_are_sorted_deterministically(self):
        candidate = {"ZZZ": "1", "PORT": "x", "DEBUG": "maybe"}
        report = check_env_contract(_vars(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("missing", "DATABASE_URL"),
                ("type", "DEBUG"),
                ("type", "PORT"),
                ("missing", "REQUIRED_TOKEN"),
                ("extra", "ZZZ"),
            ],
        )

    def test_non_string_candidate_value_raises(self):
        with self.assertRaises(TypeError):
            check_env_contract(_vars(), dict(VALID, PORT=8000))


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_name_detection(self):
        for name in ("DB_PASSWORD", "api_key", "SECRET_KEY", "GITHUB_TOKEN", "AWS_ACCESS_KEY_ID", "PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        self.assertFalse(is_sensitive_name("APP_NAME"))

    def test_mask_value_hides_secret_types(self):
        self.assertEqual(mask_value("API_KEY", "secret", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "url", "https://x"), MASK)

    def test_mask_value_hides_sensitive_names_even_for_int(self):
        self.assertEqual(mask_value("DB_PASSWORD", "int", "12345"), MASK)

    def test_mask_value_shows_plain_int_and_bool(self):
        self.assertEqual(mask_value("PORT", "int", "8000"), "8000")
        self.assertEqual(mask_value("DEBUG", "bool", "true"), "true")

    def test_secret_type_mismatch_never_shows_raw_value(self):
        # An empty required secret is reported as missing without showing any value.
        template = parse_env_example("SIGNING= # type: secret\n")
        report = check_env_contract(template, {"SIGNING": ""})
        self.assertEqual(_kinds(report), [("missing", "SIGNING")])

    def test_sensitive_int_mismatch_is_masked(self):
        template = parse_env_example("DB_PASSWORD= # type: int\n")
        report = check_env_contract(template, {"DB_PASSWORD": "hunter2-not-int"})
        self.assertEqual(_kinds(report), [("type", "DB_PASSWORD")])
        self.assertEqual(report.findings[0].shown, MASK)
        self.assertNotIn("hunter2", render_report(report))

    def test_annotated_secret_url_mismatch_is_masked(self):
        template = parse_env_example("DSN= # type: secret\n")
        report = check_env_contract(template, {"DSN": ""})
        self.assertNotIn("postgres", render_report(report))

    def test_raw_secret_values_never_appear_in_any_diagnostic(self):
        template = parse_env_example(
            "API_KEY=changeme # type: secret\nDB_PASSWORD= # type: int\nPORT=1 # type: int\nHOST_TOKEN= # type: url\n"
        )
        candidate = {
            "API_KEY": "",
            "DB_PASSWORD": "sk-raw-secret-99",
            "PORT": "abc",
            "HOST_TOKEN_OLD": "x",
            "HOST_TOKEN": "https://user:raw-secret-pass@host",
            "EXTRA_SECRET": "raw-extra-secret",
        }
        text = render_report(check_env_contract(template, candidate))
        for raw in ("raw-secret-pass", "raw-extra-secret", "changeme"):
            self.assertNotIn(raw, text)
        self.assertIn(MASK, text)

    def test_template_default_of_secret_is_not_shown(self):
        template = parse_env_example("API_KEY=changeme-default # type: secret\n")
        report = check_env_contract(template, {"API_KEY": "1"})
        self.assertNotIn("changeme-default", render_report(report))


if __name__ == "__main__":
    unittest.main()
