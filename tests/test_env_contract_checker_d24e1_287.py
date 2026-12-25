import unittest

from repo_ready.env_contract_checker_d24e1_287 import (
    MASK,
    EnvCheckFinding,
    EnvCheckReport,
    EnvVar,
    check_env,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """
# Application settings
APP_NAME=demo  # type: string
PORT=8000 # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://db.internal/app' # type: url
API_TOKEN=
export LOG_LEVEL="info"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "false",
    "DATABASE_URL": "postgres://db.internal/app",
    "API_TOKEN": "s3cr3t-value",
    "LOG_LEVEL": "info",
}


class ParseTests(unittest.TestCase):
    def test_parses_names_types_and_lines(self):
        variables = parse_env_example(TEMPLATE)
        self.assertEqual(sorted(variables), ["API_TOKEN", "APP_NAME", "DATABASE_URL", "DEBUG", "LOG_LEVEL", "PORT"])
        self.assertEqual(variables["PORT"], EnvVar(name="PORT", type="int", secret=False, line=4))
        self.assertEqual(variables["DEBUG"].type, "bool")
        self.assertEqual(variables["DATABASE_URL"].type, "url")
        self.assertEqual(variables["LOG_LEVEL"].type, "string")
        self.assertEqual(variables["LOG_LEVEL"].line, 8)

    def test_comments_and_blank_lines_are_skipped(self):
        self.assertEqual(parse_env_example("# only a comment\n\n   \n"), {})

    def test_empty_template(self):
        self.assertEqual(parse_env_example(""), {})

    def test_quoted_values_with_escapes_and_hash(self):
        variables = parse_env_example('A="x # not a comment" # type: string\nB=\'it\\n\'\nC="say \\"hi\\""\n')
        self.assertEqual(variables["A"].type, "string")
        self.assertIn("B", variables)
        self.assertIn("C", variables)

    def test_unquoted_value_ends_at_inline_comment(self):
        variables = parse_env_example("N=5 # type: int\n")
        self.assertEqual(variables["N"].type, "int")

    def test_type_annotation_is_case_insensitive(self):
        self.assertEqual(parse_env_example("N=5 # TYPE: INT\n")["N"].type, "int")

    def test_secret_annotation_marks_secret(self):
        variables = parse_env_example("PLAIN=abc # type: secret\n")
        self.assertEqual(variables["PLAIN"].type, "secret")
        self.assertTrue(variables["PLAIN"].secret)

    def test_sensitive_name_is_secret_without_annotation(self):
        self.assertTrue(parse_env_example("DB_PASSWORD=x\n")["DB_PASSWORD"].secret)
        self.assertFalse(parse_env_example("PORT=1\n")["PORT"].secret)

    def test_first_definition_wins(self):
        variables = parse_env_example("A=1 # type: int\nA=two\n")
        self.assertEqual(variables["A"].type, "int")
        self.assertEqual(variables["A"].line, 1)

    def test_malformed_line_raises(self):
        with self.assertRaisesRegex(ValueError, "line 1: malformed"):
            parse_env_example("just words\n")

    def test_bad_name_raises(self):
        with self.assertRaises(ValueError):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_raises(self):
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')

    def test_unknown_type_annotation_raises(self):
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("A=1 # type: float\n")

    def test_non_string_template_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_env_example(None)


class CheckValidTests(unittest.TestCase):
    def test_valid_config_is_ok(self):
        report = check_env(TEMPLATE, VALID)
        self.assertIsInstance(report, EnvCheckReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_non_string_candidate_values_are_accepted(self):
        candidate = dict(VALID, PORT=8000, DEBUG=False)
        self.assertTrue(check_env(TEMPLATE, candidate).ok)

    def test_bool_type_accepts_common_spellings(self):
        for spelling in ("TRUE", "0", "yes", "Off"):
            self.assertTrue(check_env(TEMPLATE, dict(VALID, DEBUG=spelling)).ok, spelling)

    def test_int_accepts_signs(self):
        self.assertTrue(check_env(TEMPLATE, dict(VALID, PORT="-3")).ok)
        self.assertTrue(check_env(TEMPLATE, dict(VALID, PORT="+3")).ok)

    def test_empty_template_and_empty_candidate_is_ok(self):
        self.assertTrue(check_env("", {}).ok)


class MissingExtraTests(unittest.TestCase):
    def test_missing_keys_reported(self):
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "LOG_LEVEL")}
        report = check_env(TEMPLATE, candidate)
        kinds = [(f.kind, f.variable) for f in report.findings]
        self.assertEqual(kinds, [("missing", "LOG_LEVEL"), ("missing", "PORT")])
        self.assertFalse(report.ok)

    def test_none_value_counts_as_missing(self):
        report = check_env(TEMPLATE, dict(VALID, PORT=None))
        self.assertEqual([f.kind for f in report.findings], ["missing"])

    def test_extra_keys_reported_sorted(self):
        report = check_env(TEMPLATE, dict(VALID, ZED="1", ALPHA="2"))
        self.assertEqual([(f.kind, f.variable) for f in report.findings], [("extra", "ALPHA"), ("extra", "ZED")])

    def test_findings_sorted_by_kind_order(self):
        candidate = dict(VALID, ZED="1", PORT="abc")
        del candidate["APP_NAME"]
        report = check_env(TEMPLATE, candidate)
        self.assertEqual([f.kind for f in report.findings], ["missing", "extra", "type"])

    def test_empty_string_for_required_key_is_present(self):
        report = check_env(TEMPLATE, dict(VALID, APP_NAME=""))
        self.assertTrue(report.ok)


class TypeErrorTests(unittest.TestCase):
    def test_int_mismatch(self):
        report = check_env(TEMPLATE, dict(VALID, PORT="eighty"))
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertIsInstance(finding, EnvCheckFinding)
        self.assertEqual((finding.kind, finding.variable), ("type", "PORT"))
        self.assertIn("valid int", finding.message)
        self.assertIn("'eighty'", finding.message)

    def test_bool_mismatch(self):
        report = check_env(TEMPLATE, dict(VALID, DEBUG="maybe"))
        self.assertEqual([f.variable for f in report.findings], ["DEBUG"])

    def test_url_mismatch(self):
        for bad in ("not a url", "/relative/path", "http://"):
            report = check_env(TEMPLATE, dict(VALID, DATABASE_URL=bad))
            self.assertEqual([f.kind for f in report.findings], ["type"], bad)

    def test_secret_empty_is_type_error(self):
        report = check_env("TOKEN_ID=x # type: secret\n", {"TOKEN_ID": "   "})
        self.assertEqual([f.kind for f in report.findings], ["type"])
        self.assertIn(MASK, report.findings[0].message)

    def test_empty_int_is_type_error(self):
        report = check_env(TEMPLATE, dict(VALID, PORT=""))
        self.assertEqual([f.kind for f in report.findings], ["type"])

    def test_invalid_candidate_type_raises(self):
        with self.assertRaises(TypeError):
            check_env(TEMPLATE, ["PORT", "8000"])


class SecretMaskingTests(unittest.TestCase):
    SECRET = "hunter2-very-secret"

    def test_mask_value_hides_input(self):
        self.assertEqual(mask_value(self.SECRET), MASK)
        self.assertEqual(mask_value(""), MASK)

    def test_sensitive_name_detection(self):
        for name in ("API_KEY", "DB_PASSWORD", "AUTH_HEADER", "SESSION_TOKEN", "CLIENT_SECRET", "PRIVATE_URL"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_value_never_in_type_message(self):
        template = "API_TOKEN=x # type: int\n"
        report = check_env(template, {"API_TOKEN": self.SECRET})
        self.assertEqual(len(report.findings), 1)
        self.assertNotIn(self.SECRET, report.findings[0].message)
        self.assertIn(MASK, report.findings[0].message)

    def test_sensitive_named_value_masked_even_without_annotation(self):
        template = "DB_PASSWORD=x # type: int\n"
        report = check_env(template, {"DB_PASSWORD": self.SECRET})
        self.assertNotIn(self.SECRET, report.findings[0].message)

    def test_secret_annotation_masks_value_on_type_error(self):
        template = "TOKEN_ID=x # type: secret\nCOUNT=1 # type: int\n"
        report = check_env(template, {"TOKEN_ID": self.SECRET, "COUNT": "abc"})
        self.assertEqual([f.variable for f in report.findings], ["COUNT"])
        self.assertNotIn(self.SECRET, repr(report))
        report = check_env("TOKEN_ID=x # type: secret\n", {"TOKEN_ID": "  "})
        self.assertNotIn(self.SECRET, repr(report))

    def test_no_raw_secret_in_any_finding(self):
        template = "DB_PASSWORD=x\nAPI_KEY=y # type: url\nPORT=1 # type: int\n"
        candidate = {
            "DB_PASSWORD": self.SECRET,
            "API_KEY": self.SECRET,
            "PORT": "abc",
            "EXTRA_TOKEN": self.SECRET,
        }
        report = check_env(template, candidate)
        self.assertFalse(report.ok)
        for finding in report.findings:
            self.assertNotIn(self.SECRET, finding.message)
            self.assertNotIn(self.SECRET, repr(finding))
        self.assertNotIn(self.SECRET, repr(report))

    def test_non_sensitive_value_is_shown_in_type_error(self):
        report = check_env("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.findings[0].message)


if __name__ == "__main__":
    unittest.main()
