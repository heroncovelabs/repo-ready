import unittest

from repo_ready.env_contract_checker_d25o4_118 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo  # display name
export PORT="8080" # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://user:pw@db:5432/app" # type: url
API_KEY= # type: secret
QUOTED='hello # not a comment'
"""


def specs_by_name(text=EXAMPLE):
    return {s.name: s for s in parse_env_example(text)}


def valid_candidate():
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "false",
        "DATABASE_URL": "postgres://user:pw@db:5432/app",
        "API_KEY": "abc123",
        "QUOTED": "hello # not a comment",
    }


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self):
        names = [s.name for s in parse_env_example("# c\n\n  # indented\nA=1\n")]
        self.assertEqual(names, ["A"])

    def test_export_prefix_is_accepted(self):
        self.assertEqual(specs_by_name()["PORT"].type, "int")

    def test_double_quoted_value_with_inline_annotation(self):
        spec = specs_by_name()["PORT"]
        self.assertEqual((spec.type, spec.line), ("int", 3))

    def test_single_quoted_value_keeps_hash(self):
        self.assertEqual(specs_by_name()["QUOTED"].type, "string")

    def test_unquoted_inline_comment_is_stripped_from_value(self):
        # value parsing must not leak the comment into the type or name
        self.assertEqual(specs_by_name()["APP_NAME"].type, "string")

    def test_type_annotations_are_recognised(self):
        specs = specs_by_name()
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_KEY"].type, "secret")

    def test_annotation_is_case_insensitive(self):
        self.assertEqual(parse_env_example("A=1 # TYPE: INT\n")[0].type, "int")

    def test_unannotated_key_defaults_to_string(self):
        self.assertEqual(specs_by_name()["APP_NAME"].type, "string")

    def test_unknown_annotation_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1 # type: float\n")

    def test_line_without_assignment_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("NOT A DEFINITION\n")

    def test_invalid_name_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="oops\n')

    def test_parse_error_does_not_echo_line_contents(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example('A=1\nsecretline-XYZ\n')
        self.assertNotIn("XYZ", str(ctx.exception))
        self.assertIn("line 2", str(ctx.exception))


class ValidConfigTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self):
        report = check_env_contract(parse_env_example(EXAMPLE), valid_candidate())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_render_ok(self):
        report = check_env_contract(parse_env_example(EXAMPLE), valid_candidate())
        self.assertEqual(render_report(report), "env contract: OK")

    def test_valid_int_bool_url_values_pass(self):
        specs = parse_env_example("N=1 # type: int\nB=0 # type: bool\nU=x # type: url\n")
        report = check_env_contract(specs, {"N": "-42", "B": "Yes", "U": "https://h/p"})
        self.assertTrue(report.ok)


class MissingExtraTests(unittest.TestCase):
    def test_missing_required_key_reported(self):
        candidate = valid_candidate()
        del candidate["APP_NAME"]
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual([f.name for f in report.by_kind("missing")], ["APP_NAME"])

    def test_missing_secret_key_reported_without_value(self):
        candidate = valid_candidate()
        del candidate["API_KEY"]
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual([f.name for f in report.by_kind("missing")], ["API_KEY"])

    def test_empty_string_counts_as_present(self):
        candidate = valid_candidate()
        candidate["APP_NAME"] = ""
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual(report.by_kind("missing"), ())
        self.assertEqual(report.by_kind("type"), ())

    def test_extra_undocumented_key_reported(self):
        candidate = valid_candidate()
        candidate["ROGUE"] = "x"
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual([f.name for f in report.by_kind("extra")], ["ROGUE"])

    def test_extra_key_value_is_not_printed(self):
        candidate = valid_candidate()
        candidate["ROGUE"] = "rawextravalue"
        text = render_report(check_env_contract(parse_env_example(EXAMPLE), candidate))
        self.assertIn("ROGUE", text)
        self.assertNotIn("rawextravalue", text)

    def test_findings_are_deterministically_sorted(self):
        report = check_env_contract(parse_env_example(EXAMPLE), {"ZZ": "1", "AA": "2"})
        names = [f.name for f in report.findings]
        self.assertEqual(names, sorted(names))


class TypeErrorTests(unittest.TestCase):
    def check_one(self, text, value):
        return check_env_contract(parse_env_example(text), {"K": value}).by_kind("type")

    def test_int_rejects_non_numeric(self):
        self.assertEqual(len(self.check_one("K=1 # type: int\n", "12x")), 1)

    def test_int_rejects_empty(self):
        self.assertEqual(len(self.check_one("K=1 # type: int\n", "")), 1)

    def test_bool_rejects_unknown_word(self):
        self.assertEqual(len(self.check_one("K=1 # type: bool\n", "maybe")), 1)

    def test_url_rejects_missing_scheme(self):
        self.assertEqual(len(self.check_one("K=x # type: url\n", "example.com")), 1)

    def test_url_rejects_missing_host(self):
        self.assertEqual(len(self.check_one("K=x # type: url\n", "https://")), 1)

    def test_secret_rejects_empty(self):
        self.assertEqual(len(self.check_one("K= # type: secret\n", "")), 1)

    def test_type_error_reports_masked_observed_for_int(self):
        (finding,) = self.check_one("K=1 # type: int\n", "12x")
        self.assertEqual(finding.observed, repr("12x"))

    def test_type_error_on_url_hides_value(self):
        (finding,) = self.check_one("K=x # type: url\n", "user:hunter2")
        self.assertEqual(finding.observed, MASK)
        self.assertNotIn("hunter2", render_report(
            check_env_contract(parse_env_example("K=x # type: url\n"), {"K": "user:hunter2"})))

    def test_string_type_never_mismatches(self):
        self.assertEqual(self.check_one("K=1\n", "anything at all"), ())


class SecretMaskingTests(unittest.TestCase):
    def test_secret_annotation_masks_value_in_type_error(self):
        report = check_env_contract(parse_env_example("K= # type: secret\n"), {"K": ""})
        (finding,) = report.by_kind("type")
        self.assertEqual(finding.observed, MASK)

    def test_secret_annotated_value_never_in_rendered_output(self):
        text = "TOKEN_VALUE=x # type: secret\nAUTH=x # type: url\n"
        candidate = {"TOKEN_VALUE": "", "AUTH": "zz-raw-secret-zz"}
        report = check_env_contract(parse_env_example(text), candidate)
        rendered = render_report(report)
        self.assertNotIn("zz-raw-secret-zz", rendered)
        self.assertIn("AUTH", rendered)
        self.assertIn("TOKEN_VALUE", rendered)

    def test_sensitive_name_masks_int_like_value(self):
        # a sensitive-named key with int annotation must not reveal its value
        text = "DB_PASSWORD=x # type: int\n"
        report = check_env_contract(parse_env_example(text), {"DB_PASSWORD": "pw-9f8e7d"})
        rendered = render_report(report)
        self.assertNotIn("pw-9f8e7d", rendered)
        self.assertEqual(report.by_kind("type")[0].observed, MASK)

    def test_sensitive_name_detection(self):
        for name in ("API_KEY", "password", "AUTH_TOKEN", "CLIENT_SECRET", "PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)

    def test_non_sensitive_name_detection(self):
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value_hides_secret_and_url(self):
        secret = parse_env_example("S=x # type: secret\n")[0]
        url = parse_env_example("U=x # type: url\n")[0]
        self.assertEqual(mask_value(secret, "raw"), MASK)
        self.assertEqual(mask_value(url, "raw"), MASK)

    def test_mask_value_shows_plain_int(self):
        spec = parse_env_example("N=1 # type: int\n")[0]
        self.assertEqual(mask_value(spec, "7"), repr("7"))

    def test_no_raw_value_in_any_finding(self):
        text = "API_KEY=x # type: secret\nPORT=1 # type: int\nDB_URL=x # type: url\n"
        candidate = {"API_KEY": "", "PORT": "7", "DB_URL": "bad-url-secret"}
        report = check_env_contract(parse_env_example(text), candidate)
        rendered = render_report(report)
        for raw in ("bad-url-secret",):
            self.assertNotIn(raw, rendered)
            for f in report.findings:
                self.assertNotIn(raw, f.message)


if __name__ == "__main__":
    unittest.main()
