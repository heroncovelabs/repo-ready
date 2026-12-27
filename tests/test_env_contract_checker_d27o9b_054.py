import unittest

from repo_ready.env_contract_checker_d27o9b_054 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    render_report,
)

TEMPLATE = """\
# App settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com" # type: url
DB_PASSWORD=changeme # type: secret
SERVICE_TOKEN=
QUOTED='literal \\n value'
ESCAPED="say \\"hi\\""
"""

GOOD = {
    "APP_NAME": "prod",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "https://svc.internal:8443/v1",
    "DB_PASSWORD": "hunter2-very-secret",
    "SERVICE_TOKEN": "tok_abcdef123456",
    "QUOTED": "literal \\n value",
    "ESCAPED": 'say "hi"',
}
RAW_SECRETS = ("hunter2-very-secret", "tok_abcdef123456")


def kinds(report):
    return [(f.kind, f.key) for f in report.findings]


class TestParse(unittest.TestCase):
    def test_parses_names_defaults_types_and_lines(self):
        specs = {s.name: s for s in parse_env_example(TEMPLATE)}
        self.assertEqual(specs["APP_NAME"].default, "demo")
        self.assertEqual(specs["APP_NAME"].type, "string")
        self.assertEqual(specs["APP_NAME"].line, 2)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_URL"].default, "https://api.example.com")
        self.assertEqual(specs["DB_PASSWORD"].type, "secret")
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertEqual(specs["DB_PASSWORD"].default, "changeme")

    def test_comments_and_blank_lines_are_skipped(self):
        names = [s.name for s in parse_env_example("# only a comment\n\n   \nA=1\n")]
        self.assertEqual(names, ["A"])

    def test_single_quotes_are_literal_and_double_quotes_unescape(self):
        specs = {s.name: s for s in parse_env_example(TEMPLATE)}
        self.assertEqual(specs["QUOTED"].default, "literal \\n value")
        self.assertEqual(specs["ESCAPED"].default, 'say "hi"')

    def test_hash_inside_quotes_is_not_a_comment(self):
        specs = parse_env_example('COLOR="#fff" # type: string\n')
        self.assertEqual(specs[0].default, "#fff")

    def test_export_prefix_is_accepted(self):
        self.assertEqual(parse_env_example("export A=1\n")[0].name, "A")

    def test_sensitive_name_without_annotation_is_secret(self):
        spec = parse_env_example("API_KEY=\n")[0]
        self.assertTrue(spec.secret)
        self.assertEqual(spec.type, "string")

    def test_unknown_annotation_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1 # type: float\n")

    def test_malformed_line_is_rejected_without_echoing_it(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("OK=1\nNOT A PAIR secretvalue\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("secretvalue", str(ctx.exception))

    def test_invalid_key_name_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="oops\n')

    def test_text_after_closing_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="x" junk\n')

    def test_non_string_template_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_env_example(None)


class TestValidConfigs(unittest.TestCase):
    def test_good_candidate_is_ok(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(render_report(report), "env contract: ok\n")

    def test_non_string_scalars_are_accepted(self):
        template = "PORT=1 # type: int\nDEBUG=false # type: bool\n"
        report = check_env_contract(template, {"PORT": 8080, "DEBUG": False})
        self.assertTrue(report.ok)

    def test_result_is_deterministic(self):
        bad = dict(GOOD, PORT="x", ZED=1, ALPHA=2)
        first = render_report(check_env_contract(TEMPLATE, bad))
        second = render_report(check_env_contract(TEMPLATE, dict(reversed(list(bad.items())))))
        self.assertEqual(first, second)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "APP_NAME"}
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(kinds(report), [("missing", "APP_NAME")])

    def test_none_value_counts_as_missing(self):
        report = check_env_contract("A=1\n", {"A": None})
        self.assertEqual(kinds(report), [("missing", "A")])

    def test_empty_candidate_reports_every_documented_key(self):
        report = check_env_contract("A=1\nB=2\n", {})
        self.assertEqual(kinds(report), [("missing", "A"), ("missing", "B")])


class TestExtraKeys(unittest.TestCase):
    def test_undocumented_key_is_reported(self):
        report = check_env_contract("A=1\n", {"A": "1", "ROGUE": "x"})
        self.assertEqual(kinds(report), [("extra", "ROGUE")])

    def test_extra_sensitive_key_value_is_masked(self):
        report = check_env_contract("A=1\n", {"A": "1", "NEW_API_TOKEN": "leak-me-123"})
        self.assertEqual(kinds(report), [("extra", "NEW_API_TOKEN")])
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn("leak-me-123", render_report(report))


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
        self.assertEqual(kinds(report), [("type", "PORT")])
        self.assertIn("expected int", report.findings[0].message)

    def test_bool_mismatch(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, DEBUG="maybe"))
        self.assertEqual(kinds(report), [("type", "DEBUG")])

    def test_url_mismatch_without_scheme(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, API_URL="api.example.com"))
        self.assertEqual(kinds(report), [("type", "API_URL")])

    def test_url_mismatch_without_host(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, API_URL="https://"))
        self.assertEqual(kinds(report), [("type", "API_URL")])

    def test_empty_secret_is_type_error(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, DB_PASSWORD=""))
        self.assertEqual(kinds(report), [("type", "DB_PASSWORD")])

    def test_non_scalar_value_is_type_error(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT=["80"]))
        self.assertEqual(kinds(report), [("type", "PORT")])
        self.assertIn("list", report.findings[0].message)

    def test_findings_sorted_by_kind_then_key(self):
        report = check_env_contract("A=1 # type: int\nB=2\n", {"A": "x", "Z": "1"})
        self.assertEqual(kinds(report), [("missing", "B"), ("extra", "Z"), ("type", "A")])

    def test_non_mapping_candidate_is_type_error(self):
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_type_error_hides_value(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, DB_PASSWORD=""))
        self.assertEqual(kinds(report), [("type", "DB_PASSWORD")])
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn("hunter2-very-secret", render_report(report))


    def test_sensitive_named_type_error_hides_value(self):
        template = "SERVICE_TOKEN=x # type: int\n"
        report = check_env_contract(template, {"SERVICE_TOKEN": "raw-token-value"})
        self.assertEqual(kinds(report), [("type", "SERVICE_TOKEN")])
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn("raw-token-value", render_report(report))

    def test_secret_values_never_appear_in_output(self):
        bad = dict(GOOD, DB_PASSWORD="", SERVICE_TOKEN="tok_abcdef123456", NEW_SECRET="zzz-secret-999")
        for candidate in (bad, dict(bad, DB_PASSWORD=17), dict(bad, DB_PASSWORD=["hunter2-very-secret"])):
            rendered = render_report(check_env_contract(TEMPLATE, candidate))
            for raw in RAW_SECRETS + ("zzz-secret-999",):
                self.assertNotIn(raw, rendered)

    def test_non_secret_value_is_shown_in_type_error(self):
        report = check_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
        self.assertIn("'eighty'", report.findings[0].message)

    def test_sensitive_name_detection(self):
        for name in ("DB_PASSWORD", "api-key", "clientSecret", "PRIVATE_KEY", "ACCESS_KEY_ID", "auth_token"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "KEYBOARD_LAYOUT"):
            self.assertFalse(is_sensitive_name(name), name)


class TestRender(unittest.TestCase):
    def test_render_lists_each_finding_with_kind(self):
        report = check_env_contract("A=1 # type: int\nB=2\n", {"A": "x", "C": "3"})
        text = render_report(report)
        self.assertTrue(text.startswith("env contract: 3 finding(s)\n"))
        self.assertIn("[missing] B:", text)
        self.assertIn("[extra] C:", text)
        self.assertIn("[type] A:", text)


if __name__ == "__main__":
    unittest.main()
