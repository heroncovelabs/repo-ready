import unittest

from repo_ready.env_contract_checker_d26o7b_106 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://localhost/db" # type: url
API_TOKEN= # type: secret
LOG_LEVEL='info'
OPTIONAL_HOST=
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/x",
    "API_TOKEN": "tok-123",
    "LOG_LEVEL": "debug",
}


def kinds(report):
    return [(f.kind, f.variable) for f in report.findings]


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_skipped(self):
        entries = parse_env_example("# only a comment\n\n   \nA=1\n")
        self.assertEqual(list(entries), ["A"])

    def test_export_prefix(self):
        self.assertEqual(parse_env_example("export A=1")["A"].value, "1")

    def test_double_quoted_value_with_escape(self):
        e = parse_env_example('A="x \\"y\\"\\n"')["A"]
        self.assertEqual(e.value, 'x "y"\n')

    def test_single_quoted_value_keeps_hash(self):
        self.assertEqual(parse_env_example("A='a # b'")["A"].value, "a # b")

    def test_unquoted_inline_comment_stripped(self):
        self.assertEqual(parse_env_example("A=abc # note")["A"].value, "abc")

    def test_hash_without_space_is_part_of_value(self):
        self.assertEqual(parse_env_example("A=abc#x")["A"].value, "abc#x")

    def test_type_annotations(self):
        entries = parse_env_example(TEMPLATE)
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["APP_NAME"].type, "string")

    def test_required_follows_empty_value(self):
        entries = parse_env_example(TEMPLATE)
        self.assertTrue(entries["APP_NAME"].required)
        self.assertFalse(entries["OPTIONAL_HOST"].required)

    def test_sensitive_by_annotation_and_name(self):
        entries = parse_env_example("API_TOKEN= # type: secret\nDB_PASSWORD=x\nPLAIN=y")
        self.assertTrue(entries["API_TOKEN"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PLAIN"].sensitive)

    def test_first_definition_wins(self):
        self.assertEqual(parse_env_example("A=1\nA=2")["A"].value, "1")

    def test_unknown_annotation_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1 # type: float")

    def test_malformed_line_error_hides_content(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("just a secret-looking-thing hunter2")
        self.assertIn("line 1", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_unterminated_quote_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="open')

    def test_text_after_closing_quote_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="x" junk')


class TestValidConfig(unittest.TestCase):
    def test_good_config_has_no_findings(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)

    def test_optional_key_may_be_absent(self):
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertNotIn("OPTIONAL_HOST", [f.variable for f in report.findings])

    def test_accepts_prebuilt_mapping(self):
        report = check_env_contract(parse_env_example(TEMPLATE), GOOD)
        self.assertTrue(report.ok)

    def test_signed_int_and_bool_variants(self):
        report = check_env_contract(TEMPLATE, {**GOOD, "PORT": "-1", "DEBUG": "OFF"})
        self.assertEqual(report.findings, ())


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_reported(self):
        candidate = {k: v for k, v in GOOD.items() if k != "APP_NAME"}
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(kinds(report), [("missing_required", "APP_NAME")])
        self.assertFalse(report.ok)

    def test_missing_optional_not_reported(self):
        report = check_env_contract("OPT=\n", {})
        self.assertEqual(report.findings, ())

    def test_extra_undocumented_is_warning_only(self):
        report = check_env_contract(TEMPLATE, {**GOOD, "SURPRISE": "1"})
        self.assertEqual(kinds(report), [("extra_undocumented", "SURPRISE")])
        self.assertEqual(report.findings[0].severity, "warning")
        self.assertTrue(report.ok)

    def test_findings_sorted_by_kind_then_name(self):
        report = check_env_contract(
            TEMPLATE, {"PORT": "x", "ZZZ": "1", "AAA": "1", "DEBUG": "maybe"}
        )
        self.assertEqual(
            kinds(report),
            [
                ("missing_required", "APP_NAME"),
                ("missing_required", "DATABASE_URL"),
                ("missing_required", "LOG_LEVEL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("extra_undocumented", "AAA"),
                ("extra_undocumented", "ZZZ"),
            ],
        )

    def test_non_string_candidate_rejected(self):
        with self.assertRaises(TypeError):
            check_env_contract(TEMPLATE, {"APP_NAME": 1})


class TestTypeErrors(unittest.TestCase):
    def assertMismatch(self, template, value):
        report = check_env_contract(template, {"X": value})
        self.assertIn(("type_mismatch", "X"), kinds(report), value)

    def test_int_rejects_non_numeric(self):
        self.assertMismatch("X=1 # type: int", "12ab")

    def test_int_rejects_float_and_empty(self):
        self.assertMismatch("X=1 # type: int", "1.5")
        self.assertMismatch("X=1 # type: int", "")

    def test_bool_rejects_unknown_word(self):
        self.assertMismatch("X=true # type: bool", "maybe")

    def test_url_rejects_missing_scheme(self):
        self.assertMismatch("X=http://a # type: url", "example.com")

    def test_url_rejects_disallowed_scheme(self):
        self.assertMismatch("X=http://a # type: url", "file:///etc/passwd")

    def test_url_rejects_missing_host(self):
        self.assertMismatch("X=http://a # type: url", "https://")

    def test_secret_rejects_empty(self):
        self.assertMismatch("X= # type: secret", "")

    def test_type_error_message_names_expected_type(self):
        report = check_env_contract("PORT=1 # type: int", {"PORT": "abc"})
        self.assertEqual(report.findings[0].message, "PORT: expected int, got 'abc'")

    def test_string_type_accepts_anything(self):
        self.assertEqual(check_env_contract("X=a", {"X": ""}).findings, ())


class TestSecretMasking(unittest.TestCase):
    SECRET = "s3cr3t-VALUE-xyz"

    def test_mask_value_hides_content_and_length(self):
        self.assertEqual(mask_value("abc"), MASK)
        self.assertEqual(mask_value("abcdefghijk"), MASK)
        self.assertEqual(mask_value(""), "<empty>")
        self.assertEqual(mask_value(None), "<unset>")

    def test_sensitive_name_detection(self):
        self.assertTrue(is_sensitive_name("GITHUB_TOKEN"))
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertTrue(is_sensitive_name("STRIPE_API_KEY"))
        self.assertFalse(is_sensitive_name("APP_NAME"))

    def test_secret_annotated_value_masked_in_type_error(self):
        # Empty-check on a secret annotation is the only type failure it can have,
        # so use a sensitive-named int variable to exercise masking of a type error.
        report = check_env_contract("API_TOKEN=1 # type: int", {"API_TOKEN": self.SECRET})
        text = render_report(report)
        self.assertNotIn(self.SECRET, text)
        self.assertIn(MASK, text)

    def test_sensitive_named_value_masked_on_type_error(self):
        report = check_env_contract("DB_PASSWORD=x # type: int", {"DB_PASSWORD": self.SECRET})
        self.assertEqual(
            report.findings[0].message, f"DB_PASSWORD: expected int, got {MASK}"
        )
        self.assertNotIn(self.SECRET, render_report(report))

    def test_secret_value_never_in_any_output(self):
        template = "API_TOKEN=  # type: secret\nPORT=1 # type: int\nDB_PASSWORD=x"
        candidate = {
            "API_TOKEN": self.SECRET,
            "PORT": "abc",
            "DB_PASSWORD": self.SECRET,
            "EXTRA_SECRET": self.SECRET,
        }
        report = check_env_contract(template, candidate)
        self.assertEqual(
            [f.kind for f in report.findings],
            ["type_mismatch", "extra_undocumented"],
        )
        for finding in report.findings:
            self.assertNotIn(self.SECRET, finding.message)
            self.assertNotIn(self.SECRET, finding.variable)
        self.assertNotIn(self.SECRET, repr(report))
        self.assertNotIn(self.SECRET, render_report(report))

    def test_template_secret_value_not_echoed(self):
        report = check_env_contract("API_TOKEN=pasted-real-token\n", {})
        self.assertEqual(report.findings[0].kind, "missing_required")
        self.assertNotIn("pasted-real-token", render_report(report))

    def test_non_sensitive_value_still_shown(self):
        report = check_env_contract("PORT=1 # type: int", {"PORT": "abc"})
        self.assertIn("'abc'", render_report(report))


class TestRender(unittest.TestCase):
    def test_render_summary_counts(self):
        report = check_env_contract(TEMPLATE, {"EXTRA": "1"})
        text = render_report(report)
        self.assertTrue(text.endswith("5 error(s), 1 warning(s)"))

    def test_render_is_deterministic(self):
        a = render_report(check_env_contract(TEMPLATE, {"Z": "1", "A": "2"}))
        b = render_report(check_env_contract(TEMPLATE, {"A": "2", "Z": "1"}))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
