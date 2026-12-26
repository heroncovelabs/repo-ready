import unittest

from repo_ready.env_contract_checker_d26o7b_030 import (
    MASK,
    EnvExampleError,
    EnvVar,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
    validate_env_contract,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL=  # type: url
API_KEY=
export LOG_LEVEL="info"
"""


def kinds(result):
    return [(f.kind, f.variable) for f in result.findings]


class ParseTests(unittest.TestCase):
    def test_comments_blank_lines_and_export_are_handled(self):
        decls = {v.name: v for v in parse_env_example(TEMPLATE)}
        self.assertEqual(set(decls), {"APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_KEY", "LOG_LEVEL"})
        self.assertEqual(decls["LOG_LEVEL"].default, "info")
        self.assertEqual(decls["APP_NAME"].line, 2)

    def test_quoted_values_keep_hash_characters(self):
        decls = {v.name: v for v in parse_env_example('A="x # y"\nB=\'p#q\' # type: url\n')}
        self.assertEqual(decls["A"].default, "x # y")
        self.assertEqual(decls["B"].default, "p#q")
        self.assertEqual(decls["B"].type, "url")

    def test_unquoted_value_ends_at_inline_comment_but_keeps_inner_hash(self):
        decls = {v.name: v for v in parse_env_example("URL=http://h/a#frag # type: url\n")}
        self.assertEqual(decls["URL"].default, "http://h/a#frag")

    def test_inline_type_annotations_are_read(self):
        decls = {v.name: v.type for v in parse_env_example(
            "A=1 # type: int\nB=1 # type: bool\nC=x # type: url\nD=y # type: secret\nE=z # type: STRING\n"
        )}
        self.assertEqual(decls, {"A": "int", "B": "bool", "C": "url", "D": "secret", "E": "string"})

    def test_unannotated_sensitive_name_is_secret(self):
        decls = {v.name: v for v in parse_env_example("DB_PASSWORD=\nNAME=x\n")}
        self.assertTrue(decls["DB_PASSWORD"].secret)
        self.assertEqual(decls["DB_PASSWORD"].type, "secret")
        self.assertFalse(decls["NAME"].secret)

    def test_empty_template_value_is_required_and_non_empty_is_optional(self):
        decls = {v.name: v for v in parse_env_example("A=\nB=1\n")}
        self.assertTrue(decls["A"].required)
        self.assertFalse(decls["B"].required)

    def test_first_definition_wins(self):
        decls = parse_env_example("A=1\nA=2\n")
        self.assertEqual(len(decls), 1)
        self.assertEqual(decls[0].default, "1")

    def test_unknown_type_annotation_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1 # type: float\n")

    def test_malformed_line_error_names_line_without_content(self):
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nsecret-value-here\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("secret-value-here", str(ctx.exception))

    def test_unterminated_quote_is_rejected(self):
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="oops\n')


class ValidValidationTests(unittest.TestCase):
    def setUp(self):
        self.decls = parse_env_example(TEMPLATE)

    def test_valid_config_has_no_findings(self):
        candidate = {"PORT": "9000", "DEBUG": "yes", "DATABASE_URL": "postgres://db:5432/x",
                     "API_KEY": "abc123", "APP_NAME": "svc", "LOG_LEVEL": "debug"}
        result = validate_env_contract(self.decls, candidate)
        self.assertEqual(result.findings, ())
        self.assertTrue(result.ok)
        self.assertEqual(render_report(result), "OK: environment matches .env.example")

    def test_optional_keys_may_be_omitted(self):
        candidate = {"DATABASE_URL": "https://x.example", "API_KEY": "k"}
        self.assertTrue(validate_env_contract(self.decls, candidate).ok)

    def test_findings_are_deterministic(self):
        candidate = {"ZZ": "1", "AA": "2", "PORT": "x"}
        first = validate_env_contract(self.decls, candidate)
        second = validate_env_contract(self.decls, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)


class MissingKeyTests(unittest.TestCase):
    def test_missing_required_key_is_reported(self):
        decls = parse_env_example("API_URL=\n")
        result = validate_env_contract(decls, {})
        self.assertEqual(kinds(result), [("missing_required", "API_URL")])
        self.assertFalse(result.ok)

    def test_empty_required_value_counts_as_missing(self):
        decls = parse_env_example("API_URL=\n")
        result = validate_env_contract(decls, {"API_URL": ""})
        self.assertEqual(kinds(result), [("missing_required", "API_URL")])

    def test_missing_optional_key_is_not_reported(self):
        decls = parse_env_example("PORT=8080\n")
        self.assertEqual(validate_env_contract(decls, {}).findings, ())

    def test_extra_undocumented_key_is_warning_only(self):
        decls = parse_env_example("PORT=8080\n")
        result = validate_env_contract(decls, {"PORT": "1", "ROGUE": "x"})
        self.assertEqual(kinds(result), [("extra_undocumented", "ROGUE")])
        self.assertEqual(result.findings[0].severity, "warning")
        self.assertTrue(result.ok)


class TypeMismatchTests(unittest.TestCase):
    def check(self, template, value):
        return validate_env_contract(parse_env_example(template), {"V": value})

    def test_int_accepts_signed_digits(self):
        self.assertTrue(self.check("V=1 # type: int\n", "-42").ok)

    def test_int_rejects_text(self):
        result = self.check("V=1 # type: int\n", "12abc")
        self.assertEqual(kinds(result), [("type_mismatch", "V")])

    def test_bool_accepts_known_words_case_insensitively(self):
        for word in ("TRUE", "off", "1", "No"):
            self.assertTrue(self.check("V=false # type: bool\n", word).ok, word)

    def test_bool_rejects_other_words(self):
        self.assertEqual(kinds(self.check("V=false # type: bool\n", "maybe")), [("type_mismatch", "V")])

    def test_url_requires_scheme_and_host(self):
        self.assertTrue(self.check("V=x # type: url\n", "https://example.com/a").ok)
        self.assertEqual(kinds(self.check("V=x # type: url\n", "example.com")), [("type_mismatch", "V")])
        self.assertEqual(kinds(self.check("V=x # type: url\n", "http://has space")), [("type_mismatch", "V")])

    def test_string_accepts_anything_non_empty(self):
        self.assertTrue(self.check("V=x\n", "anything at all").ok)

    def test_type_mismatch_message_shows_non_sensitive_value(self):
        result = self.check("V=1 # type: int\n", "oops")
        self.assertIn("'oops'", result.findings[0].message)


class SecretMaskingTests(unittest.TestCase):
    RAW = "s3cr3t-Value-42"

    def test_mask_value_hides_input(self):
        self.assertEqual(mask_value(self.RAW), MASK)

    def test_sensitive_name_detection(self):
        for name in ("DB_PASSWORD", "API_KEY", "AUTH_TOKEN", "clientSecret", "PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        self.assertFalse(is_sensitive_name("PORT"))

    def test_secret_annotated_value_is_never_rendered(self):
        decls = parse_env_example("SVC_CRED=placeholder # type: secret\nPORT=1 # type: int\n")
        result = validate_env_contract(decls, {"SVC_CRED": self.RAW, "PORT": "x"})
        report = render_report(result)
        self.assertNotIn(self.RAW, report)
        self.assertEqual(kinds(result), [("type_mismatch", "PORT")])

    def test_sensitive_value_mismatching_int_type_is_masked(self):
        decls = parse_env_example("API_TOKEN=1 # type: int\n")
        report = render_report(validate_env_contract(decls, {"API_TOKEN": self.RAW}))
        self.assertNotIn(self.RAW, report)
        self.assertIn(f"API_TOKEN expects int, got {MASK}", report)

    def test_secret_value_is_scrubbed_from_other_messages(self):
        decls = parse_env_example("API_KEY=\nPORT=1 # type: int\n")
        candidate = {"API_KEY": self.RAW, "PORT": self.RAW, "OTHER_VAR": "y"}
        report = render_report(validate_env_contract(decls, candidate))
        self.assertNotIn(self.RAW, report)
        self.assertIn("PORT expects int", report)

    def test_template_default_secret_is_not_rendered(self):
        decls = parse_env_example("API_KEY=leakedDefault99 # type: secret\n")
        result = validate_env_contract(decls, {"API_KEY": "short"})
        self.assertNotIn("leakedDefault99", render_report(result))
        self.assertEqual(result.findings, ())

    def test_render_report_lists_severity_and_kind(self):
        decls = parse_env_example("NEEDED=\n")
        report = render_report(validate_env_contract(decls, {"EXTRA": "1"}))
        self.assertEqual(
            report.splitlines(),
            ["error missing_required: required variable NEEDED is missing",
             "warning extra_undocumented: variable EXTRA is not documented in .env.example"],
        )


class DirectDeclarationTests(unittest.TestCase):
    def test_accepts_hand_built_declarations(self):
        decl = EnvVar(name="PORT", type="int", default="", required=True, secret=False, line=1)
        self.assertEqual(kinds(validate_env_contract([decl], {"PORT": "abc"})), [("type_mismatch", "PORT")])

    def test_non_string_candidate_is_rejected(self):
        with self.assertRaises(TypeError):
            validate_env_contract([], {"PORT": 8080})


if __name__ == "__main__":
    unittest.main()
