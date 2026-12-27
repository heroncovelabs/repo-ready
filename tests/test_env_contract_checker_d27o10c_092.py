import unittest

from repo_ready.env_contract_checker_d27o10c_092 import (
    EXTRA_UNDOCUMENTED,
    KINDS,
    MASK,
    MISSING_REQUIRED,
    TEMPLATE_PROBLEM,
    TYPE_MISMATCH,
    check_env_contract,
    is_sensitive,
    mask_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Service configuration
APP_NAME=demo   # plain string
PORT=8000 # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost:5432/app' # type: url
export API_TOKEN="changeme # not a comment" # type: secret
LOG_LEVEL=info
"""

VALID = {
    "APP_NAME": "shop",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/shop",
    "API_TOKEN": "tok-live-123",
    "LOG_LEVEL": "debug",
}


def kinds(report):
    return [f.kind for f in report.findings]


class TestParseEnvExample(unittest.TestCase):
    def setUp(self):
        self.example = parse_env_example(EXAMPLE)

    def test_skips_comments_and_blank_lines(self):
        self.assertEqual(self.example.problems, ())
        self.assertEqual(
            sorted(self.example.specs), sorted(VALID.keys())
        )
        self.assertEqual(self.example.specs["APP_NAME"].line, 2)

    def test_unquoted_value_strips_inline_comment(self):
        self.assertEqual(self.example.specs["APP_NAME"].type, "string")

    def test_quoted_values_with_hash_inside_quotes(self):
        spec = self.example.specs["API_TOKEN"]
        self.assertEqual(spec.type, "secret")
        self.assertEqual(spec.line, 6)

    def test_export_prefix_and_single_quotes(self):
        self.assertIn("API_TOKEN", self.example.specs)
        self.assertEqual(self.example.specs["DATABASE_URL"].type, "url")

    def test_type_annotations_parsed(self):
        specs = self.example.specs
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")

    def test_unannotated_is_string(self):
        self.assertEqual(self.example.specs["LOG_LEVEL"].type, "string")

    def test_unknown_annotation_is_template_problem(self):
        example = parse_env_example("X=1 # type: float\n")
        self.assertNotIn("X", example.specs)
        self.assertEqual(example.problems[0].line, 1)
        self.assertIn("unknown type annotation", example.problems[0].message)

    def test_malformed_line_is_template_problem(self):
        example = parse_env_example("GOOD=1\nnot a pair\n1BAD=2\n")
        self.assertEqual(sorted(example.specs), ["GOOD"])
        self.assertEqual([p.line for p in example.problems], [2, 3])

    def test_unterminated_quote_is_template_problem(self):
        example = parse_env_example('A="open\n')
        self.assertEqual(example.specs, {})
        self.assertEqual(example.problems[0].line, 1)

    def test_duplicate_key_first_definition_wins(self):
        example = parse_env_example("A=1 # type: int\nA=2 # type: url\n")
        self.assertEqual(example.specs["A"].type, "int")
        self.assertEqual(example.specs["A"].line, 1)
        self.assertIn("duplicate key A", example.problems[0].message)


class TestValidConfig(unittest.TestCase):
    def test_valid_mapping_has_no_findings(self):
        report = check_env_contract(parse_env_example(EXAMPLE), VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(render_report(report), "env contract: ok")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_string_values_are_not_type_checked(self):
        candidate = dict(VALID, LOG_LEVEL="")
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertTrue(report.ok)

    def test_int_accepts_signed_values(self):
        for value in ("0", "-5", "+7", " 42 "):
            report = check_env_contract(
                parse_env_example(EXAMPLE), dict(VALID, PORT=value)
            )
            self.assertTrue(report.ok, value)

    def test_bool_accepts_all_spellings(self):
        for value in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            report = check_env_contract(
                parse_env_example(EXAMPLE), dict(VALID, DEBUG=value)
            )
            self.assertTrue(report.ok, value)

    def test_findings_are_deterministic(self):
        example = parse_env_example(EXAMPLE)
        candidate = {"PORT": "x", "ZED": "1", "ALPHA": "2"}
        first = check_env_contract(example, candidate)
        second = check_env_contract(example, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_reported(self):
        candidate = {k: v for k, v in VALID.items() if k != "DATABASE_URL"}
        report = check_env_contract(parse_env_example(EXAMPLE), candidate)
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        finding = report.findings[0]
        self.assertEqual(finding.variable, "DATABASE_URL")
        self.assertEqual(finding.line, 5)

    def test_every_missing_key_reported_in_sorted_order(self):
        report = check_env_contract(parse_env_example(EXAMPLE), {})
        names = [f.variable for f in report.findings]
        self.assertEqual(kinds(report), [MISSING_REQUIRED] * len(VALID))
        # Findings of one kind are ordered by template line.
        self.assertEqual(names, ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "LOG_LEVEL"])

    def test_empty_string_counts_as_present(self):
        report = check_env_contract(
            parse_env_example(EXAMPLE), dict(VALID, LOG_LEVEL="")
        )
        self.assertNotIn(MISSING_REQUIRED, kinds(report))


class TestExtraKeys(unittest.TestCase):
    def test_extra_undocumented_key_reported(self):
        report = check_env_contract(
            parse_env_example(EXAMPLE), dict(VALID, UNDOCUMENTED="1")
        )
        self.assertEqual(kinds(report), [EXTRA_UNDOCUMENTED])
        self.assertEqual(report.findings[0].variable, "UNDOCUMENTED")
        self.assertEqual(report.findings[0].line, 0)

    def test_extra_key_value_not_echoed(self):
        report = check_env_contract(
            parse_env_example(EXAMPLE), dict(VALID, STRAY="pasted-value-xyz")
        )
        self.assertNotIn("pasted-value-xyz", render_report(report))
        self.assertNotIn("pasted-value-xyz", repr(report.to_dict()))


class TestTypeErrors(unittest.TestCase):
    def assert_type_error(self, key, value):
        report = check_env_contract(parse_env_example(EXAMPLE), dict(VALID, **{key: value}))
        self.assertEqual(kinds(report), [TYPE_MISMATCH], (key, value))
        self.assertEqual(report.findings[0].variable, key)
        return report

    def test_int_rejects_non_integer(self):
        self.assert_type_error("PORT", "80.5")

    def test_int_rejects_empty(self):
        self.assert_type_error("PORT", "")

    def test_bool_rejects_other_words(self):
        self.assert_type_error("DEBUG", "maybe")

    def test_url_rejects_missing_scheme(self):
        self.assert_type_error("DATABASE_URL", "db.internal:5432/shop")

    def test_url_rejects_whitespace(self):
        self.assert_type_error("DATABASE_URL", "postgres://db host/x")

    def test_url_rejects_empty(self):
        self.assert_type_error("DATABASE_URL", "")

    def test_secret_rejects_blank(self):
        self.assert_type_error("API_TOKEN", "   ")

    def test_type_error_message_shows_non_sensitive_value(self):
        report = self.assert_type_error("PORT", "eighty")
        self.assertIn("'eighty'", report.findings[0].message)
        self.assertIn("integer", report.findings[0].message)

    def test_type_error_line_points_at_template(self):
        report = self.assert_type_error("DEBUG", "nope")
        self.assertEqual(report.findings[0].line, 4)

    def test_long_non_sensitive_value_truncated(self):
        report = self.assert_type_error("PORT", "x" * 200)
        self.assertNotIn("x" * 200, report.findings[0].message)
        self.assertIn("...", report.findings[0].message)


class TestSecretMasking(unittest.TestCase):
    RAW_SECRET = "tok-live-SUPERSECRET-987"

    def test_secret_type_value_masked_in_type_error(self):
        report = check_env_contract(
            parse_env_example(EXAMPLE), dict(VALID, API_TOKEN="  ")
        )
        rendered = render_report(report)
        self.assertIn(MASK, rendered)
        self.assertNotIn("  '", rendered)

    def test_sensitive_named_value_masked_in_type_error(self):
        example = parse_env_example("DB_PASSWORD_PORT=1 # type: int\n")
        report = check_env_contract(example, {"DB_PASSWORD_PORT": self.RAW_SECRET})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertNotIn(self.RAW_SECRET, render_report(report))
        self.assertNotIn(self.RAW_SECRET, repr(report.to_dict()))
        self.assertIn(MASK, report.findings[0].message)

    def test_secret_annotated_value_never_appears(self):
        # A secret-annotated value that fails its check (here: it is not
        # blank-free because it is whitespace) must not be echoed.
        example = parse_env_example("PORT_SECRET=1 # type: secret\n")
        report = check_env_contract(example, {"PORT_SECRET": "   "})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertIn(MASK, report.findings[0].message)
        report = check_env_contract(example, {"PORT_SECRET": self.RAW_SECRET})
        self.assertTrue(report.ok)
        self.assertNotIn(self.RAW_SECRET, render_report(report))

    def test_sensitive_named_int_value_masked_when_it_fails(self):
        example = parse_env_example("DB_PASSWORD=1 # type: int\n")
        report = check_env_contract(example, {"DB_PASSWORD": self.RAW_SECRET})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertNotIn(self.RAW_SECRET, render_report(report))
        self.assertNotIn(self.RAW_SECRET, repr(report.to_dict()))

    def test_secret_type_value_masked_even_when_name_is_plain(self):
        example = parse_env_example("CERT=x # type: secret\n")
        report = check_env_contract(example, {"CERT": "   "})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertIn(MASK, report.findings[0].message)

    def test_example_placeholder_secret_never_appears(self):
        example = parse_env_example("API_TOKEN=placeholder-SECRETVALUE # type: secret\n")
        report = check_env_contract(example, {"API_TOKEN": "x"})
        self.assertTrue(report.ok)
        self.assertNotIn("SECRETVALUE", render_report(report))
        self.assertNotIn("placeholder", repr(example))

    def test_mask_value_helper(self):
        self.assertEqual(mask_value("API_KEY", "abc"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc", "secret"), MASK)
        self.assertEqual(mask_value("PLAIN", "abc"), "abc")

    def test_is_sensitive_names(self):
        for name in ("DB_PASSWORD", "api_token", "PRIVATE_URL", "SESSION_ID", "AUTH"):
            self.assertTrue(is_sensitive(name), name)
        self.assertFalse(is_sensitive("PORT"))


class TestTemplateProblemsReported(unittest.TestCase):
    def test_template_problem_becomes_finding(self):
        example = parse_env_example("bad line\nA=1\n")
        report = check_env_contract(example, {"A": "1"})
        self.assertEqual(kinds(report), [TEMPLATE_PROBLEM])
        self.assertEqual(report.findings[0].line, 1)

    def test_kinds_order_is_stable(self):
        self.assertEqual(
            KINDS,
            (TEMPLATE_PROBLEM, MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_UNDOCUMENTED),
        )


if __name__ == "__main__":
    unittest.main()
