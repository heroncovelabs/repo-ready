import unittest

from repo_ready.env_contract_checker_d25o6a_142 import (
    MASK,
    EnvContractError,
    check_env_contract,
    parse_env_example,
    render_result,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo  # plain string default
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
DB_PASSWORD=
QUOTED="hello world"
SINGLE='it#s here'
export EXPORTED=1
"""


class TestParse(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(TEMPLATE)

    def test_comments_and_blank_lines_are_skipped(self):
        self.assertNotIn("Application", self.specs)
        self.assertEqual(
            set(self.specs),
            {"APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD", "QUOTED", "SINGLE", "EXPORTED"},
        )

    def test_inline_comment_is_stripped_from_default(self):
        self.assertEqual(self.specs["APP_NAME"].default, "demo")
        self.assertEqual(self.specs["PORT"].default, "8080")

    def test_type_annotations_are_read(self):
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["API_TOKEN"].type, "secret")

    def test_unannotated_key_defaults_to_str(self):
        self.assertEqual(self.specs["APP_NAME"].type, "str")

    def test_double_quoted_value_keeps_spaces(self):
        self.assertEqual(self.specs["QUOTED"].default, "hello world")

    def test_single_quoted_value_keeps_hash(self):
        self.assertEqual(self.specs["SINGLE"].default, "it#s here")

    def test_export_prefix_is_accepted(self):
        self.assertEqual(self.specs["EXPORTED"].default, "1")

    def test_empty_value_is_required_and_non_empty_is_optional(self):
        self.assertTrue(self.specs["DATABASE_URL"].required)
        self.assertFalse(self.specs["PORT"].required)

    def test_sensitive_name_is_marked_secret_without_annotation(self):
        self.assertTrue(self.specs["DB_PASSWORD"].secret)
        self.assertFalse(self.specs["PORT"].secret)

    def test_line_numbers_recorded(self):
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_unknown_type_annotation_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: float")

    def test_malformed_line_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("NOT A KEY")

    def test_duplicate_key_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2")

    def test_unterminated_quote_rejected(self):
        with self.assertRaises(EnvContractError):
            parse_env_example('A="oops')


class TestValidConfig(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(TEMPLATE)

    def test_fully_valid_candidate_passes(self):
        result = check_env_contract(
            self.specs,
            {
                "APP_NAME": "x",
                "PORT": "9000",
                "DEBUG": "yes",
                "DATABASE_URL": "postgresql://db/app",
                "API_TOKEN": "abc",
                "DB_PASSWORD": "pw",
                "QUOTED": "q",
                "SINGLE": "s",
                "EXPORTED": "1",
            },
        )
        self.assertTrue(result.ok)
        self.assertEqual(render_result(result), "env contract: OK")

    def test_optional_empty_value_skips_type_check(self):
        result = check_env_contract(
            self.specs,
            {"PORT": "", "DATABASE_URL": "https://x", "API_TOKEN": "t", "DB_PASSWORD": "p"},
        )
        self.assertEqual(result.issues, ())

    def test_none_counts_as_empty(self):
        result = check_env_contract(self.specs, {"DATABASE_URL": None, "API_TOKEN": "t", "DB_PASSWORD": "p"})
        self.assertEqual(result.missing, ("DATABASE_URL",))


class TestMissingAndExtra(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example("REQUIRED_ONE=\nREQUIRED_TWO=\nOPTIONAL=abc\n")

    def test_missing_required_key_reported(self):
        result = check_env_contract(self.specs, {"REQUIRED_TWO": "x"})
        self.assertEqual(result.missing, ("REQUIRED_ONE",))
        self.assertFalse(result.ok)

    def test_empty_required_value_counts_as_missing(self):
        result = check_env_contract(self.specs, {"REQUIRED_ONE": "", "REQUIRED_TWO": "x"})
        self.assertEqual(result.missing, ("REQUIRED_ONE",))

    def test_missing_optional_key_is_not_an_error(self):
        result = check_env_contract(self.specs, {"REQUIRED_ONE": "a", "REQUIRED_TWO": "b"})
        self.assertTrue(result.ok)

    def test_extra_undocumented_key_reported(self):
        result = check_env_contract(self.specs, {"REQUIRED_ONE": "a", "REQUIRED_TWO": "b", "ROGUE": "z"})
        self.assertEqual(result.extra, ("ROGUE",))
        self.assertEqual([i.kind for i in result.issues], ["extra"])

    def test_missing_and_extra_are_sorted(self):
        result = check_env_contract(self.specs, {"ZED": "1", "ALPHA": "2"})
        self.assertEqual(result.missing, ("REQUIRED_ONE", "REQUIRED_TWO"))
        self.assertEqual(result.extra, ("ALPHA", "ZED"))

    def test_missing_message_names_variable(self):
        result = check_env_contract(self.specs, {"REQUIRED_TWO": "x"})
        self.assertEqual(result.issues[0].name, "REQUIRED_ONE")
        self.assertEqual(result.issues[0].kind, "missing")


class TestTypeErrors(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(
            "PORT= # type: int\nDEBUG= # type: bool\nHOMEPAGE= # type: url\nNAME= # type: str\n"
        )

    def _types(self, **candidate):
        result = check_env_contract(self.specs, candidate)
        return {i.name: i for i in result.issues if i.kind == "type"}

    def test_int_accepts_signed_digits(self):
        self.assertEqual(self._types(PORT="-5", DEBUG="true", HOMEPAGE="http://a", NAME="x"), {})

    def test_int_rejects_text(self):
        self.assertIn("PORT", self._types(PORT="80a", DEBUG="true", HOMEPAGE="http://a", NAME="x"))

    def test_int_rejects_float(self):
        self.assertIn("PORT", self._types(PORT="1.5", DEBUG="true", HOMEPAGE="http://a", NAME="x"))

    def test_bool_accepts_known_words(self):
        for word in ("true", "FALSE", "1", "0", "yes", "off"):
            self.assertNotIn("DEBUG", self._types(PORT="1", DEBUG=word, HOMEPAGE="http://a", NAME="x"))

    def test_bool_rejects_other_text(self):
        self.assertIn("DEBUG", self._types(PORT="1", DEBUG="maybe", HOMEPAGE="http://a", NAME="x"))

    def test_url_rejects_schemeless_value(self):
        self.assertIn("HOMEPAGE", self._types(PORT="1", DEBUG="no", HOMEPAGE="example.com", NAME="x"))

    def test_url_rejects_whitespace(self):
        self.assertIn("HOMEPAGE", self._types(PORT="1", DEBUG="no", HOMEPAGE="http://a b", NAME="x"))

    def test_url_accepts_scheme_and_host(self):
        self.assertNotIn("HOMEPAGE", self._types(PORT="1", DEBUG="no", HOMEPAGE="https://example.com/x", NAME="x"))

    def test_type_error_message_states_expected_type(self):
        issue = self._types(PORT="abc", DEBUG="true", HOMEPAGE="http://a", NAME="x")["PORT"]
        self.assertIn("int", issue.message)
        self.assertEqual(issue.display, "abc")

    def test_type_error_result_not_ok(self):
        result = check_env_contract(self.specs, {"PORT": "abc", "DEBUG": "true", "HOMEPAGE": "http://a", "NAME": "x"})
        self.assertFalse(result.ok)
        self.assertEqual(result.missing, ())
        self.assertEqual(result.extra, ())


class TestSecretMasking(unittest.TestCase):
    SECRET = "s3cr3t-VALUE-xyz"

    def setUp(self):
        self.specs = parse_env_example(
            "API_TOKEN= # type: secret\nDB_PASSWORD=\nPORT= # type: int\nMY_KEY= # type: int\n"
        )

    def test_secret_annotated_value_is_never_rendered(self):
        result = check_env_contract(self.specs, {"API_TOKEN": self.SECRET, "DB_PASSWORD": "p", "PORT": "1", "MY_KEY": "1"})
        self.assertTrue(result.ok)
        self.assertNotIn(self.SECRET, render_result(result))

    def test_sensitive_name_with_int_type_error_is_masked(self):
        specs = parse_env_example("DB_PASSWORD= # type: int\n")
        result = check_env_contract(specs, {"DB_PASSWORD": self.SECRET})
        self.assertEqual(result.issues[0].display, MASK)
        self.assertNotIn(self.SECRET, render_result(result))

    def test_sensitive_name_with_url_type_error_is_masked(self):
        specs = parse_env_example("MY_TOKEN= # type: url\n")
        result = check_env_contract(specs, {"MY_TOKEN": "not a url " + self.SECRET})
        rendered = render_result(result)
        self.assertIn(MASK, rendered)
        self.assertNotIn(self.SECRET, rendered)

    def test_secret_value_masked_in_extra_key_diagnostics(self):
        result = check_env_contract(self.specs, {"ROGUE_PASSWORD": self.SECRET, "API_TOKEN": "t", "DB_PASSWORD": "p", "PORT": "1", "MY_KEY": "1"})
        self.assertEqual(result.extra, ("ROGUE_PASSWORD",))
        self.assertNotIn(self.SECRET, render_result(result))

    def test_secret_value_masked_when_missing_side_present(self):
        result = check_env_contract(self.specs, {"API_TOKEN": "", "DB_PASSWORD": self.SECRET})
        self.assertNotIn(self.SECRET, render_result(result))
        self.assertIn("API_TOKEN", result.missing)

    def test_non_secret_type_error_shows_value(self):
        specs = parse_env_example("PORT= # type: int\n")
        result = check_env_contract(specs, {"PORT": "abc"})
        self.assertIn("abc", render_result(result))


if __name__ == "__main__":
    unittest.main()
