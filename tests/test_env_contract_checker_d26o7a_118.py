import unittest

from repo_ready.env_contract_checker_d26o7a_118 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com" # type: url
DATABASE_URL= # type: url
SIGNING_KEY= # type: secret
"""


class TestParseEnvExample(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        specs = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_export_prefix_and_spaces_around_equals(self) -> None:
        specs = parse_env_example("export HOST = localhost\n")
        self.assertEqual(specs["HOST"].default, "localhost")

    def test_double_quoted_value_keeps_hash_and_unwraps(self) -> None:
        specs = parse_env_example('GREETING="hello # world"\n')
        self.assertEqual(specs["GREETING"].default, "hello # world")

    def test_single_quoted_value_is_unwrapped(self) -> None:
        specs = parse_env_example("NAME='single quoted'\n")
        self.assertEqual(specs["NAME"].default, "single quoted")

    def test_escaped_quote_inside_double_quotes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\""\n')
        self.assertEqual(specs["MSG"].default, 'say "hi"')

    def test_unquoted_inline_comment_is_dropped(self) -> None:
        specs = parse_env_example("URL=http://x/#frag # note\n")
        self.assertEqual(specs["URL"].default, "http://x/#frag")

    def test_inline_type_annotations_are_read(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("PORT=1 # TYPE: INT\n")["PORT"].type, "int")

    def test_empty_default_is_required_and_non_empty_is_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["DATABASE_URL"].required)
        self.assertFalse(specs["APP_NAME"].required)
        self.assertEqual(specs["APP_NAME"].default, "demo")

    def test_secret_flag_from_annotation_and_sensitive_name(self) -> None:
        specs = parse_env_example("SIGNING_KEY= # type: secret\nDB_PASSWORD=x\nPLAIN=y\n")
        self.assertTrue(specs["SIGNING_KEY"].secret)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertFalse(specs["PLAIN"].secret)

    def test_unsupported_type_annotation_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_line_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nnot an assignment\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="open\n')

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2\n")

    def test_error_message_does_not_echo_value(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example('TOKEN="abc123 leak\n')
        self.assertNotIn("abc123", str(ctx.exception))


class TestValidConfigs(unittest.TestCase):
    def test_complete_valid_config_has_no_diagnostics(self) -> None:
        candidate = {
            "APP_NAME": "prod",
            "PORT": "443",
            "DEBUG": "yes",
            "API_URL": "https://api.example.com/v1",
            "DATABASE_URL": "postgres://db/app",
            "SIGNING_KEY": "abc",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = {"DATABASE_URL": "postgres://db", "SIGNING_KEY": "k"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_int_accepts_signed_values(self) -> None:
        report = check_env_contract("N=1 # type: int\n", {"N": "-7"})
        self.assertTrue(report.ok)

    def test_bool_accepts_all_documented_words(self) -> None:
        for word in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            with self.subTest(word=word):
                self.assertTrue(check_env_contract("B=x # type: bool\n", {"B": word}).ok)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        report = check_env_contract(EXAMPLE, {"SIGNING_KEY": "k"})
        kinds = [(d.kind, d.key) for d in report.diagnostics]
        self.assertIn(("missing-required", "DATABASE_URL"), kinds)
        self.assertNotIn(("missing-required", "SIGNING_KEY"), kinds)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env_contract(EXAMPLE, {"DATABASE_URL": "", "SIGNING_KEY": "k"})
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [("missing-required", "DATABASE_URL")])

    def test_missing_optional_key_is_not_reported(self) -> None:
        report = check_env_contract(EXAMPLE, {"DATABASE_URL": "postgres://db", "SIGNING_KEY": "k"})
        self.assertFalse([d for d in report.diagnostics if d.key == "APP_NAME"])

    def test_extra_undocumented_key_is_reported(self) -> None:
        candidate = {"DATABASE_URL": "postgres://db", "SIGNING_KEY": "k", "SURPRISE": "1"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [("extra-undocumented", "SURPRISE")])

    def test_extra_key_with_sensitive_name_is_masked(self) -> None:
        candidate = {"DATABASE_URL": "postgres://db", "SIGNING_KEY": "k", "STRIPE_API_KEY": "sk_live_zzz"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(len(report.diagnostics), 1)
        self.assertNotIn("sk_live_zzz", report.render())
        self.assertIn(MASK, report.render())


class TestTypeMismatch(unittest.TestCase):
    def _kinds(self, example: str, value: str) -> list[str]:
        report = check_env_contract(example, {"K": value})
        return [d.kind for d in report.diagnostics]

    def test_int_rejects_non_numeric(self) -> None:
        self.assertEqual(self._kinds("K=1 # type: int\n", "12x"), ["type-mismatch"])

    def test_bool_rejects_unknown_word(self) -> None:
        self.assertEqual(self._kinds("K=1 # type: bool\n", "maybe"), ["type-mismatch"])

    def test_url_rejects_missing_scheme_or_host(self) -> None:
        self.assertEqual(self._kinds("K=x # type: url\n", "example.com"), ["type-mismatch"])
        self.assertEqual(self._kinds("K=x # type: url\n", "https://"), ["type-mismatch"])
        self.assertEqual(self._kinds("K=x # type: url\n", "https://a b.com"), ["type-mismatch"])

    def test_url_accepts_valid_url(self) -> None:
        self.assertEqual(self._kinds("K=x # type: url\n", "https://example.com/path?q=1"), [])

    def test_secret_rejects_whitespace_only(self) -> None:
        self.assertEqual(self._kinds("K=x # type: secret\n", "   "), ["type-mismatch"])

    def test_type_mismatch_message_masks_secret_value(self) -> None:
        report = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": "hunter2-raw"})
        self.assertEqual([d.kind for d in report.diagnostics], ["type-mismatch"])
        self.assertNotIn("hunter2-raw", report.render())
        self.assertIn(MASK, report.render())

    def test_type_mismatch_shows_short_plain_value_for_ordinary_key(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.render())

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        candidate = {"ZED": "1", "ALPHA": "2", "SIGNING_KEY": "k"}
        first = check_env_contract(EXAMPLE, candidate).render()
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items())))).render()
        self.assertEqual(first, second)
        keys = [d.key for d in check_env_contract(EXAMPLE, candidate).diagnostics]
        self.assertEqual(keys, sorted(keys))


class TestSecretMasking(unittest.TestCase):
    RAW = "s3cr3t-VALUE-9931"

    def test_secret_annotated_value_never_appears_in_report(self) -> None:
        example = "SIGNING_KEY= # type: secret\nPORT=1 # type: int\n"
        report = check_env_contract(example, {"SIGNING_KEY": self.RAW, "PORT": "x"})
        self.assertNotIn(self.RAW, report.render())
        self.assertNotIn(self.RAW, "\n".join(str(d) for d in report.diagnostics))

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        report = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": self.RAW})
        self.assertEqual(len(report.diagnostics), 1)
        self.assertNotIn(self.RAW, report.render())

    def test_sensitive_named_extra_value_is_masked(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "AUTH_TOKEN": self.RAW})
        self.assertNotIn(self.RAW, report.render())

    def test_secret_value_masked_for_plain_named_key_type_error(self) -> None:
        report = check_env_contract("PLAIN= # type: secret\n", {"PLAIN": "   "})
        self.assertEqual([d.kind for d in report.diagnostics], ["type-mismatch"])
        self.assertIn(MASK, report.render())
        self.assertNotIn("'   '", report.render())

    def test_mask_value_hides_secret_and_sensitive_values(self) -> None:
        self.assertEqual(mask_value("ANY", self.RAW, secret=True), MASK)
        self.assertEqual(mask_value("API_TOKEN", self.RAW), MASK)
        self.assertNotIn(self.RAW, mask_value("API_TOKEN", self.RAW))

    def test_mask_value_shows_short_plain_and_summarises_long(self) -> None:
        self.assertEqual(mask_value("HOST", "localhost"), "'localhost'")
        self.assertEqual(mask_value("BLOB", "x" * 40), "<40 chars>")

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api-key", "AWS_SECRET_ACCESS_KEY", "githubToken", "PRIVATE_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "MONKEY_BUSINESS"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_render_lists_each_problem_once(self) -> None:
        report = check_env_contract(EXAMPLE, {"SURPRISE_TOKEN": self.RAW})
        self.assertEqual(report.render().count("\n"), len(report.diagnostics))
        self.assertNotIn(self.RAW, report.render())


if __name__ == "__main__":
    unittest.main()
