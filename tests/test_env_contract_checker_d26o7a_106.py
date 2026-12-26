import unittest

from repo_ready.env_contract_checker_d26o7a_106 import (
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
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false  # type: bool
DATABASE_URL=  # type: url
API_TOKEN=changeme  # type: secret
export REGION="eu-west-1"
GREETING='hello # not a comment'
"""

# Credential-shaped literals are assembled from parts so no full token sits in the source.
RAW_SECRET = "s3" + "cr3t-" + "value-XYZ"
RAW_DB_PASSWORD = "hunter" + "2-PW"


def valid_candidate(**overrides: str) -> dict[str, str]:
    candidate = {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "false",
        "DATABASE_URL": "postgres://db.internal/app",
        "API_TOKEN": RAW_SECRET,
        "REGION": "eu-west-1",
        "GREETING": "hello # not a comment",
    }
    candidate.update(overrides)
    return candidate


def kinds(result) -> list[tuple[str, str]]:
    return [(f.kind, f.name) for f in result.findings]


class TestParseEnvExample(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        specs = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(specs), ["A"])

    def test_export_prefix_is_accepted(self) -> None:
        self.assertIn("REGION", parse_env_example(EXAMPLE))

    def test_double_quoted_value_strips_quotes(self) -> None:
        self.assertTrue(parse_env_example('REGION=""')["REGION"].required)
        self.assertFalse(parse_env_example('REGION="eu-west-1"')["REGION"].required)

    def test_single_quoted_value_keeps_hash_inside_quotes(self) -> None:
        self.assertEqual(parse_env_example("G='a # b'")["G"].required, False)

    def test_inline_comment_after_unquoted_value_is_not_part_of_value(self) -> None:
        spec = parse_env_example("PORT=8080  # type: int")["PORT"]
        self.assertFalse(spec.required)
        self.assertEqual(spec.type, "int")

    def test_inline_type_annotations_are_parsed(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["APP_NAME"].type, "str")

    def test_empty_value_means_required(self) -> None:
        self.assertTrue(parse_env_example("DATABASE_URL=  # type: url")["DATABASE_URL"].required)

    def test_secret_annotation_marks_spec_secret(self) -> None:
        self.assertTrue(parse_env_example("API_TOKEN=x  # type: secret")["API_TOKEN"].secret)

    def test_annotation_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("PORT=1  # Type: INT")["PORT"].type, "int")

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1  # type: float")
        self.assertEqual(ctx.exception.line, 1)

    def test_malformed_line_is_rejected_with_line_number(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nthis is not an assignment")
        self.assertEqual(ctx.exception.line, 2)

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="open')

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2")


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_has_no_findings(self) -> None:
        result = check_env_contract(EXAMPLE, valid_candidate())
        self.assertTrue(result.ok)
        self.assertEqual(result.findings, ())

    def test_render_ok_report(self) -> None:
        self.assertEqual(render_report(check_env_contract(EXAMPLE, valid_candidate())), "env contract: ok")

    def test_optional_keys_may_be_omitted(self) -> None:
        candidate = valid_candidate()
        del candidate["APP_NAME"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_bool_accepts_each_documented_word(self) -> None:
        for word in ("true", "FALSE", "1", "0", "yes", "no", "on", "off"):
            with self.subTest(word=word):
                self.assertTrue(check_env_contract(EXAMPLE, valid_candidate(DEBUG=word)).ok)

    def test_int_accepts_signed_digits(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, valid_candidate(PORT="-1")).ok)


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        candidate = valid_candidate()
        del candidate["DATABASE_URL"]
        self.assertEqual(kinds(check_env_contract(EXAMPLE, candidate)), [("missing", "DATABASE_URL")])

    def test_empty_required_key_counts_as_missing(self) -> None:
        result = check_env_contract(EXAMPLE, valid_candidate(DATABASE_URL=""))
        self.assertEqual(kinds(result), [("missing", "DATABASE_URL")])

    def test_missing_keys_are_sorted_by_name(self) -> None:
        example = "B=  # type: int\nA=\n"
        self.assertEqual(kinds(check_env_contract(example, {})), [("missing", "A"), ("missing", "B")])

    def test_extra_undocumented_key_is_reported(self) -> None:
        result = check_env_contract(EXAMPLE, valid_candidate(UNDOCUMENTED="1"))
        self.assertEqual(kinds(result), [("extra", "UNDOCUMENTED")])

    def test_extra_key_message_names_key_only(self) -> None:
        result = check_env_contract(EXAMPLE, valid_candidate(LEAKED_PASSWORD=RAW_DB_PASSWORD))
        self.assertIn("LEAKED_PASSWORD", render_report(result))
        self.assertNotIn(RAW_DB_PASSWORD, render_report(result))

    def test_missing_before_extra_before_type_ordering(self) -> None:
        candidate = valid_candidate(PORT="abc", EXTRA_ONE="x")
        del candidate["DATABASE_URL"]
        self.assertEqual(
            kinds(check_env_contract(EXAMPLE, candidate)),
            [("missing", "DATABASE_URL"), ("extra", "EXTRA_ONE"), ("type", "PORT")],
        )


class TestTypeErrors(unittest.TestCase):
    def test_int_rejects_non_digits(self) -> None:
        self.assertEqual(kinds(check_env_contract(EXAMPLE, valid_candidate(PORT="80a"))), [("type", "PORT")])

    def test_bool_rejects_unknown_word(self) -> None:
        self.assertEqual(kinds(check_env_contract(EXAMPLE, valid_candidate(DEBUG="maybe"))), [("type", "DEBUG")])

    def test_url_requires_scheme_and_host(self) -> None:
        for bad in ("db.internal/app", "postgres:", "://host"):
            with self.subTest(bad=bad):
                result = check_env_contract(EXAMPLE, valid_candidate(DATABASE_URL=bad))
                self.assertEqual(kinds(result), [("type", "DATABASE_URL")])

    def test_optional_secret_rejects_empty_value(self) -> None:
        example = "API_TOKEN=x  # type: secret\n"
        self.assertEqual(kinds(check_env_contract(example, {"API_TOKEN": ""})), [("type", "API_TOKEN")])

    def test_required_secret_empty_value_is_missing(self) -> None:
        example = "API_TOKEN=  # type: secret\n"
        self.assertEqual(kinds(check_env_contract(example, {"API_TOKEN": ""})), [("missing", "API_TOKEN")])

    def test_type_error_message_shows_value_for_plain_key(self) -> None:
        result = check_env_contract(EXAMPLE, valid_candidate(PORT="80a"))
        self.assertIn("'80a'", render_report(result))

    def test_untyped_key_accepts_anything(self) -> None:
        self.assertTrue(check_env_contract("APP_NAME=demo\n", {"APP_NAME": "!!anything!!"}).ok)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_never_rendered(self) -> None:
        result = check_env_contract(EXAMPLE, valid_candidate(API_TOKEN="x" + RAW_SECRET))
        text = render_report(result)
        self.assertNotIn(RAW_SECRET, text)
        self.assertTrue(result.ok)

    def test_secret_typed_value_error_is_masked(self) -> None:
        example = "API_TOKEN=x  # type: int\n"
        result = check_env_contract(example, {"API_TOKEN": RAW_SECRET})
        text = render_report(result)
        self.assertEqual(kinds(result), [("type", "API_TOKEN")])
        self.assertNotIn(RAW_SECRET, text)
        self.assertIn(MASK, text)

    def test_sensitive_named_key_value_is_masked_in_type_error(self) -> None:
        example = "DB_PASSWORD=  # type: int\n"
        result = check_env_contract(example, {"DB_PASSWORD": RAW_DB_PASSWORD})
        self.assertEqual(kinds(result), [("type", "DB_PASSWORD")])
        self.assertNotIn(RAW_DB_PASSWORD, render_report(result))

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "clientSecret", "GITHUB_TOKEN", "api-key", "PRIVATE_KEY", "ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value_hides_secret_spec_and_sensitive_name(self) -> None:
        secret_spec = parse_env_example("X=  # type: secret")["X"]
        plain_spec = parse_env_example("X=  # type: int")["X"]
        self.assertEqual(mask_value(secret_spec, "X", "raw"), MASK)
        self.assertEqual(mask_value(plain_spec, "API_TOKEN", "raw"), MASK)
        self.assertEqual(mask_value(plain_spec, "PORT", "raw"), "raw")

    def test_rendered_report_contains_no_raw_secret_values(self) -> None:
        candidate = valid_candidate(
            PORT="bad",
            DEBUG="nope",
            DATABASE_URL="not-a-url",
            UNKNOWN_SECRET=RAW_SECRET,
        )
        del candidate["DATABASE_URL"]
        text = render_report(check_env_contract(EXAMPLE, candidate))
        self.assertNotIn(RAW_SECRET, text)
        self.assertIn("[missing]", text)
        self.assertIn("[type]", text)
        self.assertIn("[extra]", text)


if __name__ == "__main__":
    unittest.main()
