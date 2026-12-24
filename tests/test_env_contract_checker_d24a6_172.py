import textwrap
import unittest

from repo_ready.env_contract_checker_d24a6_172 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app # not a comment"
    PORT=8000  # type: int
    DEBUG='false' # type: bool
    export DATABASE_URL=postgres://localhost/db # type: url
    SIGNING_MATERIAL=changeme # type: secret
    DB_PASSWORD=changeme
    LOG_LEVEL=info # optional

    """
)

# Built from parts so no credential-looking literal appears in the source.
RAW_SECRET = "s3cr3t-" + "value-" * 3


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "TRUE",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "SIGNING_MATERIAL": RAW_SECRET,
        "DB_PASSWORD": RAW_SECRET,
    }


class TestParse(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self):
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_MATERIAL",
                "DB_PASSWORD",
                "LOG_LEVEL",
            ],
        )

    def test_quoted_values(self):
        self.assertEqual(self.specs["APP_NAME"].example, "demo app # not a comment")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertIsNone(self.specs["APP_NAME"].type)

    def test_inline_comment_stripped_from_unquoted_value(self):
        self.assertEqual(self.specs["PORT"].example, "8000")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")

    def test_type_annotations(self):
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_MATERIAL"], "secret")
        self.assertIsNone(types["DB_PASSWORD"])

    def test_optional_marker(self):
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_hash_inside_unquoted_value_is_kept(self):
        specs = parse_env_example("TAG=a#b # type: secret\nEMPTY= # type: int\n")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual(specs["TAG"].type, "secret")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["EMPTY"].type, "int")

    def test_empty_value(self):
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].example, "")

    def test_example_value_not_in_repr(self):
        specs = parse_env_example(f"API_TOKEN={RAW_SECRET}\n")
        self.assertNotIn(RAW_SECRET, repr(specs))

    def test_malformed_lines_raise(self):
        for text in (
            "NOVALUE\n",
            "1BAD=x\n",
            "A='open\n",
            "A='x' trailing\n",
            "A=1 # type: float\n",
            "A=1\nA=2\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_error_names_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nbroken\n")


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self):
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])
        self.assertEqual(format_findings([]), "ok")

    def test_optional_key_may_be_present(self):
        env = dict(valid_env(), LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_key(self):
        env = valid_env()
        del env["PORT"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [EnvFinding("missing", "PORT", "required key is not set")],
        )

    def test_extra_key_reported_without_value(self):
        env = dict(valid_env(), UNDOCUMENTED="plain-value")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [("extra", "UNDOCUMENTED")])
        self.assertNotIn("plain-value", format_findings(findings))

    def test_type_mismatches(self):
        env = dict(
            valid_env(),
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SIGNING_MATERIAL="",
        )
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_MATERIAL"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", findings[2].message)

    def test_accepted_type_values(self):
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for n, b in (("-3", "yes"), ("+0", "off"), ("42", "On")):
            with self.subTest(n=n, b=b):
                self.assertEqual(check_env_contract(specs, {"N": n, "B": b}), [])

    def test_findings_sorted_deterministically(self):
        env = dict(valid_env(), ZZZ="1", AAA="1", PORT="x")
        del env["DEBUG"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("extra", "AAA"),
                ("missing", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("extra", "ZZZ"),
            ],
        )
        self.assertEqual(findings, check_env_contract(self.specs, dict(reversed(env.items()))))

    def test_non_string_value_raises(self):
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(valid_env(), PORT=8080))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self):
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self):
        # A secret-typed value only mismatches when it is empty.
        specs = parse_env_example("SIGNING=x # type: secret\n")
        findings = check_env_contract(specs, {"SIGNING": ""})
        self.assertEqual(
            format_findings(findings), f"type_mismatch: SIGNING: expected secret, got {MASK}"
        )

    def test_sensitive_named_value_is_masked(self):
        specs = parse_env_example("DB_PASSWORD=1 # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD": RAW_SECRET})
        output = format_findings(findings)
        self.assertEqual(output, f"type_mismatch: DB_PASSWORD: expected int, got {MASK}")
        self.assertNotIn(RAW_SECRET, output)
        self.assertNotIn(RAW_SECRET, repr(findings))

    def test_raw_values_never_appear_in_any_output(self):
        specs = parse_env_example(
            "API_KEY=x # type: url\nSESSION_SALT=1 # type: bool\n"
        )
        env = {"API_KEY": RAW_SECRET, "SESSION_SALT": RAW_SECRET, "AUTH_TOKEN": RAW_SECRET}
        findings = check_env_contract(specs, env)
        self.assertEqual(len(findings), 3)
        for text in (format_findings(findings), repr(findings), repr(specs)):
            self.assertNotIn(RAW_SECRET, text)


if __name__ == "__main__":
    unittest.main()
