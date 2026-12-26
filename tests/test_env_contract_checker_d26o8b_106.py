import unittest

from repo_ready.env_contract_checker_d26o8b_106 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # app"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_KEY=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_quoted_values_keep_hash(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo # app")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")

    def test_double_quote_escapes_and_single_quote_literal(self) -> None:
        specs = parse_env_example('A="x\\"y\\n"\nB=\'x\\ny\'\n')
        self.assertEqual(specs["A"].default, 'x"y\n')
        self.assertEqual(specs["B"].default, "x\\ny")

    def test_unquoted_inline_comment_stripped(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(parse_env_example("COLOR=red#blue\n")["COLOR"].default, "red#blue")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": "str",
                "LOG_LEVEL": "str",
            },
        )

    def test_optional_and_secret_flags(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertTrue(self.specs["SIGNING_KEY"].secret)
        self.assertTrue(self.specs["DB_PASSWORD"].secret)
        self.assertFalse(self.specs["PORT"].secret)

    def test_annotation_with_optional(self) -> None:
        spec = parse_env_example("API_TOKEN=  # type: secret, optional\n")["API_TOKEN"]
        self.assertEqual((spec.type, spec.required, spec.default), ("secret", False, ""))

    def test_malformed_input_raises(self) -> None:
        for text in ("NOEQUALS\n", "1BAD=x\n", "A=1\nA=2\n", 'A="open\n', "A=1 # type: float\n", 'A="x" y\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, VALID_ENV)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "ok")

    def test_optional_key_may_be_present(self) -> None:
        self.assertEqual(check_env_contract(self.specs, {**VALID_ENV, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(self.specs, {**VALID_ENV, "ZED": "1", "EXTRA_FLAG": "x"})
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "EXTRA_FLAG"), (EXTRA, "ZED")])

    def test_type_errors(self) -> None:
        env = {**VALID_ENV, "PORT": "eighty", "DEBUG": "maybe", "DATABASE_URL": "not a url"}
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(TYPE_MISMATCH, "DATABASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertIn("expects int, got 'eighty'", format_findings(findings))

    def test_accepted_type_values(self) -> None:
        for value in ("-3", "+7", "0"):
            with self.subTest(value=value):
                self.assertEqual(check_env_contract(self.specs, {**VALID_ENV, "PORT": value}), [])
        for value in ("TRUE", "no", "On", "1"):
            with self.subTest(value=value):
                self.assertEqual(check_env_contract(self.specs, {**VALID_ENV, "DEBUG": value}), [])

    def test_empty_secret_is_type_error(self) -> None:
        findings = check_env_contract(self.specs, {**VALID_ENV, "SIGNING_KEY": ""})
        self.assertEqual([(f.kind, f.key) for f in findings], [(TYPE_MISMATCH, "SIGNING_KEY")])

    def test_findings_sorted_deterministically(self) -> None:
        env = {**VALID_ENV, "ZED": "1", "PORT": "x"}
        del env["DEBUG"]
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.kind for f in first], [MISSING, EXTRA, TYPE_MISMATCH])


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("PLAIN=x # type: secret\n")
        findings = check_env_contract(specs, {"PLAIN": ""})
        self.assertEqual(findings[0].value, MASK)
        self.assertEqual(findings[0].message, f"key 'PLAIN' expects secret, got {MASK}")

    def test_non_sensitive_value_is_shown(self) -> None:
        findings = check_env_contract(parse_env_example("PORT=1 # type: int\n"), {"PORT": "abc"})
        self.assertEqual(findings[0].value, "'abc'")

    def test_sensitive_named_value_never_appears(self) -> None:
        specs = parse_env_example("DB_PASSWORD=0 # type: int\nAPI_TOKEN= # type: url\n")
        raw_password = "hun" + "ter2"
        raw_token = "tok-" + "abcd" * 4
        findings = check_env_contract(specs, {"DB_PASSWORD": raw_password, "API_TOKEN": raw_token})
        self.assertEqual([f.kind for f in findings], [TYPE_MISMATCH, TYPE_MISMATCH])
        report = format_findings(findings)
        for raw in (raw_password, raw_token):
            self.assertNotIn(raw, report)
            for finding in findings:
                self.assertNotIn(raw, repr(finding))
        self.assertTrue(all(f.value == MASK for f in findings))
        self.assertIn(MASK, report)

    def test_extra_key_values_are_not_reported(self) -> None:
        raw = "hunter2"
        findings = check_env_contract({}, {"STRAY_SECRET": raw, "STRAY": raw})
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "STRAY"), (EXTRA, "STRAY_SECRET")])
        self.assertNotIn(raw, format_findings(findings))
        self.assertTrue(all(raw not in repr(f) for f in findings))


if __name__ == "__main__":
    unittest.main()
