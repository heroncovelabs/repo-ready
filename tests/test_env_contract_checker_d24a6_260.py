import unittest

from repo_ready.env_contract_checker_d24a6_260 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8000                    # type: int
DEBUG='false'                # type: bool, optional
DATABASE_URL=postgres://localhost/db  # type: url
SIGNING_SALT=changeme        # type: secret
DB_PASSWORD=
COLOR="#ff0000"
NOTE=a#b
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "SIGNING_SALT": "hunter2",
    "DB_PASSWORD": "hunter2",
    "COLOR": "blue",
    "NOTE": "x",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "DB_PASSWORD", "COLOR", "NOTE"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["COLOR"].default, "#ff0000")
        self.assertEqual(self.specs["NOTE"].default, "a#b")
        self.assertEqual(self.specs["PORT"].default, "8000")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_SALT"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_secret_detection(self) -> None:
        self.assertTrue(self.specs["SIGNING_SALT"].secret)
        self.assertTrue(self.specs["DB_PASSWORD"].secret)
        self.assertFalse(self.specs["PORT"].secret)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["NOTE"].line, 9)

    def test_malformed_input_raises(self) -> None:
        for text in (
            "NO_EQUALS_SIGN",
            "1BAD=x",
            "A=1\nA=2",
            'A="unterminated',
            "A=1 # type: float",
            'A="x" trailing',
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "STRIPE_API_KEY", "apikey"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_not_sensitive(self) -> None:
        for name in ("PORT", "KEYBOARD_LAYOUT", "TOKENIZER_MODEL", "CACHE_KEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_findings([]), "")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [
                EnvFinding(MISSING, "APP_NAME", "required key APP_NAME is missing"),
                EnvFinding(MISSING, "PORT", "required key PORT is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZZZ_FLAG="on", AAA_MODE="fast")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "AAA_MODE"), (EXTRA, "ZZZ_FLAG")])
        self.assertIn("'fast'", findings[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_SALT="")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SALT"),
            ],
        )
        self.assertEqual(findings[2].message, "key PORT expects int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\nU=x # type: url")
        for env in ({"N": "-42", "B": "TRUE", "U": "redis://cache:6379"}, {"N": "+7", "B": "off", "U": "http://h"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_KEY="1")
        del env["COLOR"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual([f.kind for f in findings], [MISSING, EXTRA, TYPE_MISMATCH])
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(self.specs, reversed_env), findings)


class TestSecretMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(
            "SALT=x # type: secret\n"
            "ADMIN_PASSWORD=x # type: int\n"
            "PORT=1 # type: int\n"
        )

    def test_secret_annotated_and_sensitive_named_values_are_masked(self) -> None:
        raw_password = "hunter2-admin"
        raw_token = "tok-" + "abcd" * 4
        env = {"SALT": "", "ADMIN_PASSWORD": raw_password, "PORT": "1", "GITHUB_TOKEN": raw_token}
        findings = check_env_contract(self.specs, env)
        report = format_findings(findings) + repr(findings)
        for raw in (raw_password, raw_token):
            self.assertNotIn(raw, report)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(EXTRA, "GITHUB_TOKEN"), (TYPE_MISMATCH, "ADMIN_PASSWORD"), (TYPE_MISMATCH, "SALT")],
        )
        self.assertTrue(all(MASK in f.message for f in findings))
        self.assertEqual(findings[2].message, f"key SALT expects secret, got {MASK}")

    def test_non_sensitive_values_are_shown(self) -> None:
        findings = check_env_contract(self.specs, {"SALT": "x", "ADMIN_PASSWORD": "1", "PORT": "abc"})
        self.assertEqual(format_findings(findings), "type_mismatch: key PORT expects int, got 'abc'")


if __name__ == "__main__":
    unittest.main()
