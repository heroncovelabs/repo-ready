import unittest

from repo_ready.env_contract_checker_d25o5_006 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8000                    # type: int
DEBUG=false                  # type: bool, optional
SITE_URL="https://example.com/#top"  # type: url
API_TOKEN='changeme'         # type: secret
DB_PASSWORD=placeholder
GREETING="say \\"hi\\" # not a comment"
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://example.org",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hello",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"],
        )

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_commented_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo")
        self.assertEqual(specs["PORT"].default, "8000")
        self.assertEqual(specs["SITE_URL"].default, "https://example.com/#top")
        self.assertEqual(specs["API_TOKEN"].default, "changeme")
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')

    def test_unquoted_hash_without_space_is_value(self) -> None:
        specs = parse_env_example("COLOR='#fff'\nTAG=a#b # trailing\nBLANK=  # type: int\n")
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertEqual(specs["BLANK"].default, "")
        self.assertEqual(specs["BLANK"].type, "int")

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].default, "")

    def test_spec_repr_hides_default(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2 # type: secret\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))

    def test_malformed_lines_raise_without_value(self) -> None:
        cases = {
            "NOEQUALS\n": "expected KEY=value",
            "1BAD=x\n": "invalid key",
            "A=1\nA=2\n": "duplicate key",
            'SECRET_KEY="hunter2\n': "unterminated",
            "A=1 # type: float\n": "unknown type",
            'A="x" trailing\n': "unexpected text",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract satisfied")

    def test_optional_key_may_be_absent(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_accepts_parsed_specs(self) -> None:
        specs = {"PORT": EnvVarSpec("PORT", type="int")}
        self.assertTrue(check_env_contract(specs, {"PORT": "1"}).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING, "API_TOKEN"), (MISSING, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, UNKNOWN="visible", STRIPE_SECRET="hunter2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(EXTRA, "STRIPE_SECRET"), (EXTRA, "UNKNOWN")],
        )
        self.assertIn("'visible'", report.findings[1].message)
        self.assertIn(MASK, report.findings[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="example.org", API_TOKEN=" ")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", report.findings[2].message)

    def test_valid_type_variants(self) -> None:
        text = "N=0 # type: int\nB=no # type: bool\nU=x # type: url\n"
        for env in (
            {"N": "-12", "B": "YES", "U": "postgres://db:5432/app"},
            {"N": "+3", "B": "0", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(text, env).ok)

    def test_findings_sorted_by_kind_then_key(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        kinds = [f.kind for f in check_env_contract(EXAMPLE, env).findings]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))

    def test_deterministic_regardless_of_input_order(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_A="1", EXTRA_B="2")
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(EXAMPLE, env), check_env_contract(EXAMPLE, reversed_env))

    def test_non_string_value_raises_without_value(self) -> None:
        with self.assertRaises(TypeError) as caught:
            check_env_contract(EXAMPLE, dict(VALID_ENV, PORT=8080))
        self.assertNotIn("8080", str(caught.exception))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_ACCESS_KEY_ID", "CLIENT_SECRET"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "SITE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_appear_in_output(self) -> None:
        raw_secret = "sk" + "-live-" + "x9" * 6
        text = "PLAIN=1 # type: int\nHIDDEN=a # type: int, secret\nOPAQUE=x # type: secret\n"
        text += "DB_PASSWORD=x # type: int\n"
        env = {
            "PLAIN": "1",
            "HIDDEN": raw_secret,
            "OPAQUE": "",
            "DB_PASSWORD": raw_secret,
            "SERVICE_TOKEN": raw_secret,
        }
        report = check_env_contract(text, env)
        output = report.format() + repr(report) + "".join(str(f) for f in report.findings)
        self.assertNotIn(raw_secret, output)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (EXTRA, "SERVICE_TOKEN"),
                (TYPE_MISMATCH, "DB_PASSWORD"),
                (TYPE_MISMATCH, "HIDDEN"),
                (TYPE_MISMATCH, "OPAQUE"),
            ],
        )
        for finding in report.findings:
            self.assertIn(MASK, finding.message)

    def test_secret_flag_with_other_type(self) -> None:
        specs = parse_env_example("PIN=0000 # type: int, secret\nPORT=1 # type: int\n")
        self.assertTrue(specs["PIN"].secret)
        self.assertEqual(specs["PIN"].type, "int")
        self.assertFalse(specs["PORT"].sensitive)

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        report = check_env_contract("CONFIG_BLOB=x # type: secret\n", {"CONFIG_BLOB": "   "})
        self.assertEqual(report.findings[0].message, f"CONFIG_BLOB expected secret, got {MASK}")

    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertEqual(report.findings[0].message, "PORT expected int, got 'abc'")


if __name__ == "__main__":
    unittest.main()
