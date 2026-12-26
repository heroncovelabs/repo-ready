import unittest

from repo_ready.env_contract_checker_d26o8a_030 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/app'  # type: url
SESSION_KEY=  # type: secret
LOG_LEVEL=info # optional

"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_KEY": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_types_and_values(self) -> None:
        specs = {spec.key: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "LOG_LEVEL"]
        )
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"], EnvSpec("PORT", "int", True, 3, "8080"))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/app")
        self.assertEqual(specs["SESSION_KEY"].type, "secret")
        self.assertEqual(specs["SESSION_KEY"].example, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["LOG_LEVEL"].example, "info")

    def test_quoted_values_keep_hashes_and_escapes(self) -> None:
        (single, double, bare) = parse_env_example(
            "A='x # not a comment'\n"
            'B="say \\"hi\\"\\n# still value" # type: str\n'
            "C=abc#def\n"
        )
        self.assertEqual(single.example, "x # not a comment")
        self.assertEqual(double.example, 'say "hi"\n# still value')
        self.assertEqual(bare.example, "abc#def")

    def test_optional_with_type(self) -> None:
        (spec,) = parse_env_example("WORKERS=4 # type: int, optional")
        self.assertEqual((spec.type, spec.required), ("int", False))

    def test_rejects_malformed_lines(self) -> None:
        for text in ("NOEQUALS", "1BAD=x", 'A="open', "A='open", 'A="x" trailing'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_rejects_unknown_type_and_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1 # type: float")
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2")

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_TOKEN="hunter2')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("SESSION_KEY=hunter2 # type: secret")
        self.assertNotIn("hunter2", repr(spec))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "ok")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING, "APP_NAME"), (MISSING, "PORT")],
        )

    def test_optional_key_may_be_absent(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertTrue(check_env_contract(EXAMPLE, VALID_ENV).ok)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")]
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SESSION_KEY="")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_KEY"),
            ],
        )
        messages = {f.key: f.message for f in report.findings}
        self.assertEqual(messages["PORT"], "PORT must be int, got 'eighty'")
        self.assertIn("'maybe'", messages["DEBUG"])

    def test_accepted_type_spellings(self) -> None:
        contract = "N=0 # type: int\nB=true # type: bool\n"
        for n, b in (("-3", "TRUE"), ("+12", "off"), ("0", "1"), ("7", "No")):
            with self.subTest(n=n, b=b):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b}).ok)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        env = {"EXTRA_B": "1", "PORT": "x", "EXTRA_A": "2", "DEBUG": "true"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [f.kind for f in first.findings],
            [MISSING] * 3 + [EXTRA] * 2 + [TYPE_MISMATCH],
        )


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_named_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        contract = "DB_PASSWORD=0 # type: int\nAPI_TOKEN=0 # type: int\nGITHUB_AUTH=x # type: url\n"
        env = {"DB_PASSWORD": raw, "API_TOKEN": raw, "GITHUB_AUTH": raw}
        report = check_env_contract(contract, env)
        self.assertEqual(len(report.findings), 3)
        for finding in report.findings:
            self.assertIn(MASK, finding.message)
            self.assertNotIn(raw, finding.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_secret_typed_key_masked_in_all_output(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        contract = "CLOUD_ID=x # type: secret\n"
        report = check_env_contract(contract, {"CLOUD_ID": raw, "OTHER_PASSWORD": raw})
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int", {"PORT": "abc"})
        self.assertIn("'abc'", report.format())
        self.assertNotIn(MASK, report.format())

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "PRIVATEKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
