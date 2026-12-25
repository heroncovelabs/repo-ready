import unittest

from repo_ready.env_contract_checker_d25o1_162 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    check_env_example,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME="demo app"  # the service name
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SESSION_SIGNER=changeme  # type: secret
export LOG_LEVEL=info  # type: str, optional

API_TOKEN=  # issued by the provider
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/main",
    "SESSION_SIGNER": "hunter2",
    "API_TOKEN": "hunter2",
}


class TestParse(unittest.TestCase):
    def test_parses_types_quotes_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_SIGNER",
                "LOG_LEVEL",
                "API_TOKEN",
            ],
        )
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertEqual(specs["PORT"].line, 3)

    def test_hash_inside_values(self) -> None:
        specs = parse_env_example(
            'A="x # y"  # type: str\nB=abc#def\nC=# type: int\nD="say \\"hi\\""\n'
        )
        self.assertEqual(specs["A"].default, "x # y")
        self.assertEqual(specs["B"].default, "abc#def")
        self.assertEqual(specs["C"].default, "")
        self.assertEqual(specs["C"].type, "int")
        self.assertEqual(specs["D"].default, 'say "hi"')

    def test_malformed_lines_raise_without_content(self) -> None:
        cases = {
            "NOT A PAIR hunter2\n": "line 1",
            "A=1\nA=2\n": "duplicate",
            'A="hunter2\n': "unterminated",
            "A='hunter2' trailing\n": "unexpected text",
            "A=1  # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(fragment, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_spec_repr_hides_default(self) -> None:
        spec = parse_env_example("SESSION_SIGNER=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_example(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug")
        self.assertEqual(check_env_example(EXAMPLE, env), [])

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "API_TOKEN")}
        findings = check_env_example(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "API_TOKEN"), ("missing", "PORT")],
        )
        self.assertEqual(findings[1].message, "PORT: required key is missing")

    def test_extra_undocumented_keys_never_show_values(self) -> None:
        env = dict(VALID_ENV, UNDOCUMENTED="hunter2", ZED="plain")
        findings = check_env_example(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("extra", "UNDOCUMENTED"), ("extra", "ZED")],
        )
        self.assertNotIn("hunter2", format_findings(findings))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url")
        findings = check_env_example(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertEqual(findings[2].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example(
            "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        )
        for env in (
            {"N": "-42", "B": "YES", "U": "redis://cache:6379/0"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_empty_secret_is_a_type_error(self) -> None:
        findings = check_env_example(EXAMPLE, dict(VALID_ENV, SESSION_SIGNER=""))
        self.assertEqual([f.kind for f in findings], ["type_mismatch"])

    def test_findings_are_deterministic(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_example(EXAMPLE, env)
        second = check_env_example(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.key for f in first], sorted(f.key for f in first))


class TestMasking(unittest.TestCase):
    def test_sensitive_named_value_is_masked(self) -> None:
        specs = parse_env_example("DB_PASSWORD=x  # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD": "hunter2"})
        output = format_findings(findings)
        self.assertNotIn("hunter2", output)
        self.assertIn(MASK, output)

    def test_secret_type_masks_even_with_neutral_name(self) -> None:
        spec = EnvVarSpec("SIGNER", type="secret")
        self.assertTrue(spec.sensitive)
        findings = check_env_contract({"SIGNER": spec}, {"SIGNER": ""})
        self.assertEqual(findings[0].message, f"SIGNER: expected secret, got {MASK}")

    def test_sensitive_names_are_masked_for_every_type(self) -> None:
        raw = "hunter2-not-a-number"
        for name in ("API_TOKEN", "API_KEY", "AUTH_HEADER", "CLIENT_SECRET"):
            for var_type in ("int", "bool", "url"):
                with self.subTest(name=name, var_type=var_type):
                    specs = {name: EnvVarSpec(name, type=var_type)}
                    findings = check_env_contract(specs, {name: raw})
                    self.assertEqual(len(findings), 1)
                    output = format_findings(findings) + repr(findings)
                    self.assertNotIn(raw, output)
                    self.assertIn(MASK, output)

    def test_non_sensitive_values_are_shown(self) -> None:
        findings = check_env_contract(
            {"PORT": EnvVarSpec("PORT", type="int")}, {"PORT": "abc"}
        )
        self.assertIn("'abc'", findings[0].message)

    def test_is_sensitive_name(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "aws_secret", "SSH_PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY_COUNT", "LOG_LEVEL", "TOKENIZER"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
