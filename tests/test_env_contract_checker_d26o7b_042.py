import unittest

from repo_ready.env_contract_checker_d26o7b_042 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name

PORT=8080  # type: int
DEBUG=false # type: bool, optional
SERVICE_URL='https://example.com/#anchor'  # type: url
SIGNING_MATERIAL=changeme  # type: secret
DB_PASSWORD=placeholder
GREETING="say \\"hi\\" # not a comment"
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SERVICE_URL": "http://localhost:8000",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hello",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_with_types_and_defaults(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SERVICE_URL",
                "SIGNING_MATERIAL",
                "DB_PASSWORD",
                "GREETING",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvSpec("APP_NAME", None, True, "demo app", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual(specs["SERVICE_URL"].default, "https://example.com/#anchor")
        self.assertEqual(specs["SIGNING_MATERIAL"].type, "secret")
        self.assertIsNone(specs["DB_PASSWORD"].type)
        self.assertEqual(specs["GREETING"].default, 'say "hi" # not a comment')

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        specs = parse_env_example("TAG=a#b\nCOLOR='#fff'\nTOKEN= # type: secret\n")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertIsNone(specs["TAG"].type)
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["TOKEN"].default, "")
        self.assertEqual(specs["TOKEN"].type, "secret")

    def test_empty_value_and_comment_only_file(self) -> None:
        self.assertEqual(parse_env_example("# nothing\n\n"), {})
        specs = parse_env_example("EMPTY=\nQUOTED=''  # type: int\n")
        self.assertEqual(specs["EMPTY"].default, "")
        self.assertEqual(specs["QUOTED"].default, "")
        self.assertEqual(specs["QUOTED"].type, "int")

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # TYPE: Int\n")["N"].type, "int")

    def test_malformed_input_raises_with_line_number(self) -> None:
        cases = {
            "OK=1\nnot a pair\n": "line 2",
            "A=1\nA=2\n": "duplicate key A",
            'A="open\n': "unterminated double-quoted",
            "A='open\n": "unterminated single-quoted",
            'A="x" trailing\n': "unexpected text",
            "A=1 # type: float\n": "unknown type 'float'",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, expected):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_accepts_parsed_specs(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(check_env_contract(specs, VALID_ENV), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertEqual(findings[1].message, "PORT is required but not set")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA_TOKEN="hunter2")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "ALPHA_TOKEN"), (EXTRA, "ZETA")])
        self.assertNotIn("hunter2", format_findings(findings))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", SERVICE_URL="localhost")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT"), (TYPE_MISMATCH, "SERVICE_URL")],
        )
        self.assertEqual(findings[1].message, "PORT='80a' is not a valid int")
        self.assertEqual(str(findings[0]), "type_mismatch: DEBUG='maybe' is not a valid bool")

    def test_valid_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-12", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+3", "B": "0", "U": "https://example.com"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_untyped_key_accepts_any_value(self) -> None:
        self.assertEqual(check_env_contract("NOTE=x\n", {"NOTE": ""}), [])

    def test_findings_are_deterministic_and_sorted(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "1"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([f.key for f in first], sorted(f.key for f in first))


class SecretMaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        findings = check_env_contract("CERT_BLOB=x  # type: secret\n", {"CERT_BLOB": ""})
        self.assertEqual(findings[0].kind, TYPE_MISMATCH)
        self.assertIn(MASK, findings[0].message)

    def test_sensitive_named_values_never_appear(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example(
            "DB_PASSWORD=x # type: int\nAPI_TOKEN=x # type: url\nAWS_ACCESS_KEY_ID=x # type: bool\n"
        )
        env = {"DB_PASSWORD": raw, "API_TOKEN": raw, "AWS_ACCESS_KEY_ID": raw}
        findings = check_env_contract(specs, env)
        self.assertEqual(len(findings), 3)
        report = format_findings(findings)
        self.assertNotIn(raw, report)
        for finding in findings:
            self.assertNotIn(raw, repr(finding))
            self.assertIn(MASK, finding.message)

    def test_spec_repr_hides_example_default(self) -> None:
        specs = parse_env_example("SIGNING_MATERIAL=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(specs))

    def test_non_sensitive_value_is_shown(self) -> None:
        self.assertEqual(mask_value("PORT", "80a"), "'80a'")
        self.assertEqual(mask_value("CERT", "x", EnvSpec("CERT", "secret")), MASK)

    def test_is_sensitive_name(self) -> None:
        for name in ("SECRET_KEY", "db_password", "GITHUB_TOKEN", "STRIPE_API_KEY", "SESSION_SALT", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "SERVICE_URL", "KEYBOARD_LAYOUT", "MONKEY_COUNT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
