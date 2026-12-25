import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_checker_d25o1_062 as checker
from repo_ready.env_contract_checker_d25o1_062 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvIssue,
    EnvKeySpec,
    check_env_contract,
    format_issues,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
PORT=8000  # type: int
export DEBUG=false # type: bool optional
DATABASE_URL="postgres://localhost:5432/app" # type: url
SESSION_SECRET='' # type: secret
API_TOKEN=changeme
APP_NAME="Repo # Ready"  # shown in the UI
"""

VALID_ENV = {
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_SECRET": "hunter2",
    "API_TOKEN": "tok-" + "abc" * 4,
    "APP_NAME": "Repo Ready",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(list(specs), ["PORT", "DEBUG", "DATABASE_URL", "SESSION_SECRET", "API_TOKEN", "APP_NAME"])
        self.assertEqual(specs["PORT"], EnvKeySpec("PORT", "8000", "int", True, 2))
        self.assertEqual(specs["DEBUG"], EnvKeySpec("DEBUG", "false", "bool", False, 3))
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SECRET"].type, "secret")
        self.assertEqual(specs["SESSION_SECRET"].default, "")
        self.assertIsNone(specs["API_TOKEN"].type)
        self.assertEqual(specs["APP_NAME"].default, "Repo # Ready")

    def test_double_quoted_escapes_and_unquoted_hash(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=a#b\nC=\nD= # type: INT\n')
        values = {spec.name: (spec.default, spec.type) for spec in specs}
        self.assertEqual(values, {"A": ('say "hi"\n', None), "B": ("a#b", None), "C": ("", None), "D": ("", "int")})

    def test_errors_name_line_without_value(self) -> None:
        cases = {
            "not a pair\n": "line 1: expected KEY=value",
            "1BAD=x\n": "line 1: expected KEY=value",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
            'A="hunter2\n': "line 1: unterminated double-quoted value",
            "A='hunter2\n": "line 1: unterminated single-quoted value",
            "A='hunter2' trailing\n": "line 1: unexpected text after quoted value",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_spec_is_frozen(self) -> None:
        spec = parse_env_example("A=1\n")[0]
        with self.assertRaises(FrozenInstanceError):
            spec.name = "B"  # type: ignore[misc]


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_issues(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_issues([]), "")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_key_and_optional_key(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "DEBUG")}
        issues = check_env_contract(EXAMPLE, env)
        self.assertEqual(issues, [EnvIssue(MISSING_KEY, "PORT", "PORT: required key is missing")])

    def test_extra_undocumented_keys_and_allow_list(self) -> None:
        env = dict(VALID_ENV, PATH="/usr/bin", ZED="1", AWS_SECRET="hunter2")
        issues = check_env_contract(EXAMPLE, env, allow_extra=["PATH"])
        self.assertEqual([(issue.kind, issue.key) for issue in issues], [(EXTRA_KEY, "AWS_SECRET"), (EXTRA_KEY, "ZED")])
        self.assertNotIn("hunter2", format_issues(issues))

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SESSION_SECRET="")
        issues = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(issue.kind, issue.key) for issue in issues],
            [(TYPE_MISMATCH, key) for key in ("DATABASE_URL", "DEBUG", "PORT", "SESSION_SECRET")],
        )
        messages = {issue.key: issue.message for issue in issues}
        self.assertEqual(messages["PORT"], "PORT: expected int, got 'eighty'")
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["DATABASE_URL"])
        self.assertEqual(messages["SESSION_SECRET"], f"SESSION_SECRET: expected non-empty secret, got {MASK}")

    def test_type_values_accepted(self) -> None:
        for port in ("0", "-1", "+42", " 7 "):
            for flag in ("TRUE", "no", "On", "0"):
                env = dict(VALID_ENV, PORT=port, DEBUG=flag)
                self.assertEqual(check_env_contract(EXAMPLE, env), [], (port, flag))

    def test_issues_sorted_deterministically(self) -> None:
        env = {"ZED": "1", "PORT": "x", "ALPHA": "1"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(issue.kind, issue.key) for issue in first],
            [
                (MISSING_KEY, "API_TOKEN"),
                (MISSING_KEY, "APP_NAME"),
                (MISSING_KEY, "DATABASE_URL"),
                (MISSING_KEY, "SESSION_SECRET"),
                (EXTRA_KEY, "ALPHA"),
                (EXTRA_KEY, "ZED"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )

    def test_non_string_env_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8080})  # type: ignore[dict-item]


class TestMasking(unittest.TestCase):
    def test_is_sensitive(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH", "PRIVATE_PEM"):
            self.assertTrue(is_sensitive(name), name)
        for name in ("PORT", "DATABASE_URL", "KEYBOARD", "MONKEY"):
            self.assertFalse(is_sensitive(name), name)

    def test_secret_annotated_value_masked(self) -> None:
        example = "OPAQUE=x # type: secret\n"
        spec = parse_env_example(example)[0]
        self.assertFalse(is_sensitive(spec.name))
        self.assertTrue(spec.sensitive)
        issues = check_env_contract(example, {"OPAQUE": ""})
        self.assertEqual(format_issues(issues), f"type_mismatch: OPAQUE: expected non-empty secret, got {MASK}")

    def test_sensitive_named_typed_values_masked(self) -> None:
        raw = "sk-" + "Zq9" * 6
        example = "DB_PASSWORD=1 # type: int\nAPI_KEY=1 # type: bool\nAUTH_URL=x # type: url\n"
        env = {"DB_PASSWORD": raw, "API_KEY": raw, "AUTH_URL": raw}
        issues = check_env_contract(example, env)
        self.assertEqual(len(issues), 3)
        for issue in issues:
            self.assertNotIn(raw, issue.message)
            self.assertTrue(issue.message.endswith(f"got {MASK}"), issue.message)
        self.assertNotIn(raw, format_issues(issues))
        self.assertNotIn(raw, repr(issues))

    def test_non_sensitive_value_shown(self) -> None:
        issues = check_env_contract("RETRIES=3 # type: int\n", {"RETRIES": "many"})
        self.assertEqual(format_issues(issues), "type_mismatch: RETRIES: expected int, got 'many'")

    def test_example_defaults_never_in_output(self) -> None:
        default = "hunter2"
        issues = check_env_contract(f"DB_PASSWORD={default}\nPORT={default} # type: int\n", {"PORT": "x"})
        self.assertNotIn(default, format_issues(issues))

    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)


if __name__ == "__main__":
    unittest.main()
