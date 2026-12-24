import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24a6_087 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_KEY=  # type: secret
SENTRY_URL=  # type: url, optional
GREETING="hello # not a comment"
"""

# Stand-in values only; nothing here is a real credential.
SECRET_VALUE = "hunter2-" + "x" * 8
TOKEN_VALUE = "tok-" + "abc" * 4


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "TRUE",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "SIGNING_KEY": SECRET_VALUE,
        "GREETING": "hi",
    }


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "SENTRY_URL", "GREETING"],
        )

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
                "SENTRY_URL": "url",
                "GREETING": "str",
            },
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo")
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["SIGNING_KEY"].example, "")
        self.assertEqual(self.specs["GREETING"].example, "hello # not a comment")

    def test_escapes_in_double_quotes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\n"\n')
        self.assertEqual(specs["MSG"].example, 'say "hi"\n')

    def test_hash_without_space_is_part_of_unquoted_value(self) -> None:
        self.assertEqual(parse_env_example("COLOR=#fff\n")["COLOR"].example, "#fff")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["SENTRY_URL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertFalse(parse_env_example("X=1 # optional\n")["X"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["GREETING"].line, 8)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected_without_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: expected KEY=value"):
            parse_env_example("A=1\nnot a pair\n")
        with self.assertRaisesRegex(ValueError, "line 1: unterminated"):
            parse_env_example('A="open\n')
        with self.assertRaisesRegex(ValueError, "line 1: unexpected text"):
            parse_env_example('A="x" trailing\n')
        with self.assertRaisesRegex(ValueError, "duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "ok")

    def test_optional_key_may_be_set(self) -> None:
        env = valid_env() | {"SENTRY_URL": "https://sentry.example.com/1"}
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertIn("PORT is required but not set", report.format())

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env() | {"UNKNOWN": "value-1"}
        report = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(EXTRA, "UNKNOWN")])
        self.assertIn("'value-1'", report.diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        env = valid_env() | {
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost",
            "SIGNING_KEY": "",
        }
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        self.assertIn("PORT expected int, got 'eighty'", report.format())

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for number in ("0", "-12", "+7"):
            for flag in ("yes", "Off", "1", "false"):
                env = {"N": number, "B": flag, "U": "redis://cache:6379/0"}
                self.assertTrue(check_env_contract(specs, env).ok, env)

    def test_diagnostics_sorted_and_order_independent(self) -> None:
        env = {"ZED": "1", "PORT": "x", "AAA": "2", "DEBUG": "no"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [d.kind for d in first.diagnostics]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))
        self.assertEqual([d.key for d in first.diagnostics if d.kind == EXTRA], ["AAA", "ZED"])

    def test_non_string_values_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {"PORT": 8080})


class TestMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE + "DB_PASSWORD=  # type: int\nNOTE=\n")

    def assert_hidden(self, text: str, *raw: str) -> None:
        for value in raw:
            self.assertNotIn(value, text)
        self.assertIn(MASK, text)

    def test_secret_annotated_value_masked(self) -> None:
        specs = parse_env_example("SIGNING_KEY= # type: secret\n")
        self.assertFalse(is_sensitive_name("SIGNING_KEY"))
        self.assertEqual(mask_value("SIGNING_KEY", SECRET_VALUE, specs["SIGNING_KEY"]), MASK)

    def test_sensitive_named_value_masked_on_type_mismatch(self) -> None:
        env = {"DB_PASSWORD": SECRET_VALUE}
        report = check_env_contract(self.specs, env)
        mismatch = [d for d in report.diagnostics if d.kind == TYPE_MISMATCH]
        self.assertEqual([d.key for d in mismatch], ["DB_PASSWORD"])
        self.assert_hidden(report.format(), SECRET_VALUE)
        self.assert_hidden(repr(report), SECRET_VALUE)

    def test_sensitive_named_extra_key_masked(self) -> None:
        env = {"GITHUB_TOKEN": TOKEN_VALUE, "STRIPE_API_KEY": SECRET_VALUE}
        report = check_env_contract(self.specs, env)
        self.assertEqual({d.key for d in report.diagnostics if d.kind == EXTRA}, set(env))
        self.assert_hidden(report.format(), TOKEN_VALUE, SECRET_VALUE)

    def test_secret_values_never_appear_anywhere(self) -> None:
        env = {"SIGNING_KEY": SECRET_VALUE, "AUTH_HEADER": TOKEN_VALUE, "PORT": "bad"}
        report = check_env_contract(parse_env_example(EXAMPLE), env)
        rendered = report.format() + repr(report.diagnostics)
        self.assertNotIn(SECRET_VALUE, rendered)
        self.assertNotIn(TOKEN_VALUE, rendered)

    def test_mask_does_not_leak_length(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "a"), mask_value("API_TOKEN", "a" * 50))

    def test_plain_values_shown(self) -> None:
        self.assertEqual(mask_value("NOTE", "hello", self.specs["NOTE"]), "'hello'")
        self.assertEqual(mask_value("NOTE", "x", EnvVarSpec("NOTE", type="secret")), MASK)

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "AWS_SECRET_ACCESS_KEY", "SLACK_TOKEN", "PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
