import unittest

from repo_ready.env_contract_checker_d25o2_093 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"  # plain string
PORT=8000  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_SALT=  # type: secret
DB_PASSWORD=changeme
GREETING=hello#world
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "TRUE",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SALT": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
}


def _with(**overrides: str) -> dict[str, str]:
    candidate = dict(VALID)
    candidate.update(overrides)
    return candidate


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].example, "demo app")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["PORT"].example, "8000")
        self.assertEqual(specs["SIGNING_SALT"].example, "")
        # ``#`` without preceding whitespace is part of an unquoted value.
        self.assertEqual(specs["GREETING"].example, "hello#world")

    def test_double_quoted_escapes_and_hash_inside_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB="x # not a comment" # type: secret\n')
        self.assertEqual(specs["A"].example, 'say "hi"\n')
        self.assertEqual(specs["B"].example, "x # not a comment")
        self.assertEqual(specs["B"].type, "secret")

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            {name: spec.type for name, spec in specs.items()},
            {
                "APP_NAME": None,
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_SALT": "secret",
                "DB_PASSWORD": None,
                "GREETING": None,
            },
        )
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)

    def test_secret_flag(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["SIGNING_SALT"].secret)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_repr_hides_example_value(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2\n")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))

    def test_malformed_lines_raise_without_content(self) -> None:
        cases = {
            "not a pair hunter2\n": "expected KEY=VALUE",
            'A="hunter2\n': "unterminated double-quoted",
            "A='hunter2\n": "unterminated single-quoted",
            "A='x' hunter2\n": "unexpected text",
            "A=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "ok")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        specs = {"PORT": EnvVarSpec("PORT", type="int")}
        self.assertTrue(check_env_contract(specs, {"PORT": "1"}).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, _with(ZED="1", EXTRA="2"))
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(EXTRA_KEY, "EXTRA"), (EXTRA_KEY, "ZED")],
        )

    def test_type_mismatches(self) -> None:
        report = check_env_contract(
            EXAMPLE, _with(PORT="80a", DEBUG="maybe", DATABASE_URL="localhost")
        )
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(TYPE_MISMATCH, "DATABASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertIn("must be of type int, got '80a'", report.format())

    def test_type_values_accepted(self) -> None:
        text = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for candidate in (
            {"N": "-42", "B": "off", "U": "https://example.com/path"},
            {"N": "+7", "B": "Yes", "U": "redis://cache:6379"},
        ):
            with self.subTest(candidate=candidate):
                self.assertTrue(check_env_contract(text, candidate).ok)
        report = check_env_contract(text, {"N": "", "B": "", "U": ""})
        self.assertEqual(len(report.findings), 3)

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        candidate = _with(PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [f.kind for f in report.findings], [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH]
        )
        self.assertEqual(report, check_env_contract(EXAMPLE, dict(reversed(candidate.items()))))

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, _with(PORT=8080))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, 1: "x"})  # type: ignore[dict-item]


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_value_masked(self) -> None:
        raw = "hunter2-value"
        report = check_env_contract(
            "SESSION_TIMEOUT=30 # type: int\nAPI_KEY_URL=x # type: url\n",
            {"SESSION_TIMEOUT": raw, "API_KEY_URL": raw},
        )
        self.assertEqual(len(report.findings), 2)
        for finding in report.findings:
            self.assertNotIn(raw, finding.message)
            self.assertNotIn(raw, repr(finding))
            self.assertIn(MASK, finding.message)
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_extra_key_values_never_shown(self) -> None:
        raw = "hunter2-extra"
        report = check_env_contract(EXAMPLE, _with(STRIPE_SECRET=raw, HOSTNAME=raw))
        self.assertEqual([f.key for f in report.findings], ["HOSTNAME", "STRIPE_SECRET"])
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_valid_secret_values_never_reported(self) -> None:
        report = check_env_contract(EXAMPLE, _with(PORT="bad"))
        output = report.format() + repr(report)
        self.assertNotIn(VALID["SIGNING_SALT"], output)
        self.assertNotIn(VALID["DB_PASSWORD"], output)


if __name__ == "__main__":
    unittest.main()
