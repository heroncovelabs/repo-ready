import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24e1_224 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false"  # type: bool
SITE_URL='https://example.com/#top'  # type: url
SESSION_KEY=changeme  # type: secret
DB_PASSWORD=
LOG_LEVEL=info  # optional
GREETING="hello # world"
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "SITE_URL": "https://example.org",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "SESSION_KEY",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "GREETING",
            ],
        )

    def test_types_and_defaults(self) -> None:
        self.assertEqual(
            self.specs["PORT"],
            EnvVarSpec(name="PORT", example="8080", type="int", required=True, line=3),
        )
        self.assertEqual(self.specs["APP_NAME"].type, "str")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["SITE_URL"].type, "url")
        self.assertEqual(self.specs["SESSION_KEY"].type, "secret")

    def test_quoted_values(self) -> None:
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["SITE_URL"].example, "https://example.com/#top")
        self.assertEqual(self.specs["GREETING"].example, "hello # world")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\n"\n')
        self.assertEqual(specs["MSG"].example, 'say "hi"\n')

    def test_unquoted_inline_comment_boundaries(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].example, "")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_empty_value_and_optional(self) -> None:
        self.assertEqual(self.specs["DB_PASSWORD"].example, "")
        self.assertTrue(self.specs["DB_PASSWORD"].required)
        self.assertFalse(self.specs["LOG_LEVEL"].required)

    def test_optional_with_type(self) -> None:
        spec = parse_env_example("WORKERS=4 # type: int, optional\n")["WORKERS"]
        self.assertEqual((spec.type, spec.required), ("int", False))

    def test_comments_and_blank_lines_ignored(self) -> None:
        self.assertEqual(parse_env_example("# only a comment\n\n   # indented\n"), {})

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected(self) -> None:
        for text in ("NOVALUE\n", "1BAD=x\n", 'Q="open\n', 'Q="a" b\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "line 1"):
                parse_env_example(text)

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_parse_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_optional_key_may_be_present(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "APP_NAME")}
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("missing_key", "APP_NAME", "required key is not set"),
                Diagnostic("missing_key", "PORT", "required key is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZONE="eu", HOME_DIR="/srv")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic(
                    "extra_key", "HOME_DIR", "key is not documented in .env.example", "'/srv'"
                ),
                Diagnostic(
                    "extra_key", "ZONE", "key is not documented in .env.example", "'eu'"
                ),
            ],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="not a url")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.code, d.key, d.message) for d in diagnostics],
            [
                ("type_mismatch", "DEBUG", "expected bool, got 'maybe'"),
                ("type_mismatch", "PORT", "expected int, got 'eighty'"),
                ("type_mismatch", "SITE_URL", "expected url, got 'not a url'"),
            ],
        )

    def test_type_values_accepted(self) -> None:
        cases = {
            "int": ["0", "-12", "+7"],
            "bool": ["TRUE", "no", "1", "off"],
            "url": ["http://localhost:8000", "postgres://db/app"],
            "secret": ["x"],
            "str": [""],
        }
        for var_type, values in cases.items():
            specs = {"V": EnvVarSpec(name="V", example="", type=var_type)}
            for value in values:
                with self.subTest(type=var_type, value=value):
                    self.assertEqual(check_env_contract(specs, {"V": value}), [])

    def test_empty_secret_is_type_mismatch(self) -> None:
        env = dict(VALID_ENV, SESSION_KEY="")
        [diagnostic] = check_env_contract(self.specs, env)
        self.assertEqual(
            (diagnostic.code, diagnostic.key, diagnostic.value),
            ("type_mismatch", "SESSION_KEY", MASK),
        )

    def test_diagnostics_are_deterministic(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.specs, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "client_secret"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "SITE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("OPAQUE=x # type: secret\n")
        diagnostics = check_env_contract(specs, {"OPAQUE": ""})
        self.assertEqual(
            format_diagnostics(diagnostics),
            f"type_mismatch: OPAQUE: expected secret, got {MASK}",
        )

    def test_non_sensitive_value_shown(self) -> None:
        specs = parse_env_example("PIN=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"PIN": "abc"})
        self.assertEqual(
            format_diagnostics(diagnostics), "type_mismatch: PIN: expected int, got 'abc'"
        )

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("API_TOKEN_TTL=60 # type: int\n")
        diagnostics = check_env_contract(specs, {"API_TOKEN_TTL": "hunter2"})
        self.assertEqual(diagnostics[0].message, f"expected int, got {MASK}")
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn("hunter2", format_diagnostics(diagnostics))

    def test_secret_type_marks_non_sensitive_name_sensitive(self) -> None:
        specs = {"OPAQUE": EnvVarSpec(name="OPAQUE", example="", type="secret")}
        self.assertFalse(is_sensitive_name("OPAQUE"))
        self.assertTrue(specs["OPAQUE"].sensitive)

    def test_extra_sensitive_key_masked(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        raw = "hunter" + "2"
        env = {"PORT": "1", "AWS_SECRET_ACCESS_KEY": raw, "SERVICE_PASSWORD": raw}
        diagnostics = check_env_contract(specs, env)
        self.assertEqual([d.value for d in diagnostics], [MASK, MASK])
        for diagnostic in diagnostics:
            self.assertNotIn(raw, repr(diagnostic))
            self.assertNotIn(raw, str(diagnostic))
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        specs = parse_env_example(EXAMPLE)
        raw = "hunter2"
        env = {
            "PORT": raw,
            "DEBUG": raw,
            "SITE_URL": raw,
            "SESSION_KEY": raw,
            "DB_PASSWORD": raw,
            "GITHUB_TOKEN": raw,
        }
        diagnostics = check_env_contract(specs, env)
        sensitive_keys = {"SESSION_KEY", "DB_PASSWORD", "GITHUB_TOKEN"}
        for diagnostic in diagnostics:
            if diagnostic.key in sensitive_keys:
                self.assertNotIn(raw, repr(diagnostic))
        self.assertEqual(
            [d.value for d in diagnostics if d.key == "GITHUB_TOKEN"], [MASK]
        )
        self.assertEqual(
            sorted(d.key for d in diagnostics if d.value and raw in d.value),
            ["DEBUG", "PORT", "SITE_URL"],
        )


if __name__ == "__main__":
    unittest.main()
