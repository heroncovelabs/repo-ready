import unittest

from repo_ready.env_contract_checker_d26o7b_142 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080            # type: int
DEBUG=false                 # type: bool, optional
SITE_URL="https://example.com/#home"  # type: url
API_TOKEN=                  # type: secret
GREETING='hello # world'
DB_PASSWORD=changeme
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://example.com",
    "API_TOKEN": "hunter2",
    "GREETING": "hi",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_types_and_values_in_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "API_TOKEN", "GREETING", "DB_PASSWORD"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertFalse(specs["DEBUG"].required)
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].example, "")

    def test_quoted_values_keep_hash_characters(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["GREETING"].example, "hello # world")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\" \\\\ bye"  # type: str\n')
        self.assertEqual(specs["MSG"].example, 'say "hi" \\ bye')

    def test_bare_value_hash_handling(self) -> None:
        specs = parse_env_example("TAG=a#b # comment\nEMPTY=# type: int\nCOLOR='#fff'\n")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["EMPTY"].type, "int")
        self.assertEqual(specs["COLOR"].example, "#fff")

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        specs = parse_env_example("\n# FOO=bar\n   # type: int\n\nBAR=1\n")
        self.assertEqual(list(specs), ["BAR"])
        self.assertEqual(specs["BAR"].line, 5)

    def test_last_assignment_wins(self) -> None:
        specs = parse_env_example("A=1 # type: int\nA=x\n")
        self.assertEqual(specs["A"].type, "str")
        self.assertEqual(specs["A"].example, "x")

    def test_malformed_input_raises_with_line_number(self) -> None:
        cases = {
            "OK=1\nNOEQUALS\n": "line 2",
            "1BAD=x\n": "invalid key",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "after quoted",
            "A=1 # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_diagnostics([]), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("missing", "APP_NAME", "APP_NAME is required but not set"),
                Diagnostic("missing", "PORT", "PORT is required but not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZZZ="1", AAA="2")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("extra", "AAA"), ("extra", "ZZZ")])
        self.assertIn("not documented", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="not a url")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.code, d.key, d.message) for d in diagnostics],
            [
                ("type_mismatch", "DEBUG", "DEBUG expected bool, got 'maybe'"),
                ("type_mismatch", "PORT", "PORT expected int, got 'eighty'"),
                ("type_mismatch", "SITE_URL", "SITE_URL expected url, got 'not a url'"),
            ],
        )

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for n, b, u in [("-3", "YES", "postgres://db:5432/app"), ("+0", "off", "http://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(specs, {"N": n, "B": b, "U": u}), [])
        for n, b, u in [("1.5", "2", "example.com"), ("", "", "http://")]:
            with self.subTest(n=n, b=b, u=u):
                codes = {d.key: d.code for d in check_env_contract(specs, {"N": n, "B": b, "U": u})}
                self.assertEqual(codes, {"N": "type_mismatch", "B": "type_mismatch", "U": "type_mismatch"})

    def test_diagnostics_are_deterministic_and_sorted(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "DB_PASSWORD": "hunter2"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first, key=lambda d: d.key))

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {"PORT": 8080})  # type: ignore[dict-item]


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "SESSION_COOKIE", "AUTH"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "MONKEY_COUNT", "APP_NAME", "KEYBOARD"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotation_marks_any_name_sensitive(self) -> None:
        specs = parse_env_example("SIGNING_MATERIAL=x # type: secret\nPLAIN=x\n")
        self.assertTrue(specs["SIGNING_MATERIAL"].sensitive)
        self.assertFalse(specs["PLAIN"].sensitive)
        raw = "sk" + "-live-" + "abc123" * 3
        self.assertEqual(check_env_contract(specs, {"SIGNING_MATERIAL": raw, "PLAIN": "y"}), [])

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example("DB_PASSWORD_LENGTH=1 # type: int\nAPI_KEY=x # type: url\n")
        diagnostics = check_env_contract(specs, {"DB_PASSWORD_LENGTH": raw, "API_KEY": raw})
        output = format_diagnostics(diagnostics)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(raw, output)
        self.assertNotIn("hunter2", output)
        self.assertIn(MASK, output)
        self.assertEqual(diagnostics[0].message, f"API_KEY expected url, got {MASK}")

    def test_extra_keys_never_show_values(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract({}, {"STRIPE_SECRET": raw, "PLAIN": raw})
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertIn("extra: PLAIN is not documented in .env.example", output)

    def test_url_credentials_are_masked(self) -> None:
        specs = parse_env_example("DATABASE_URL=postgres://localhost/app # type: int\n")
        raw = "postgres://admin:hunter2@db.internal/app"
        output = format_diagnostics(check_env_contract(specs, {"DATABASE_URL": raw}))
        self.assertNotIn("hunter2", output)
        self.assertNotIn("admin", output)
        self.assertIn(f"postgres://{MASK}@db.internal/app", output)

    def test_examples_are_not_leaked_in_diagnostics(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        output = format_diagnostics(check_env_contract(specs, {}))
        self.assertEqual(output, "missing: DB_PASSWORD is required but not set")


if __name__ == "__main__":
    unittest.main()
