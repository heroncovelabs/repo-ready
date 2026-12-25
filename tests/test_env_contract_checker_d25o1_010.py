import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o1_010 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false"  # type: bool
    SITE_URL='https://example.com/#home'  # type: url
    SIGNING_KEY=  # type: secret
    DB_PASSWORD=changeme
    LOG_LEVEL=info # optional
    """
)


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_types_and_required_flags(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", None, True, "demo"))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertEqual(specs["SIGNING_KEY"].example, "")
        self.assertIsNone(specs["DB_PASSWORD"].type)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_hash_inside_quotes_and_unquoted_words_is_kept(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment"  # type: secret\nB=color#red\nC=\'raw \\n\'\n'
        )
        self.assertEqual(specs["A"].example, "x # not a comment")
        self.assertEqual(specs["A"].type, "secret")
        self.assertEqual(specs["B"].example, "color#red")
        self.assertEqual(specs["C"].example, "raw \\n")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\nnow"\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi"\nnow')

    def test_type_annotation_is_case_insensitive_and_combines_with_optional(self) -> None:
        specs = parse_env_example("WORKERS=4  # type: INT, optional\n")
        self.assertEqual(specs["WORKERS"].type, "int")
        self.assertFalse(specs["WORKERS"].required)

    def test_malformed_input_raises_value_error(self) -> None:
        cases = {
            "NOT A PAIR\n": "line 1",
            "# ok\n1BAD=x\n": "line 2",
            'A="unterminated\n': "unterminated",
            "A='x' trailing\n": "unexpected text",
            "A=1  # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate key A",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_unknown_type_error_does_not_echo_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("API_TOKEN=hunter2  # type: float\n")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_example_value_is_not_in_repr(self) -> None:
        spec = parse_env_example("DB_PASSWORD=hunter2\n")["DB_PASSWORD"]
        self.assertNotIn("hunter2", repr(spec))

    def test_parse_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.valid_env = {
            "APP_NAME": "demo",
            "PORT": "8080",
            "DEBUG": "yes",
            "SITE_URL": "https://example.com",
            "SIGNING_KEY": "hunter2",
            "DB_PASSWORD": "hunter2",
        }

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, self.valid_env), [])

    def test_optional_key_may_be_set(self) -> None:
        env = dict(self.valid_env, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(self.valid_env)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("APP_NAME", MISSING, "APP_NAME is required but not set"),
                Diagnostic("PORT", MISSING, "PORT is required but not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(self.valid_env, ZEBRA="1", AWS_SECRET_ACCESS_KEY="hunter2")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [("AWS_SECRET_ACCESS_KEY", EXTRA), ("ZEBRA", EXTRA)],
        )
        self.assertNotIn("hunter2", format_diagnostics(diagnostics))

    def test_type_mismatches(self) -> None:
        env = dict(
            self.valid_env,
            PORT="eighty",
            DEBUG="maybe",
            SITE_URL="example.com",
        )
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("DEBUG", TYPE_MISMATCH, "DEBUG expected bool, got 'maybe'"),
                Diagnostic("PORT", TYPE_MISMATCH, "PORT expected int, got 'eighty'"),
                Diagnostic(
                    "SITE_URL", TYPE_MISMATCH, "SITE_URL expected url, got 'example.com'"
                ),
            ],
        )

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for n, b, u in [("-3", "TRUE", "postgres://db:5432/app"), ("+0", "off", "http://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(specs, {"N": n, "B": b, "U": u}), [])

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        env = dict(self.valid_env, SIGNING_KEY="")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [Diagnostic("SIGNING_KEY", TYPE_MISMATCH, f"SIGNING_KEY expected secret, got {MASK}")],
        )

    def test_non_string_value_raises_type_error(self) -> None:
        env = dict(self.valid_env, PORT=8080)
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, env)

    def test_output_is_deterministic(self) -> None:
        env = {"ZZZ": "1", "AAA": "2", "PORT": "x"}
        first = check_env_contract(self.specs, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(first, sorted(first))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "github_token", "CLIENT_SECRET", "PRIVATE_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "APP_NAME", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        raw = "hunter2-not-a-number"
        specs = parse_env_example("API_TOKEN_TTL=60  # type: int\n")
        diagnostics = check_env_contract(specs, {"API_TOKEN_TTL": raw})
        self.assertEqual(
            diagnostics,
            [Diagnostic("API_TOKEN_TTL", TYPE_MISMATCH, f"API_TOKEN_TTL expected int, got {MASK}")],
        )
        self.assertNotIn(raw, format_diagnostics(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_secret_annotated_value_is_masked_even_with_neutral_name(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = {"UPSTREAM": EnvVarSpec("UPSTREAM", type="secret")}
        self.assertTrue(specs["UPSTREAM"].sensitive)
        diagnostics = check_env_contract(specs, {"UPSTREAM": raw, "OTHER_TOKEN": raw})
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw, output)

    def test_no_raw_values_anywhere_in_full_report(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(EXAMPLE)
        env = {
            "PORT": raw,
            "SIGNING_KEY": raw,
            "DB_PASSWORD": raw,
            "SESSION_TOKEN": raw,
        }
        report = format_diagnostics(check_env_contract(specs, env))
        self.assertIn(f"PORT expected int, got '{raw}'", report)
        self.assertEqual(report.count(raw), 1)

    def test_format_diagnostics(self) -> None:
        diagnostics = [
            Diagnostic("A", MISSING, "A is required but not set"),
            Diagnostic("B", EXTRA, "B is set but not documented"),
        ]
        self.assertEqual(
            format_diagnostics(diagnostics),
            "missing: A is required but not set\nextra: B is set but not documented",
        )
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
