import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o4_006 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    export PORT=8080            # type: int
    DEBUG="false"               # type: bool
    DATABASE_URL='postgres://localhost/app'  # type: url
    API_TOKEN=changeme          # type: secret
    DB_PASSWORD=                # sensitive by name
    GREETING="hello # world"    # plain string
    LOG_LEVEL=info              # optional

    """
)

SECRET = "hunter2-" + "x" * 12


def valid_env() -> dict:
    return {
        "PORT": "9000",
        "DEBUG": "true",
        "DATABASE_URL": "https://db.example.com/app",
        "API_TOKEN": SECRET,
        "DB_PASSWORD": "pa" + "ss-word",
        "GREETING": "hi",
    }


def codes(diagnostics) -> list:
    return [(d.code, d.key) for d in diagnostics]


class TestParse(unittest.TestCase):
    def test_parses_keys_types_and_defaults(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8080", 2))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")
        self.assertEqual(specs["DB_PASSWORD"].default, "")

    def test_hash_inside_quotes_is_part_of_value(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["GREETING"].default, "hello # world")
        self.assertEqual(specs["GREETING"].type, "str")

    def test_bare_value_keeps_hash_without_preceding_space(self) -> None:
        specs = parse_env_example("ANCHOR=page#top # type: str\n")
        self.assertEqual(specs["ANCHOR"].default, "page#top")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\""\nB=\'a\\nb\'\n')
        self.assertEqual(specs["A"].default, 'say "hi"')
        self.assertEqual(specs["B"].default, "a\\nb")

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(parse_env_example("X=1 # type: int, optional")["X"].required)

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("X=1 # Type: INT")["X"].type, "int")

    def test_comments_and_blank_lines_only(self) -> None:
        self.assertEqual(parse_env_example("# nothing\n\n   # here\n"), {})

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unsupported type 'float'"):
            parse_env_example("X=1 # type: float")

    def test_malformed_lines_raise_without_echoing_text(self) -> None:
        for text in ("JUST_A_WORD hunter2", "1BAD=hunter2", 'X="hunter2', 'X="a" hunter2'):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "^line 1: ") as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key X"):
            parse_env_example("X=1\nX=2\n")

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.specs, valid_env())
        self.assertEqual(diagnostics, [])
        self.assertEqual(format_diagnostics(diagnostics), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(valid_env(), LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["API_TOKEN"]
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(codes(diagnostics), [("missing", "API_TOKEN"), ("missing", "PORT")])
        self.assertEqual(diagnostics[1].message, "PORT: required key is missing")

    def test_extra_undocumented_keys(self) -> None:
        env = dict(valid_env(), ZETA="z", ALPHA="a")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(codes(diagnostics), [("extra", "ALPHA"), ("extra", "ZETA")])
        self.assertEqual(diagnostics[0].message, "ALPHA: undocumented key (value 'a')")

    def test_type_mismatches(self) -> None:
        env = dict(
            valid_env(),
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            API_TOKEN="",
        )
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            codes(diagnostics),
            [
                ("type_mismatch", "API_TOKEN"),
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        messages = {d.key: d.message for d in diagnostics}
        self.assertEqual(messages["PORT"], "PORT: expected int, got 'eighty'")
        self.assertEqual(messages["DEBUG"], "DEBUG: expected bool, got 'maybe'")
        self.assertEqual(messages["API_TOKEN"], f"API_TOKEN: expected secret, got {MASK}")

    def test_accepted_type_values(self) -> None:
        for port in ("0", "-1", "+42", " 7 "):
            for debug in ("TRUE", "no", "1", "off"):
                env = dict(valid_env(), PORT=port, DEBUG=debug)
                with self.subTest(port=port, debug=debug):
                    self.assertEqual(check_env_contract(self.specs, env), [])

    def test_rejected_urls(self) -> None:
        for url in ("", "localhost", "http://", "://host", "http://exa mple.com"):
            env = dict(valid_env(), DATABASE_URL=url)
            with self.subTest(url=url):
                self.assertEqual(
                    codes(check_env_contract(self.specs, env)),
                    [("type_mismatch", "DATABASE_URL")],
                )

    def test_combined_results_are_sorted_and_deterministic(self) -> None:
        env = valid_env()
        del env["GREETING"]
        env.update(PORT="x", EXTRA="1")
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            codes(first),
            [("extra", "EXTRA"), ("missing", "GREETING"), ("type_mismatch", "PORT")],
        )
        self.assertEqual(
            format_diagnostics(first).splitlines(),
            [
                "[extra] EXTRA: undocumented key (value '1')",
                "[missing] GREETING: required key is missing",
                "[type_mismatch] PORT: expected int, got 'x'",
            ],
        )

    def test_non_string_value_raises(self) -> None:
        with self.assertRaisesRegex(TypeError, "PORT"):
            check_env_contract(self.specs, dict(valid_env(), PORT=8080))

    def test_long_values_are_truncated(self) -> None:
        env = dict(valid_env(), PORT="9" * 100 + "x")
        (diagnostic,) = check_env_contract(self.specs, env)
        self.assertIn("9" * 60 + "...", diagnostic.message)
        self.assertNotIn("9" * 61, diagnostic.message)


class TestMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def assert_never_leaks(self, diagnostics, *raw_values) -> None:
        report = format_diagnostics(diagnostics)
        dumped = repr([d.to_dict() for d in diagnostics])
        for raw in raw_values:
            self.assertNotIn(raw, report)
            self.assertNotIn(raw, dumped)

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_TOKEN", "AWS_SECRET_ACCESS_KEY", "STRIPE_APIKEY",
                     "SIGNING_KEY", "GITHUB_AUTH", "PRIVATE_KEY", "user_credentials"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_masked_even_with_plain_name(self) -> None:
        specs = parse_env_example("SEED=x # type: secret\nCOUNT=1 # type: int\n")
        raw = "hunter2"
        diagnostics = check_env_contract(specs, {"SEED": raw, "COUNT": raw})
        self.assertEqual(diagnostics[0].message, f"COUNT: expected int, got {MASK}")
        self.assert_never_leaks(diagnostics, raw)

    def test_sensitive_named_value_masked_on_type_error(self) -> None:
        specs = parse_env_example("DB_PASSWORD=1 # type: int\n")
        raw = "hunter2"
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": raw})
        self.assertEqual(diagnostics[0].message, f"DB_PASSWORD: expected int, got {MASK}")
        self.assert_never_leaks(diagnostics, raw)

    def test_secret_typed_mismatch_with_other_type_is_masked(self) -> None:
        specs = {"SESSION_SEED": EnvVarSpec("SESSION_SEED", "secret")}
        diagnostics = check_env_contract(specs, {"SESSION_SEED": ""})
        self.assertEqual(diagnostics[0].message, f"SESSION_SEED: expected secret, got {MASK}")

    def test_extra_sensitive_named_value_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        env = dict(valid_env(), AWS_SECRET_ACCESS_KEY=raw)
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            diagnostics[0].message, f"AWS_SECRET_ACCESS_KEY: undocumented key (value {MASK})"
        )
        self.assert_never_leaks(diagnostics, raw)

    def test_secret_reused_in_non_sensitive_value_is_masked(self) -> None:
        env = dict(
            valid_env(),
            PORT=SECRET,
            DATABASE_URL="postgres://app:" + SECRET + "@db",
            MIRROR="prefix-" + SECRET,
        )
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            codes(diagnostics), [("extra", "MIRROR"), ("type_mismatch", "PORT")]
        )
        self.assertEqual(
            [d.message for d in diagnostics],
            [f"MIRROR: undocumented key (value {MASK})", f"PORT: expected int, got {MASK}"],
        )
        self.assert_never_leaks(diagnostics, SECRET, env["DB_PASSWORD"])

    def test_no_raw_secret_in_full_report(self) -> None:
        password = "pa" + "ss-word"
        env = {
            "PORT": password,
            "DEBUG": SECRET,
            "API_TOKEN": SECRET,
            "DB_PASSWORD": password,
            "GITHUB_TOKEN": "tok-" + "a1b2" * 4,
        }
        diagnostics = check_env_contract(self.specs, env)
        self.assertIn(("missing", "GREETING"), codes(diagnostics))
        self.assert_never_leaks(diagnostics, SECRET, password, env["GITHUB_TOKEN"])


if __name__ == "__main__":
    unittest.main()
