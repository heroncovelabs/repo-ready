import unittest

from repo_ready.env_contract_checker_d26o8b_154 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"  # plain string
PORT=8080 # type: int
DEBUG=false  # type: bool
API_URL='https://example.com/api#v1' # type: url
SIGNING_SECRET=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "API_URL": "https://api.example.org",
    "SIGNING_SECRET": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_SECRET", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", "8080", True, 3))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].default, "https://example.com/api#v1")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SECRET"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        specs = parse_env_example("COLOR=#fff # type: str\nEMPTY= # type: int\n")
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["EMPTY"].default, "")
        self.assertEqual(specs["EMPTY"].type, "int")

    def test_rejects_malformed_lines(self) -> None:
        for text in ("NOVALUE\n", "1BAD=x\n", 'Q="open\n', "A=1\nA=2\n", "A=1 # type: float\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_error_messages_never_contain_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("missing", "PORT")])

    def test_optional_key_may_be_missing_but_is_still_type_checked(self) -> None:
        specs = parse_env_example("WORKERS=4 # type: int, optional\n")
        self.assertEqual(check_env_contract(specs, {}), [])
        diagnostics = check_env_contract(specs, {"WORKERS": "many"})
        self.assertEqual([d.kind for d in diagnostics], ["type_mismatch"])

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, REGION="eu-west-1")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("extra", "REGION")])
        self.assertEqual(diagnostics[0].value, "eu-west-1")

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", API_URL="not a url", SIGNING_SECRET="")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_SECRET"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", diagnostics[2].message)

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for env in ({"N": "-42", "B": "YES"}, {"N": "+7", "B": "off"}, {"N": "0", "B": "0"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_output_is_deterministic_and_sorted(self) -> None:
        env = {"ZED": "1", "ALPHA": "2", "PORT": "x"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [d.kind for d in first]
        self.assertEqual(kinds, sorted(kinds, key=["missing", "extra", "type_mismatch"].index))
        self.assertEqual([d.key for d in first if d.kind == "extra"], ["ALPHA", "ZED"])


class TestSecretMasking(unittest.TestCase):
    def test_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("DB_PASSWORD"))
        self.assertTrue(is_sensitive("GITHUB_TOKEN"))
        self.assertTrue(is_sensitive("stripe_api_key"))
        self.assertTrue(is_sensitive("PLAIN", EnvVarSpec("PLAIN", "secret")))
        self.assertFalse(is_sensitive("MONKEY_COUNT"))
        self.assertFalse(is_sensitive("PORT", EnvVarSpec("PORT", "int")))

    def test_secret_annotated_value_is_masked(self) -> None:
        raw = " hunter2 "
        diagnostics = check_env_contract("SIGNING=x # type: secret\n", {"SIGNING": raw})
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("type_mismatch", "SIGNING")])
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn("hunter2", format_diagnostics(diagnostics))
        self.assertNotIn("hunter2", repr(diagnostics))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "ghp_" + "Q" * 8
        diagnostics = check_env_contract("AUTH_URL=x # type: url\n", {"AUTH_URL": raw})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn(raw, diagnostics[0].message)
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_extra_sensitive_key_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("", {"LEGACY_SECRET": raw, "MODE": "fast"})
        report = format_diagnostics(diagnostics)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))
        self.assertIn(f"LEGACY_SECRET: undocumented key (value '{MASK}')", report)
        self.assertIn("MODE: undocumented key (value 'fast')", report)

    def test_no_raw_secret_anywhere_in_full_report(self) -> None:
        raw = "s3cr3t" + "-value"
        env = {
            "PORT": raw,
            "DEBUG": raw,
            "API_URL": raw,
            "SIGNING_SECRET": raw,
            "DB_PASSWORD": raw,
            "EXTRA_TOKEN": raw,
        }
        diagnostics = check_env_contract(EXAMPLE, env)
        report = format_diagnostics(diagnostics)
        # Non-sensitive keys show their value; sensitive ones never do.
        for diagnostic in diagnostics:
            if diagnostic.key in ("SIGNING_SECRET", "DB_PASSWORD", "EXTRA_TOKEN"):
                self.assertNotIn(raw, diagnostic.message)
                self.assertNotIn(raw, repr(diagnostic))
        self.assertIn(f"EXTRA_TOKEN: undocumented key (value '{MASK}')", report)

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example("SIGNING=hunter2 # type: secret\n")["SIGNING"]
        self.assertNotIn("hunter2", repr(spec))

    def test_format_diagnostics(self) -> None:
        diagnostics = check_env_contract("PORT=1 # type: int\n", {})
        self.assertEqual(format_diagnostics(diagnostics), "missing: PORT: required key is missing")
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
