import unittest

from repo_ready.env_contract_checker_m23_d00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"  # the display name
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_SEED=changeme # type: secret
API_KEY=
LOG_LEVEL=info # optional

"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SEED": "hunter2",
    "API_KEY": "hunter3",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_and_requirements(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(spec.name, spec.type, spec.required, spec.line) for spec in specs],
            [
                ("APP_NAME", "str", True, 2),
                ("PORT", "int", True, 3),
                ("DEBUG", "bool", True, 4),
                ("DATABASE_URL", "url", True, 5),
                ("SIGNING_SEED", "secret", True, 6),
                ("API_KEY", "str", True, 7),
                ("LOG_LEVEL", "str", False, 8),
            ],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment"  # type: str\n'
            "B='single # kept'\n"
            'C="esc \\"q\\" \\\\ end"\n'
            "D=plain#hash # type: int\n"
            "E=#only-comment\n"
        )
        self.assertEqual(
            [spec.example for spec in specs],
            ["x # not a comment", "single # kept", 'esc "q" \\ end', "plain#hash", ""],
        )
        self.assertEqual(specs[3].type, "int")

    def test_type_annotation_is_case_insensitive(self) -> None:
        (spec,) = parse_env_example("FLAG=1 # TYPE: Bool, optional\n")
        self.assertEqual(spec.type, "bool")
        self.assertFalse(spec.required)

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "not a pair\n",
            'A="unterminated\n',
            'A="x" trailing\n',
            "A=1\nA=2\n",
            "A=1 # type: float\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("TOKEN='hunter2\n")
        self.assertNotIn("hunter2", str(caught.exception))

    def test_spec_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("SIGNING_SEED=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.render(), "env contract satisfied")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "API_KEY")}
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING, "API_KEY"), (MISSING, "PORT")],
        )
        self.assertFalse(report.ok)

    def test_optional_key_may_be_absent(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertNotIn("LOG_LEVEL", [d.key for d in report.diagnostics])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(EXTRA, "ALPHA"), (EXTRA, "ZETA")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_SEED="")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SEED"),
            ],
        )
        messages = {d.key: d.message for d in report.diagnostics}
        self.assertEqual(messages["PORT"], "PORT expected int, got '80a'")

    def test_accepted_type_forms(self) -> None:
        contract = [EnvSpec("N", "int"), EnvSpec("B", "bool"), EnvSpec("U", "url")]
        for n, b, u in (("-3", "yes", "https://x.io"), ("+0", "Off", "redis://h:1/0")):
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b, "U": u}).ok)

    def test_diagnostics_are_deterministic(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_ONE="1")
        del env["DEBUG"]
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [d.kind for d in first.diagnostics], [MISSING, EXTRA, TYPE_MISMATCH]
        )


class MaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        self.assertFalse(is_sensitive_name("SIGNING_SEED"))
        report = check_env_contract("SIGNING_SEED=x # type: secret\n", {"SIGNING_SEED": ""})
        self.assertEqual(report.diagnostics[0].message, f"SIGNING_SEED expected secret, got {MASK}")

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "sk_" + "live" + "_hunter2"
        contract = "DB_PASSWORD=x # type: int\nGITHUB_TOKEN=x # type: url\n"
        env = {"DB_PASSWORD": raw, "GITHUB_TOKEN": raw}
        report = check_env_contract(contract, env)
        self.assertEqual(len(report.diagnostics), 2)
        for diagnostic in report.diagnostics:
            self.assertIn(MASK, diagnostic.message)
            self.assertNotIn(raw, diagnostic.message)
        self.assertNotIn(raw, report.render())
        self.assertNotIn(raw, repr(report))

    def test_extra_and_missing_never_echo_values(self) -> None:
        raw = "hunter2"
        report = check_env_contract("A=1\n", {"UNDOCUMENTED_SECRET": raw})
        self.assertNotIn(raw, report.render())
        self.assertNotIn(raw, repr(report))

    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.render())

    def test_is_sensitive_name(self) -> None:
        for name in ("API_KEY", "db_password", "SECRET", "APIKEY", "AUTH_HEADER", "AwsSecretKey"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD", "DEBUG", "MONKEY_COUNT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
