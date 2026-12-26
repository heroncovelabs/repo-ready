import unittest

from repo_ready.env_contract_checker_d26o7c_018 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    render_report,
    value_matches_type,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # the service name
PORT=8080  # type: int
DEBUG='false' # type: bool
DATABASE_URL=postgres://localhost/db # type: url
SESSION_SIGNER=changeme # type: secret
API_TOKEN=
LOG_LEVEL=info # type: str, optional
"""


def kinds(findings):
    return [(f.kind, f.key) for f in findings]


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_SIGNER",
                "API_TOKEN",
                "LOG_LEVEL",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo app"))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_hash_inside_quotes_and_unquoted_values(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment" # type: str\n'
            "B=abc#def\n"
            'C="line\\nbreak \\"q\\""\n'
            "D=# type: int, optional\n"
        )
        self.assertEqual(specs["A"].default, "x # not a comment")
        self.assertEqual(specs["B"].default, "abc#def")
        self.assertEqual(specs["C"].default, 'line\nbreak "q"')
        self.assertEqual(specs["D"].default, "")
        self.assertEqual(specs["D"].type, "int")
        self.assertFalse(specs["D"].required)

    def test_malformed_lines_raise_without_leaking_values(self) -> None:
        cases = [
            "NOT A LINE",
            "1BAD=x",
            'A="hunter2',
            "A='hunter2",
            'A="hunter2" trailing',
            "A=1\nA=2",
            "A=hunter2 # type: float",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_secret_default_hidden_from_repr(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(specs))


class TestTypes(unittest.TestCase):
    def test_value_matches_type(self) -> None:
        good = [("int", "-42"), ("bool", "Yes"), ("bool", "0"),
                ("url", "https://example.com/x"), ("secret", "s"), ("str", "")]
        bad = [("int", "4.2"), ("int", ""), ("bool", "maybe"),
               ("url", "example.com"), ("url", "http://"), ("secret", "")]
        for env_type, value in good:
            with self.subTest(env_type=env_type, value=value):
                self.assertTrue(value_matches_type(value, env_type))
        for env_type, value in bad:
            with self.subTest(env_type=env_type, value=value):
                self.assertFalse(value_matches_type(value, env_type))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AUTH_HEADER"]:
            self.assertTrue(is_sensitive_name(name), name)
        for name in ["PORT", "DEBUG", "DATABASE_URL", "LOG_LEVEL"]:
            self.assertFalse(is_sensitive_name(name), name)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "demo",
            "PORT": "80",
            "DEBUG": "true",
            "DATABASE_URL": "postgres://db.internal:5432/app",
            "SESSION_SIGNER": "hunter2",
            "API_TOKEN": "hunter3",
        }

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, self.valid)
        self.assertEqual(findings, [])
        self.assertEqual(render_report(findings), "OK")

    def test_optional_key_empty_value_is_accepted(self) -> None:
        env = dict(self.valid, LOG_LEVEL="")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_and_extra_keys(self) -> None:
        env = dict(self.valid, UNDOCUMENTED="1", ANOTHER="2")
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            kinds(findings),
            [
                ("extra", "ANOTHER"),
                ("missing", "APP_NAME"),
                ("missing", "PORT"),
                ("extra", "UNDOCUMENTED"),
            ],
        )

    def test_type_mismatches_show_non_sensitive_values(self) -> None:
        env = dict(self.valid, PORT="eighty", DEBUG="maybe", DATABASE_URL="nowhere")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            kinds(findings),
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", findings[2].message)

    def test_secret_values_are_masked_everywhere(self) -> None:
        specs = parse_env_example(
            "SIGNER=x # type: secret\n"
            "DB_PASSWORD=x # type: int\n"
            "STRIPE_API_KEY=x # type: url\n"
        )
        raw = "hunter2-" + "raw" * 3
        env = {"SIGNER": "", "DB_PASSWORD": raw, "STRIPE_API_KEY": raw, "EXTRA_TOKEN": raw}
        findings = check_env_contract(specs, env)
        self.assertEqual(
            kinds(findings),
            [
                ("type_mismatch", "DB_PASSWORD"),
                ("extra", "EXTRA_TOKEN"),
                ("type_mismatch", "SIGNER"),
                ("type_mismatch", "STRIPE_API_KEY"),
            ],
        )
        report = render_report(findings)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(findings))
        self.assertIn(f"DB_PASSWORD: expected int, got {MASK}", report)
        self.assertIn(f"SIGNER: expected secret, got {MASK}", report)

    def test_deterministic_output(self) -> None:
        env = dict(self.valid, PORT="x", ZED="1", ALPHA="2")
        first = render_report(check_env_contract(self.specs, env))
        second = render_report(check_env_contract(self.specs, dict(reversed(list(env.items())))))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
