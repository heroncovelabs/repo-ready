import unittest

from repo_ready.env_contract_checker_d24a6_060 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG='false' # type: bool, optional
DATABASE_URL=postgres://localhost/db  # type: url
SESSION_KEY=  # type: secret
API_TOKEN=changeme
GREETING="say \\"hi\\" # not a comment"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_KEY": "hunter2",
    "API_TOKEN": "hunter2-token",
    "GREETING": "hello",
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY",
             "API_TOKEN", "GREETING"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["GREETING"].example, 'say "hi" # not a comment')
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["SESSION_KEY"].example, "")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SESSION_KEY": "secret",
                "API_TOKEN": "str",
                "GREETING": "str",
            },
        )

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["GREETING"].line, 8)

    def test_hash_starts_comment_only_after_whitespace(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].example, "")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "NOT A LINE\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            'A="unterminated\n',
            'A="x" trailing\n',
            "A=1 # type: float\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "env contract: OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID)
        del env["DEBUG"]
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID)
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("missing", "APP_NAME"), ("missing", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID, ZETA="1", ALPHA="2")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("undocumented", "ALPHA"), ("undocumented", "ZETA")],
        )
        allowed = check_env_contract(self.specs, env, allow_undocumented=True)
        self.assertTrue(allowed.ok)

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SESSION_KEY="",
        )
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_KEY"),
            ],
        )
        port = next(f for f in report.findings if f.key == "PORT")
        self.assertEqual(port.message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_values(self) -> None:
        for port in ("0", "+1", "-5", " 42 "):
            with self.subTest(port=port):
                self.assertTrue(check_env_contract(self.specs, dict(VALID, PORT=port)).ok)
        for debug in ("TRUE", "off", "1", "No"):
            with self.subTest(debug=debug):
                self.assertTrue(check_env_contract(self.specs, dict(VALID, DEBUG=debug)).ok)

    def test_findings_are_deterministic_and_ordered_by_kind(self) -> None:
        env = dict(VALID, PORT="x", EXTRA="1")
        del env["APP_NAME"]
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [f.kind for f in first.findings],
            ["missing", "undocumented", "type_mismatch"],
        )
        self.assertTrue(first.format().startswith("env contract: 3 problem(s)\n- [missing]"))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_TOKEN", "client_secret", "STRIPE_API_KEY",
                     "AWS_ACCESS_KEY_ID", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(mask_value("PLAIN", "hunter2", secret=True), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")
        masked = mask_value("DATABASE_URL", "postgres://admin:hunter2@db:5432/app")
        self.assertEqual(masked, f"postgres://admin:{MASK}@db:5432/app")

    def test_secret_values_never_appear_in_diagnostics(self) -> None:
        specs = parse_env_example(
            "SESSION_KEY=  # type: secret\n"
            "DB_PASSWORD=x  # type: int\n"
            "SIGNING=x  # type: secret\n"
            "BACKEND=x  # type: url\n"
        )
        secret_annotated = "hunter2-annotated"
        sensitive_named = "hunter2-named"
        url_password = "hunter2-url"
        extra_value = "hunter2-extra"
        env = {
            "SESSION_KEY": "",
            "DB_PASSWORD": sensitive_named,
            "SIGNING": secret_annotated,
            "BACKEND": f"admin:{url_password}@nowhere",
            "GITHUB_TOKEN": extra_value,
        }
        report = check_env_contract(specs, env)
        output = report.format() + "\n" + repr(report)
        for raw in (sensitive_named, secret_annotated, url_password, extra_value):
            self.assertNotIn(raw, output)
        self.assertIn(f"DB_PASSWORD: expected int, got '{MASK}'", output)
        self.assertIn(f"SESSION_KEY: expected secret, got '{MASK}'", output)
        self.assertIn("GITHUB_TOKEN: key is not documented", output)


if __name__ == "__main__":
    unittest.main()
