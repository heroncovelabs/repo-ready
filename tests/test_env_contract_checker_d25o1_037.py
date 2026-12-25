import unittest

from repo_ready.env_contract_checker_d25o1_037 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080  # type: int
DEBUG='false'  # type: bool
DATABASE_URL=postgres://localhost/app  # type: url
SESSION_SIGNER=changeme  # type: secret
DB_PASSWORD=  # sensitive by name
SENTRY_URL=  # type: url, optional
"""

# Plain stand-ins; nothing here resembles a real credential.
SIGNER_VALUE = "hunter2-signer"
PASSWORD_VALUE = "hunter2-password"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "SESSION_SIGNER": SIGNER_VALUE,
        "DB_PASSWORD": PASSWORD_VALUE,
    }


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "DB_PASSWORD", "SENTRY_URL"],
        )
        self.assertEqual(specs["APP_NAME"].example, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["PORT"].line, 3)
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].example, "")
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["SENTRY_URL"].required)

    def test_hash_inside_quotes_and_unspaced_hash_are_values(self) -> None:
        specs = parse_env_example('A="x # y"  # type: secret\nB=abc#def\nC="say \\"hi\\""\n')
        self.assertEqual(specs["A"].example, "x # y")
        self.assertEqual(specs["A"].type, "secret")
        self.assertEqual(specs["B"].example, "abc#def")
        self.assertEqual(specs["C"].example, 'say "hi"')

    def test_example_value_hidden_from_repr(self) -> None:
        spec = parse_env_example(f"TOKEN={SIGNER_VALUE}\n")["TOKEN"]
        self.assertNotIn(SIGNER_VALUE, repr(spec))

    def test_malformed_lines_raise_without_content(self) -> None:
        cases = {
            f"NOEQUALS {SIGNER_VALUE}\n": "expected KEY=value",
            f"1BAD={SIGNER_VALUE}\n": "invalid key",
            f'A="{SIGNER_VALUE}\n': "unterminated",
            f"A='{SIGNER_VALUE}\n": "unterminated",
            f'A="{SIGNER_VALUE}" trailing\n': "unexpected text",
            "A=1  # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(fragment, str(ctx.exception))
                self.assertNotIn(SIGNER_VALUE, str(ctx.exception))


class CheckTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, valid_env()), [])

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), valid_env()), [])

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["DB_PASSWORD"]
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(MISSING_KEY, "DB_PASSWORD"), (MISSING_KEY, "PORT")],
        )

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        env = valid_env()
        self.assertEqual(check_env_contract(EXAMPLE, env), [])
        env["SENTRY_URL"] = "not a url"
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(TYPE_MISMATCH, "SENTRY_URL")])
        self.assertIn("'not a url'", findings[0].message)

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["UNDOCUMENTED"] = "visible"
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(findings, [
            EnvFinding(EXTRA_KEY, "UNDOCUMENTED", "key 'UNDOCUMENTED' is not documented (value 'visible')"),
        ])

    def test_type_errors(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SESSION_SIGNER="")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
            ],
        )
        self.assertIn("expects type int, got 'eighty'", findings[2].message)

    def test_type_values_accepted(self) -> None:
        text = "N=0  # type: int\nB=no  # type: bool\nU=x  # type: url\n"
        for env in (
            {"N": "-12", "B": "YES", "U": "https://example.com/path"},
            {"N": " 7 ", "B": "0", "U": "redis://cache:6379"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(text, env), [])

    def test_findings_are_deterministic(self) -> None:
        env = valid_env()
        env.update(ZED="1", ALPHA="2", PORT="x")
        del env["APP_NAME"]
        reordered = dict(reversed(list(env.items())))
        first = check_env_contract(EXAMPLE, env)
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered))
        self.assertEqual(
            [(f.kind, f.key) for f in first],
            [(MISSING_KEY, "APP_NAME"), (EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZED"), (TYPE_MISMATCH, "PORT")],
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_and_sensitive_values_never_appear(self) -> None:
        text = (
            "SIGNER=x  # type: secret\n"
            "ADMIN_PASSWORD=x  # type: int\n"
            "API_TOKEN=x  # type: url\n"
        )
        leaked = "hunter2-leak"
        env = {
            "SIGNER": "",
            "ADMIN_PASSWORD": leaked + "-a",
            "API_TOKEN": leaked + "-b",
            "EXTRA_SECRET": leaked + "-c",
            "STRIPE_API_KEY": leaked + "-d",
        }
        findings = check_env_contract(text, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (EXTRA_KEY, "EXTRA_SECRET"),
                (EXTRA_KEY, "STRIPE_API_KEY"),
                (TYPE_MISMATCH, "ADMIN_PASSWORD"),
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "SIGNER"),
            ],
        )
        report = format_findings(findings)
        self.assertNotIn(leaked, report)
        self.assertNotIn(leaked, repr(findings))
        for finding in findings:
            self.assertIn(MASK, finding.message)

    def test_secret_annotation_masks_non_sensitive_name(self) -> None:
        findings = check_env_contract("WEBHOOK=x  # type: secret\n", {"WEBHOOK": ""})
        self.assertEqual(findings[0].message, f"key 'WEBHOOK' expects type secret, got {MASK}")

    def test_format_findings(self) -> None:
        findings = check_env_contract("PORT=1  # type: int\n", {})
        self.assertEqual(format_findings(findings), "missing_key: required key 'PORT' is missing")
        self.assertEqual(format_findings([]), "")


if __name__ == "__main__":
    unittest.main()
