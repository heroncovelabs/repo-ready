import unittest

from repo_ready.env_contract_checker_d25o1_086 import (
    MASK,
    EnvEntry,
    check_env_contract,
    check_env_example,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # the display name
PORT=8080  # type: int
DEBUG=false # type: bool optional
HOMEPAGE='https://example.com/#top' # type: url
SESSION_SIGNING=changeme # type: secret
DB_PASSWORD=
COLOR=blue#green
"""

SECRET_VALUE = "hunter2"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "prod",
        "PORT": "443",
        "DEBUG": "true",
        "HOMEPAGE": "https://example.org",
        "SESSION_SIGNING": SECRET_VALUE,
        "DB_PASSWORD": SECRET_VALUE,
        "COLOR": "red",
    }


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "SESSION_SIGNING", "DB_PASSWORD", "COLOR"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertEqual(entries["HOMEPAGE"].default, "https://example.com/#top")
        self.assertEqual(entries["HOMEPAGE"].type, "url")
        self.assertEqual(entries["SESSION_SIGNING"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].default, "")
        self.assertEqual(entries["COLOR"].default, "blue#green")

    def test_double_quoted_escapes(self) -> None:
        entries = parse_env_example('GREETING="say \\"hi\\"\\n" # type: str\n')
        self.assertEqual(entries["GREETING"].default, 'say "hi"\n')

    def test_empty_value_with_annotation(self) -> None:
        entries = parse_env_example("WORKERS= # type: int\n")
        self.assertEqual(entries["WORKERS"].default, "")
        self.assertEqual(entries["WORKERS"].type, "int")

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "NOT A LINE\n",
            "A=1\nA=2\n",
            "A=1 # type: float\n",
            'A="unterminated\n',
            "A='x' trailing\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_example(EXAMPLE, valid_env())
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "ok")

    def test_optional_key_may_be_absent(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_example(EXAMPLE, env), [])

    def test_missing_and_extra_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        env["UNDOCUMENTED"] = "x"
        findings = check_env_example(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("missing", "APP_NAME"), ("missing", "PORT"), ("extra", "UNDOCUMENTED")],
        )

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", HOMEPAGE="not a url")
        findings = check_env_example(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key, f.expected_type, f.value) for f in findings],
            [
                ("type_mismatch", "DEBUG", "bool", "maybe"),
                ("type_mismatch", "HOMEPAGE", "url", "not a url"),
                ("type_mismatch", "PORT", "int", "eighty"),
            ],
        )

    def test_empty_secret_is_type_mismatch(self) -> None:
        env = valid_env()
        env["SESSION_SIGNING"] = ""
        findings = check_env_example(EXAMPLE, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [("type_mismatch", "SESSION_SIGNING")])

    def test_output_is_deterministic(self) -> None:
        env = valid_env()
        env.update(Z_EXTRA="1", A_EXTRA="2", PORT="x")
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(
            check_env_example(EXAMPLE, env), check_env_example(EXAMPLE, reversed_env)
        )

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(parse_env_example(EXAMPLE), {"PORT": 8080})


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AUTH"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "HOMEPAGE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        findings = check_env_example("PLAIN=y # type: secret\n", {"PLAIN": ""})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].value, MASK)
        self.assertIn(MASK, findings[0].message)

    def test_sensitive_named_value_is_masked(self) -> None:
        secret = "hunter" + "2-" + "not-an-int"
        findings = check_env_example("API_TOKEN=x # type: int\n", {"API_TOKEN": secret})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].value, MASK)
        self.assertIn(MASK, findings[0].message)
        self.assertNotIn(secret, repr(findings))
        self.assertNotIn(secret, format_findings(findings))

    def test_raw_values_never_appear_in_any_diagnostic(self) -> None:
        env = {
            "PORT": "443",
            "SESSION_SIGNING": "",
            "DB_PASSWORD": SECRET_VALUE,
            "ROGUE_SECRET": SECRET_VALUE,
            "OTHER": SECRET_VALUE,
        }
        findings = check_env_example(EXAMPLE, env)
        self.assertTrue(findings)
        rendered = format_findings(findings) + repr(findings)
        self.assertNotIn(SECRET_VALUE, rendered)
        self.assertNotIn("changeme", rendered)


if __name__ == "__main__":
    unittest.main()
