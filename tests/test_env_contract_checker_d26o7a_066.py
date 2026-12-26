import unittest

from repo_ready.env_contract_checker_d26o7a_066 import (
    MASK,
    Diagnostic,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG='false'  # type: bool optional
DATABASE_URL=postgres://localhost/db # type: url
SESSION_KEY=  # type: secret
API_TOKEN=changeme
LOG_LEVEL=info#not-a-comment
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/main",
    "SESSION_KEY": "hunter2",
    "API_TOKEN": "hunter3",
    "LOG_LEVEL": "warn",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.spec),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "API_TOKEN", "LOG_LEVEL"],
        )

    def test_quoted_values_and_comments(self) -> None:
        self.assertEqual(self.spec["APP_NAME"].example, "demo app")
        self.assertIsNone(self.spec["APP_NAME"].type)
        self.assertEqual(self.spec["DEBUG"].example, "false")
        self.assertEqual(self.spec["LOG_LEVEL"].example, "info#not-a-comment")
        self.assertEqual(self.spec["SESSION_KEY"].example, "")

    def test_hash_inside_quotes_is_kept(self) -> None:
        spec = parse_env_example('COLOR="#fff" # type: secret\n')
        self.assertEqual(spec["COLOR"].example, "#fff")
        self.assertEqual(spec["COLOR"].type, "secret")

    def test_type_annotations_and_optional(self) -> None:
        self.assertEqual(self.spec["PORT"].type, "int")
        self.assertEqual(self.spec["DEBUG"].type, "bool")
        self.assertEqual(self.spec["DATABASE_URL"].type, "url")
        self.assertEqual(self.spec["SESSION_KEY"].type, "secret")
        self.assertFalse(self.spec["DEBUG"].required)
        self.assertTrue(self.spec["PORT"].required)
        self.assertEqual(self.spec["PORT"].line, 3)

    def test_secret_flag(self) -> None:
        self.assertTrue(self.spec["SESSION_KEY"].secret)
        self.assertTrue(self.spec["API_TOKEN"].secret)
        self.assertFalse(self.spec["PORT"].secret)

    def test_example_value_not_in_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.spec["API_TOKEN"]))

    def test_malformed_input_raises(self) -> None:
        cases = {
            "NO_EQUALS\n": "line 1",
            "A=1\nA=2\n": "duplicate",
            "1BAD=x\n": "invalid key",
            "X=1 # type: float\n": "unknown type",
            'X="open\n': "unterminated",
            'X="a" b\n': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.spec, VALID), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(self.spec, candidate), [])
        candidate["DEBUG"] = ""
        self.assertEqual(check_env_contract(self.spec, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [("APP_NAME", "missing"), ("PORT", "missing")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZEBRA="1", ALPHA="plain")
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [("ALPHA", "extra"), ("ZEBRA", "extra")],
        )
        self.assertIn("'plain'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", SESSION_KEY=""
        )
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [
                ("DATABASE_URL", "type_mismatch"),
                ("DEBUG", "type_mismatch"),
                ("PORT", "type_mismatch"),
                ("SESSION_KEY", "type_mismatch"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", diagnostics[2].message)

    def test_accepted_type_forms(self) -> None:
        for port in ("0", "-1", "+42", " 7 "):
            with self.subTest(port=port):
                self.assertEqual(check_env_contract(self.spec, dict(VALID, PORT=port)), [])
        for flag in ("TRUE", "off", "1", "No"):
            with self.subTest(flag=flag):
                self.assertEqual(check_env_contract(self.spec, dict(VALID, DEBUG=flag)), [])

    def test_output_is_deterministic(self) -> None:
        candidate = dict(VALID, B="1", A="2")
        del candidate["PORT"]
        reordered = dict(reversed(list(candidate.items())))
        first = check_env_contract(self.spec, candidate)
        self.assertEqual(first, check_env_contract(self.spec, reordered))
        self.assertEqual(first, sorted(first))

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.spec, dict(VALID, PORT=8080))


class TestMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(
            "SIGNING=  # type: secret\n"
            "DB_PASSWORD=  # type: int\n"
            "STRIPE_API_KEY=  # type: url\n"
        )

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "github_token", "API_KEY", "APIKEY", "AWS_SECRET", "PRIVATE_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "HOME", "PATH"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_appear(self) -> None:
        raw_password = "hunter" + "2pw"
        raw_key = "not-" + "a-url-hunter"
        raw_extra = "tok" + "en-value"
        candidate = {
            "SIGNING": "",
            "DB_PASSWORD": raw_password,
            "STRIPE_API_KEY": raw_key,
            "SLACK_TOKEN": raw_extra,
        }
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [
                ("DB_PASSWORD", "type_mismatch"),
                ("SIGNING", "type_mismatch"),
                ("SLACK_TOKEN", "extra"),
                ("STRIPE_API_KEY", "type_mismatch"),
            ],
        )
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        for raw in (raw_password, raw_key, raw_extra):
            self.assertNotIn(raw, output)
        for diagnostic in diagnostics:
            if diagnostic.key != "SIGNING":
                self.assertIn(MASK, diagnostic.message)

    def test_format_diagnostics(self) -> None:
        diagnostics = [
            Diagnostic("A", "missing", "required key is not set"),
            Diagnostic("B", "extra", "undocumented key (value '1')"),
        ]
        self.assertEqual(
            format_diagnostics(diagnostics),
            "missing: A: required key is not set\nextra: B: undocumented key (value '1')",
        )


if __name__ == "__main__":
    unittest.main()
