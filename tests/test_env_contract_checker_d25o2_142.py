import unittest

from repo_ready.env_contract_checker_d25o2_142 import (
    MASK,
    check_env_contract,
    check_env_file,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG='false' # type: bool
API_URL=https://api.example.test # type: url
SESSION_SECRET=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # type: str?
RETRIES=3 # type: int?
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.test/v1",
    "SESSION_SECRET": "hunter2",
    "DB_PASSWORD": "hunter3",
}


def codes(diagnostics):
    return [(d.code, d.key) for d in diagnostics]


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "API_URL",
                "SESSION_SECRET",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "RETRIES",
            ],
        )
        self.assertEqual(entries["APP_NAME"].example, "demo # not a comment")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["PORT"].example, "8080")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].example, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["API_URL"].type, "url")
        self.assertEqual(entries["SESSION_SECRET"].type, "secret")
        self.assertEqual(entries["DB_PASSWORD"].example, "")
        self.assertTrue(entries["PORT"].required)
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertFalse(entries["RETRIES"].required)
        self.assertEqual(entries["RETRIES"].type, "int")
        self.assertEqual(entries["PORT"].line, 3)

    def test_inline_comment_needs_leading_whitespace(self) -> None:
        entries = parse_env_example("TAG=a#b # type: str\nTOKEN= # type: secret\n")
        self.assertEqual(entries["TAG"].example, "a#b")
        self.assertEqual(entries["TOKEN"].example, "")
        self.assertEqual(entries["TOKEN"].type, "secret")

    def test_repr_hides_example_value(self) -> None:
        entries = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(entries["API_TOKEN"]))

    def test_rejects_malformed_input(self) -> None:
        bad = {
            "NOT AN ENTRY\n": "line 1",
            "A=1\nA=2\n": "duplicate",
            "A=1 # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "1A=x\n": "KEY=value",
        }
        for text, fragment in bad.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class TestValidate(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.contract, VALID), [])
        with_optional = dict(VALID, LOG_LEVEL="debug", RETRIES="-2")
        self.assertEqual(check_env_contract(self.contract, with_optional), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "DB_PASSWORD")}
        self.assertEqual(
            codes(check_env_contract(self.contract, candidate)),
            [("missing_key", "DB_PASSWORD"), ("missing_key", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, UNKNOWN="1", ZETA="2")
        diagnostics = check_env_contract(self.contract, candidate)
        self.assertEqual(codes(diagnostics), [("extra_key", "UNKNOWN"), ("extra_key", "ZETA")])
        self.assertIn("'1'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID,
            PORT="eighty",
            DEBUG="maybe",
            API_URL="not a url",
            SESSION_SECRET="",
            RETRIES="1.5",
        )
        diagnostics = check_env_contract(self.contract, candidate)
        self.assertEqual(
            codes(diagnostics),
            [
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "RETRIES"),
                ("type_mismatch", "SESSION_SECRET"),
            ],
        )
        port = next(d for d in diagnostics if d.key == "PORT")
        self.assertEqual(port.message, "expected int, got 'eighty'")

    def test_non_string_value_is_type_mismatch(self) -> None:
        diagnostics = check_env_contract(self.contract, dict(VALID, PORT=8080))
        self.assertEqual(codes(diagnostics), [("type_mismatch", "PORT")])

    def test_output_is_deterministic(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        reordered = dict(reversed(list(candidate.items())))
        first = format_diagnostics(check_env_contract(self.contract, candidate))
        second = format_diagnostics(check_env_contract(self.contract, reordered))
        self.assertEqual(first, second)

    def test_check_env_file_parses_and_validates(self) -> None:
        self.assertEqual(
            codes(check_env_file("PORT=1 # type: int\n", {})), [("missing_key", "PORT")]
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AUTH"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_appear_in_output(self) -> None:
        contract = parse_env_example(
            "SIGNING=x # type: secret\n"
            "DB_PASSWORD=x # type: int\n"
            "API_KEY=x # type: url\n"
        )
        raw_values = {
            "SIGNING": "",
            "DB_PASSWORD": "hunter2",
            "API_KEY": "hunter3-not-a-url",
            "EXTRA_TOKEN": "hunter4",
            "OTHER_SECRET": 1234,
        }
        diagnostics = check_env_contract(contract, raw_values)
        self.assertEqual(len(diagnostics), 5)
        output = format_diagnostics(diagnostics)
        for value in ("hunter2", "hunter3", "hunter4", "1234"):
            self.assertNotIn(value, output)
        for diagnostic in diagnostics:
            self.assertNotIn("hunter", repr(diagnostic))
        self.assertIn(f"expected int, got {MASK}", output)
        self.assertIn(f"undocumented key with value {MASK}", output)

    def test_non_sensitive_values_are_shown(self) -> None:
        contract = parse_env_example("PORT=1 # type: int\n")
        output = format_diagnostics(check_env_contract(contract, {"PORT": "abc"}))
        self.assertEqual(output, "type_mismatch: PORT: expected int, got 'abc'")


if __name__ == "__main__":
    unittest.main()
