import textwrap
import unittest

from repo_ready.env_contract_checker_m23_d00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

# Stand-in secret values, assembled so no credential-like literal sits in the source.
RAW_TOKEN = "tok-" + "abc123" * 3
RAW_PASSWORD = "hunter2"

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="demo app"      # the display name
    PORT=8000                # type: int
    DEBUG=false              # type: bool, optional
    DATABASE_URL=            # type: url

    # Credentials
    export API_TOKEN=''      # type: secret
    DB_PASSWORD=changeme
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": RAW_TOKEN,
    "DB_PASSWORD": RAW_PASSWORD,
}


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD"],
        )

    def test_type_annotations_and_defaults(self) -> None:
        self.assertEqual(self.entries["PORT"], EnvEntry("PORT", "8000", "int", True, 3))
        self.assertEqual(self.entries["DEBUG"].type, "bool")
        self.assertEqual(self.entries["DATABASE_URL"].type, "url")
        self.assertEqual(self.entries["DATABASE_URL"].default, "")
        self.assertEqual(self.entries["API_TOKEN"].type, "secret")
        self.assertEqual(self.entries["APP_NAME"].type, "str")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.entries["DEBUG"].required)
        self.assertTrue(self.entries["PORT"].required)

    def test_quoted_values(self) -> None:
        entries = parse_env_example(
            'A="x # not a comment"  # type: str\n'
            "B='literal \\n'\n"
            'C="line\\nbreak \\"q\\""\n'
        )
        self.assertEqual(entries["A"].default, "x # not a comment")
        self.assertEqual(entries["B"].default, "literal \\n")
        self.assertEqual(entries["C"].default, 'line\nbreak "q"')

    def test_inline_comment_boundaries_in_bare_values(self) -> None:
        self.assertEqual(parse_env_example("COLOR=a#b # c\n")["COLOR"].default, "a#b")
        self.assertEqual(parse_env_example("COLOR=#fff\n")["COLOR"].default, "")

    def test_malformed_lines_raise_without_echoing_values(self) -> None:
        cases = {
            "NO_EQUALS\n": "expected KEY=VALUE",
            "1BAD=x\n": "invalid key",
            "A=1\nA=2\n": "duplicate key",
            'A="hunter2\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "A=1 # type: float\n": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(fragment, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(item.kind, item.key, item.line) for item in report.diagnostics],
            [(MISSING_KEY, "API_TOKEN", 8), (MISSING_KEY, "PORT", 3)],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, UNDOCUMENTED="visible-value", STRIPE_KEY=RAW_TOKEN)
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(item.kind, item.key, item.line) for item in report.diagnostics],
            [(EXTRA_KEY, "STRIPE_KEY", 0), (EXTRA_KEY, "UNDOCUMENTED", 0)],
        )
        self.assertNotIn("visible-value", report.format())
        self.assertNotIn(RAW_TOKEN, report.format())

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", API_TOKEN=""
        )
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(item.kind, item.key) for item in report.diagnostics],
            [
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        port = next(item for item in report.diagnostics if item.key == "PORT")
        self.assertIn("expected an integer", port.message)
        self.assertIn("'eighty'", port.message)

    def test_accepted_type_spellings(self) -> None:
        contract = parse_env_example("N=1 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for value in ("0", "-12", "+7"):
            self.assertTrue(check_env_contract(contract, {"N": value, "B": "on", "U": "https://a.b"}).ok)
        for value in ("TRUE", "no", "1", "Off"):
            self.assertTrue(check_env_contract(contract, {"N": "1", "B": value, "U": "redis://h:6379"}).ok)
        self.assertFalse(check_env_contract(contract, {"N": "1.5", "B": "on", "U": "https://a.b"}).ok)

    def test_report_order_is_deterministic(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        kinds = [item.kind for item in first.diagnostics]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8000})


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_TOKEN", "DB_PASSWORD", "aws_secret_access_key", "AUTH_HEADER", "PRIVATE_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "DATABASE_URL", "MONKEY", "KEYBOARD_LAYOUT"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value(self) -> None:
        plain = EnvEntry("PORT", "", "int", True, 1)
        secret = EnvEntry("SESSION", "", "secret", True, 1)
        named = EnvEntry("DB_PASSWORD", "", "str", True, 1)
        self.assertEqual(mask_value(plain, "x"), "'x'")
        self.assertEqual(mask_value(secret, RAW_TOKEN), MASK)
        self.assertEqual(mask_value(named, RAW_PASSWORD), MASK)
        self.assertEqual(mask_value(None, RAW_PASSWORD), MASK)

    def test_secret_annotated_value_is_masked_in_type_mismatch(self) -> None:
        contract = "SESSION=   # type: secret\nAPI_TOKEN=  # type: int\n"
        report = check_env_contract(contract, {"SESSION": "", "API_TOKEN": RAW_TOKEN})
        self.assertEqual(len(report.diagnostics), 2)
        for item in report.diagnostics:
            self.assertIn(MASK, item.message)
        self.assertNotIn(RAW_TOKEN, report.format())

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        contract = "DB_PASSWORD=  # type: url\nSIGNING_SECRET=  # type: bool\n"
        candidate = {
            "DB_PASSWORD": RAW_PASSWORD,
            "SIGNING_SECRET": RAW_TOKEN,
            "EXTRA_TOKEN": RAW_TOKEN,
        }
        report = check_env_contract(contract, candidate)
        rendered = [report.format(), repr(report)]
        rendered.extend(item.message for item in report.diagnostics)
        for text in rendered:
            self.assertNotIn(RAW_PASSWORD, text)
            self.assertNotIn(RAW_TOKEN, text)


if __name__ == "__main__":
    unittest.main()
