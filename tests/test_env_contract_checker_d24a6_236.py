import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24a6_236 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvDiagnostic,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    export PORT=8000  # type: int
    DEBUG="false" # type: bool
    SITE_URL='https://example.com/#home' # type: url
    SESSION_SIGNER=  # type: secret
    DB_PASSWORD=
    GREETING="say \\"hi\\" # not a comment"
    LOG_LEVEL=info # optional
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://example.org",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hello",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skip_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SIGNER", "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )
        self.assertEqual(self.specs["APP_NAME"].line, 2)

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["SESSION_SIGNER"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_quoted_values_keep_hash_and_unescape(self) -> None:
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')

    def test_unquoted_value_stops_at_inline_comment(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8000")
        self.assertEqual(self.specs["SESSION_SIGNER"].default, "")
        self.assertEqual(parse_env_example("COLOR=a#b\n")["COLOR"].default, "a#b")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["APP_NAME"].required)

    def test_sensitive_specs(self) -> None:
        self.assertTrue(self.specs["SESSION_SIGNER"].sensitive)
        self.assertTrue(self.specs["DB_PASSWORD"].sensitive)
        self.assertFalse(self.specs["PORT"].sensitive)

    def test_malformed_input_raises(self) -> None:
        cases = {
            "not an assignment\n": "expected KEY=value",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "after closing quote",
            "A=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate key",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_error_messages_never_include_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])
        self.assertEqual(check_env_contract(self.specs, {**VALID, "LOG_LEVEL": "debug"}), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            diagnostics,
            [
                EnvDiagnostic(MISSING_KEY, "APP_NAME", "APP_NAME: required key is missing"),
                EnvDiagnostic(MISSING_KEY, "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(self.specs, {**VALID, "EXTRA_FLAG": "1"})
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic(EXTRA_KEY, "EXTRA_FLAG", "EXTRA_FLAG: not documented in .env.example", "1")],
        )

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SITE_URL": "example.com",
            "SESSION_SIGNER": "",
        }
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        self.assertEqual(diagnostics[1].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        for port in ("0", "-1", "+42", " 8080 "):
            with self.subTest(port=port):
                self.assertEqual(check_env_contract(self.specs, {**VALID, "PORT": port}), [])
        for flag in ("TRUE", "no", "On", "0"):
            with self.subTest(flag=flag):
                self.assertEqual(check_env_contract(self.specs, {**VALID, "DEBUG": flag}), [])

    def test_report_is_deterministic_and_sorted_by_kind(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", **{k: VALID[k] for k in ("DEBUG", "SITE_URL")}}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        kinds = [d.kind for d in first]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH].index))

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**VALID, "PORT": 8080})


class TestSecretMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_token", "AWS_SECRET_ACCESS_KEY", "STRIPE_APIKEY", "KEY", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY", "AUTHOR", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", sensitive=True), MASK)
        self.assertEqual(mask_value("plain", sensitive=False), "plain")
        self.assertEqual(
            mask_value("postgres://admin:hunter2@db/app", sensitive=False),
            f"postgres://{MASK}@db/app",
        )

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        specs = parse_env_example("SIGNER=  # type: secret\nPIN=1 # type: int\nAPI_TOKEN= # type: int\n")
        raw = "hunter2-" + "x" * 8
        diagnostics = check_env_contract(specs, {"SIGNER": "", "PIN": raw, "API_TOKEN": raw})
        pin = next(d for d in diagnostics if d.key == "PIN")
        token = next(d for d in diagnostics if d.key == "API_TOKEN")
        self.assertIn(raw, pin.message)
        self.assertEqual(token.value, MASK)
        self.assertNotIn(raw, token.message)

    def test_raw_secrets_never_appear_in_output(self) -> None:
        raw_secret = "s3cr3t-" + "abcd" * 4
        candidate = {
            **VALID,
            "SESSION_SIGNER": raw_secret,
            "DB_PASSWORD": raw_secret,
            "GITHUB_TOKEN": raw_secret,
            "PRIVATE_KEY_PEM": raw_secret,
            "CACHE_URL": "redis://user:" + raw_secret + "@cache:6379",
            "PORT": "not-a-port",
        }
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            sorted(d.key for d in diagnostics if d.kind == EXTRA_KEY),
            ["CACHE_URL", "GITHUB_TOKEN", "PRIVATE_KEY_PEM"],
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw_secret, rendered)
        self.assertIn(MASK, rendered)
        self.assertIn("not-a-port", rendered)

    def test_format_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.specs, {**VALID, "PORT": "x", "NEW": "1"})
        self.assertEqual(
            format_diagnostics(diagnostics),
            "extra_key: NEW: not documented in .env.example\n"
            "type_mismatch: PORT: expected int, got 'x'",
        )
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
