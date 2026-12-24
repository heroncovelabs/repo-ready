import unittest

from repo_ready.env_contract_checker_m23_d00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # not a comment"   # the service name
PORT=8080  # type: int
DEBUG=false # type: bool optional
API_URL='https://api.example.test'  # type: url
SIGNING_KEY=  # type: secret

DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "API_URL": "https://api.example.test/v1",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
    "LOG_LEVEL": "debug",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(entries["API_URL"].default, "https://api.example.test")
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["SIGNING_KEY"].default, "")

    def test_double_quote_escapes(self) -> None:
        entries = parse_env_example('GREETING="say \\"hi\\"\\nnow"\n')
        self.assertEqual(entries["GREETING"].default, 'say "hi"\nnow')

    def test_hash_without_leading_space_is_part_of_value(self) -> None:
        entries = parse_env_example("COLOR=red#1\n")
        self.assertEqual(entries["COLOR"].default, "red#1")

    def test_type_annotations_and_required_flags(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["API_URL"].type, "url")
        self.assertEqual(entries["SIGNING_KEY"].type, "secret")
        self.assertIsNone(entries["APP_NAME"].type)
        self.assertTrue(entries["PORT"].required)
        self.assertFalse(entries["DEBUG"].required)
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertEqual(entries["PORT"].line, 3)

    def test_secret_detection(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(entries["SIGNING_KEY"].secret)
        self.assertTrue(entries["DB_PASSWORD"].secret)
        self.assertFalse(entries["PORT"].secret)
        self.assertTrue(is_sensitive("github_token"))
        self.assertFalse(is_sensitive("LOG_LEVEL"))

    def test_unknown_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_are_rejected_without_echoing_content(self) -> None:
        for text in ("JUST_A_WORD hunter2\n", "1BAD=hunter2\n", 'TOKEN="hunter2\n', "A='x' junk\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(caught.exception))

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'PORT'"):
            parse_env_example("PORT=1\nPORT=2\n")


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_optional_keys_may_be_absent(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in {"DEBUG", "LOG_LEVEL"}}
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", API_URL="not-a-url", SIGNING_KEY="")
        diagnostics = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "API_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        by_key = {d.key: d.message for d in diagnostics}
        self.assertEqual(by_key["PORT"], "PORT: expected int, got 'eighty'")
        self.assertEqual(by_key["DEBUG"], "DEBUG: expected bool, got 'maybe'")

    def test_valid_type_variants(self) -> None:
        for port in ("0", "-1", "+42", " 8080 "):
            with self.subTest(port=port):
                env = dict(VALID_ENV, PORT=port)
                self.assertEqual(check_env_contract(EXAMPLE, env), [])
        for flag in ("1", "0", "yes", "No", "on", "OFF"):
            with self.subTest(flag=flag):
                env = dict(VALID_ENV, DEBUG=flag)
                self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_diagnostics_are_deterministic_and_ordered_by_kind(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_KEY="1")
        del env["APP_NAME"]
        reversed_env = dict(reversed(list(env.items())))
        first = check_env_contract(EXAMPLE, env)
        self.assertEqual(first, check_env_contract(EXAMPLE, reversed_env))
        self.assertEqual([d.kind for d in first], [MISSING, EXTRA, TYPE_MISMATCH])

    def test_non_string_values_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID_ENV, PORT=8080))


class SecretMaskingTests(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        spec = "SIGNING_KEY=  # type: secret int\n"
        diagnostics = check_env_contract(spec, {"SIGNING_KEY": ""})
        self.assertEqual(diagnostics[0].message, f"SIGNING_KEY: expected secret, got {MASK}")

    def test_sensitive_named_value_is_masked(self) -> None:
        raw = "hunter" + "2"
        spec = "DB_PASSWORD=  # type: int\nAPI_TOKEN= # type: url\n"
        diagnostics = check_env_contract(spec, {"DB_PASSWORD": raw, "API_TOKEN": raw})
        report = format_diagnostics(diagnostics)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))
        self.assertEqual(report.count(MASK), 2)

    def test_extra_and_missing_diagnostics_never_include_values(self) -> None:
        raw = "sk" + "-live-" + "abc" * 4
        diagnostics = check_env_contract("SIGNING_KEY= # type: secret\n", {"STRIPE_SECRET": raw})
        report = format_diagnostics(diagnostics)
        self.assertIn("missing: SIGNING_KEY", report)
        self.assertIn("extra: STRIPE_SECRET", report)
        self.assertNotIn(raw, report)

    def test_non_sensitive_values_are_shown(self) -> None:
        diagnostics = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", diagnostics[0].message)
        self.assertNotIn(MASK, diagnostics[0].message)


if __name__ == "__main__":
    unittest.main()
