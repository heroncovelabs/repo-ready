import unittest

from repo_ready.env_contract_checker_d27o9a_054 import (
    MASK,
    Diagnostic,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app # not a comment"
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL='https://example.com' # type: url
SESSION_SIGNER=changeme # type: secret
DB_PASSWORD=
GREETING="say \\"hi\\"\\n"
"""

SECRET_VALUE = "hunter2"


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "SITE_URL": "https://example.org/path",
        "SESSION_SIGNER": SECRET_VALUE,
        "DB_PASSWORD": SECRET_VALUE,
        "GREETING": "hello",
    }


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.contract),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SIGNER", "DB_PASSWORD", "GREETING"],
        )

    def test_quoted_values_and_comments(self) -> None:
        self.assertEqual(self.contract["APP_NAME"].example, "demo app # not a comment")
        self.assertEqual(self.contract["SITE_URL"].example, "https://example.com")
        self.assertEqual(self.contract["PORT"].example, "8080")
        self.assertEqual(self.contract["DB_PASSWORD"].example, "")
        self.assertEqual(self.contract["GREETING"].example, 'say "hi"\n')

    def test_unquoted_hash_without_space_is_value(self) -> None:
        contract = parse_env_example("DOCS=http://docs.local/#intro # type: url\n")
        self.assertEqual(contract["DOCS"].example, "http://docs.local/#intro")
        self.assertEqual(contract["DOCS"].type, "url")

    def test_type_annotations_and_optional(self) -> None:
        types = {key: entry.type for key, entry in self.contract.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "SITE_URL": "url",
                "SESSION_SIGNER": "secret",
                "DB_PASSWORD": "str",
                "GREETING": "str",
            },
        )
        self.assertFalse(self.contract["DEBUG"].required)
        self.assertTrue(self.contract["PORT"].required)
        self.assertEqual(self.contract["PORT"], EnvEntry("PORT", "8080", "int", True, 3))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_lines_rejected_without_echoing_content(self) -> None:
        for text in (
            "not a pair\n",
            "1BAD=x\n",
            'A="unterminated\n',
            "A='x' trailing\n",
            "A=1\nA=2\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)
        with self.assertRaises(ValueError) as caught:
            parse_env_example(f"TOKEN='{SECRET_VALUE}\n")
        self.assertNotIn(SECRET_VALUE, str(caught.exception))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        self.assertEqual(check_env_contract(self.contract, valid_env()), ())
        self.assertEqual(format_diagnostics(()), "ok: environment matches .env.example")

    def test_optional_key_may_be_missing(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.contract, env), ())

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.contract, env),
            (
                Diagnostic("missing", "APP_NAME", "APP_NAME: required key is missing"),
                Diagnostic("missing", "PORT", "PORT: required key is missing"),
            ),
        )

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["ZZZ_EXTRA"] = "1"
        env["AAA_EXTRA"] = "2"
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("extra", "AAA_EXTRA"), ("extra", "ZZZ_EXTRA")])

    def test_type_errors(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", SITE_URL="not a url", SESSION_SIGNER="")
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual(
            diagnostics,
            (
                Diagnostic("type_mismatch", "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                Diagnostic("type_mismatch", "PORT", "PORT: expected int, got 'eighty'"),
                Diagnostic("type_mismatch", "SESSION_SIGNER", f"SESSION_SIGNER: expected secret, got {MASK}"),
                Diagnostic("type_mismatch", "SITE_URL", "SITE_URL: expected url, got 'not a url'"),
            ),
        )

    def test_accepted_type_forms(self) -> None:
        contract = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-42", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(contract, env), ())

    def test_deterministic_ordering(self) -> None:
        env = valid_env()
        env["EXTRA"] = "x"
        del env["PORT"]
        env["DEBUG"] = "nope"
        first = check_env_contract(self.contract, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.contract, reordered))
        self.assertEqual([d.key for d in first], ["DEBUG", "EXTRA", "PORT"])


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "github_token", "CLIENT_SECRET", "AUTH", "AWS_CREDENTIALS"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "TOKENIZER"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_in_output(self) -> None:
        raw = "sk_" + "live_" + "Zq9" * 6
        contract = parse_env_example(
            "SIGNER=x # type: secret\n"
            "API_KEY=x # type: int\n"
            "DB_PASSWORD=x # type: url\n"
            "PORT=1 # type: int\n"
        )
        env = {"SIGNER": "", "API_KEY": raw, "DB_PASSWORD": raw, "PORT": "abc", "SERVICE_TOKEN": raw}
        diagnostics = check_env_contract(contract, env)
        report = format_diagnostics(diagnostics)
        self.assertEqual(
            report.splitlines(),
            [
                f"type_mismatch: API_KEY: expected int, got {MASK}",
                f"type_mismatch: DB_PASSWORD: expected url, got {MASK}",
                "type_mismatch: PORT: expected int, got 'abc'",
                "extra: SERVICE_TOKEN: key is not documented in .env.example",
                f"type_mismatch: SIGNER: expected secret, got {MASK}",
            ],
        )
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))

    def test_secret_annotation_masks_non_sensitive_name(self) -> None:
        contract = parse_env_example("WEBHOOK=x # type: secret\n")
        self.assertTrue(contract["WEBHOOK"].sensitive)
        self.assertFalse(parse_env_example("WEBHOOK=x\n")["WEBHOOK"].sensitive)


if __name__ == "__main__":
    unittest.main()
