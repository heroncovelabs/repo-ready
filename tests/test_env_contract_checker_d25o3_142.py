import unittest

from repo_ready.env_contract_checker_d25o3_142 import (
    MASK,
    EnvFinding,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG='false'  # type: bool
SITE_URL=https://example.org  # type: url
SESSION_SIGNER=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info  # optional
CACHE_TTL=60 # type: int, optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "http://localhost:8000/path",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "SESSION_SIGNER",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "CACHE_TTL",
            ],
        )
        self.assertEqual(specs["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8080", "int", True, 3))
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].default, "https://example.org")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].default, "")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["CACHE_TTL"].type, "int")
        self.assertFalse(specs["CACHE_TTL"].required)

    def test_hash_inside_unquoted_value_is_not_a_comment(self) -> None:
        specs = parse_env_example("CHANNEL=room#1 # type: str\nCOLOR=#fff\n")
        self.assertEqual(specs["CHANNEL"].default, "room#1")
        self.assertEqual(specs["COLOR"].default, "")

    def test_empty_text_yields_empty_contract(self) -> None:
        self.assertEqual(parse_env_example("\n# only comments\n\n"), {})

    def test_rejects_malformed_lines_without_echoing_values(self) -> None:
        cases = {
            "JUST_A_WORD hunter2\n": "line 1: expected KEY=value",
            "1BAD=hunter2\n": "line 1: expected KEY=value",
            "A=1\nA=hunter2\n": "line 2: duplicate key 'A'",
            'TOKEN="hunter2\n': "line 1: unterminated quoted value",
            'TOKEN="x" hunter2\n': "line 1: unexpected text after quoted value",
            "PORT=1 # type: float\n": "line 1: unsupported type 'float'",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertEqual(str(ctx.exception), message)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_optional_keys_may_be_present_and_are_type_checked(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug", CACHE_TTL="soon")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvFinding(
                    "type_mismatch", "CACHE_TTL", "CACHE_TTL: expected int, got 'soon'"
                )
            ],
        )

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvFinding("missing_key", "APP_NAME", "APP_NAME: required key is missing"),
                EnvFinding("missing_key", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [("extra_key", "ALPHA"), ("extra_key", "ZETA")],
        )
        self.assertEqual(check_env_contract(self.specs, env, allow_extra=True), [])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", SITE_URL="not a url")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvFinding("type_mismatch", "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                EnvFinding("type_mismatch", "PORT", "PORT: expected int, got '80a'"),
                EnvFinding(
                    "type_mismatch", "SITE_URL", "SITE_URL: expected url, got 'not a url'"
                ),
            ],
        )

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=on # type: bool\nU=x # type: url\n")
        for n in ("0", "-12", "+7", " 42 "):
            for b in ("TRUE", "false", "1", "0", "Yes", "no", "on", "OFF"):
                env = {"N": n, "B": b, "U": "postgres://db.internal:5432/app"}
                with self.subTest(n=n, b=b):
                    self.assertEqual(check_env_contract(specs, env), [])

    def test_findings_are_deterministic(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "DEBUG": "x"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.key, f.kind) for f in first],
            sorted((f.key, f.kind) for f in first),
        )

    def test_non_string_value_raises_without_echoing_it(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))  # type: ignore[dict-item]
        self.assertNotIn("8080", str(ctx.exception))


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "github_token", "CLIENT_SECRET", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "SITE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_and_sensitive_named_values_are_masked(self) -> None:
        raw = "hunter2" + "-x9"
        specs = parse_env_example(
            "SIGNER=  # type: secret\n"
            "AUTH_RETRIES=3  # type: int\n"
            "SERVICE_TOKEN_URL=  # type: url\n"
            "PLAIN=1  # type: int\n"
        )
        env = {
            "SIGNER": raw,
            "AUTH_RETRIES": raw,
            "SERVICE_TOKEN_URL": raw,
            "PLAIN": "abc",
            "EXTRA_PASSWORD": raw,
        }
        findings = check_env_contract(specs, env)
        output = format_findings(findings)
        self.assertNotIn(raw, output)
        self.assertNotIn(raw, repr(findings))
        self.assertEqual(
            output.splitlines(),
            [
                f"type_mismatch AUTH_RETRIES: expected int, got {MASK}",
                "extra_key EXTRA_PASSWORD: undocumented key",
                "type_mismatch PLAIN: expected int, got 'abc'",
                f"type_mismatch SERVICE_TOKEN_URL: expected url, got {MASK}",
            ],
        )

    def test_secret_type_marks_spec_sensitive(self) -> None:
        specs = parse_env_example("SIGNER=  # type: secret\nPORT=1\n")
        self.assertTrue(specs["SIGNER"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_example_defaults_never_leak_into_findings(self) -> None:
        default = "hunter2" + "-default"
        specs = parse_env_example(f"DB_PASSWORD={default}\n")
        output = format_findings(check_env_contract(specs, {}))
        self.assertEqual(output, "missing_key DB_PASSWORD: required key is missing")
        self.assertNotIn(default, output)


if __name__ == "__main__":
    unittest.main()
