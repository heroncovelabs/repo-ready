import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24e1_060 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG="false"  # type: bool
DATABASE_URL='postgres://localhost/db'  # type: url
SESSION_SIGNER=changeme  # type: secret
API_TOKEN=
LOG_LEVEL=info  # optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/main",
    "SESSION_SIGNER": "hunter2",
    "API_TOKEN": "tok" + "-" + "abc123",
}


class ParseTests(unittest.TestCase):
    def test_parses_types_order_and_lines(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "API_TOKEN", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(
            'A="has # hash"  # type: str\n'
            "B='single # kept'\n"
            'C="esc \\"q\\" \\\\ end"\n'
            "D=plain#nospace\n"
            "E=  spaced value  # trailing\n"
        )
        self.assertEqual(specs["A"].example, "has # hash")
        self.assertEqual(specs["B"].example, "single # kept")
        self.assertEqual(specs["C"].example, 'esc "q" \\ end')
        self.assertEqual(specs["D"].example, "plain#nospace")
        self.assertEqual(specs["E"].example, "spaced value")

    def test_comment_and_blank_lines_ignored(self) -> None:
        specs = parse_env_example("\n# KEY=value\n   # indented comment\n\nX=1\n")
        self.assertEqual(list(specs), ["X"])

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(parse_env_example("N=1 # type: int, optional")["N"].required)

    def test_type_annotation_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # Type: INT")["N"].type, "int")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("N=1 # type: float")

    def test_malformed_lines_raise(self) -> None:
        for text in ("JUSTAKEY", "1BAD=x", 'Q="open', "S='open", 'Q="x" junk'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "line 1"):
                parse_env_example(text)

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('DB_PASSWORD="hunter2 # unterminated')
        self.assertNotIn("hunter2", str(caught.exception))

    def test_spec_repr_hides_example(self) -> None:
        spec = parse_env_example("SESSION_SIGNER=hunter2 # type: secret")["SESSION_SIGNER"]
        self.assertNotIn("hunter2", repr(spec))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_diagnostics([]), "")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(MISSING_KEY, "API_TOKEN"), (MISSING_KEY, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", DATABASE_URL="not a url", SESSION_SIGNER="")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
            ],
        )
        port = next(d for d in diagnostics if d.key == "PORT")
        self.assertEqual(port.message, "key 'PORT' expects type int but got '80a'")

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for number in ("0", "-12", "+7", " 42 "):
            for flag in ("TRUE", "no", "On", "1"):
                with self.subTest(number=number, flag=flag):
                    env = {"N": number, "B": flag, "U": "redis://cache:6379/0"}
                    self.assertEqual(check_env_contract(specs, env), [])

    def test_rejected_url_values(self) -> None:
        specs = parse_env_example("U=x # type: url")
        for value in ("", "localhost", "http://", "/relative/path", "http://[bad"):
            with self.subTest(value=value):
                self.assertEqual([d.kind for d in check_env_contract(specs, {"U": value})], [TYPE_MISMATCH])

    def test_sorted_by_kind_then_key_regardless_of_order(self) -> None:
        env = {"EXTRA": "x", "PORT": "nope"}
        env.update({k: v for k, v in VALID_ENV.items() if k not in ("PORT", "DEBUG")})
        diagnostics = check_env_contract(self.specs, env)
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(diagnostics, check_env_contract(self.specs, reversed_env))
        self.assertEqual(
            [d.kind for d in diagnostics],
            [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH],
        )

    def test_accepts_specs_built_directly(self) -> None:
        specs = {"PORT": EnvVarSpec("PORT", "int")}
        self.assertEqual([d.kind for d in check_env_contract(specs, {"PORT": "x"})], [TYPE_MISMATCH])


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_token", "AWS_SECRET_ACCESS_KEY", "PRIVATE_KEY", "AUTH"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("plain", False), "'plain'")

    def test_secret_annotated_value_is_masked(self) -> None:
        # SIGNING_SEED has no sensitive name segment; only the annotation marks it.
        specs = parse_env_example("SIGNING_SEED=x # type: secret\n")
        self.assertFalse(is_sensitive_name("SIGNING_SEED"))
        self.assertTrue(specs["SIGNING_SEED"].sensitive)
        output = format_diagnostics(check_env_contract(specs, {"SIGNING_SEED": ""}))
        self.assertEqual(output, f"type_mismatch: key 'SIGNING_SEED' expects type secret but got {MASK}")

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example("DB_PASSWORD=x # type: int\nAPI_KEY=x # type: url\n")
        env = {"DB_PASSWORD": raw, "API_KEY": "hunter2"}
        diagnostics = check_env_contract(specs, env)
        output = format_diagnostics(diagnostics) + "".join(repr(d) for d in diagnostics)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(raw, output)
        self.assertNotIn("hunter2", output)
        self.assertEqual(output.count(MASK), 4)

    def test_extra_and_missing_diagnostics_never_include_values(self) -> None:
        specs = parse_env_example("REQUIRED=1\n")
        diagnostics = check_env_contract(specs, {"GITHUB_TOKEN": "hunter2", "NOTES": "plain-value"})
        output = format_diagnostics(diagnostics)
        self.assertNotIn("hunter2", output)
        self.assertNotIn("plain-value", output)
        self.assertIn("missing_key: required key 'REQUIRED' is not set", output)
        self.assertIn("extra_key: key 'GITHUB_TOKEN' is not documented in .env.example", output)

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("WORKERS=1 # type: int\n")
        output = format_diagnostics(check_env_contract(specs, {"WORKERS": "many"}))
        self.assertEqual(output, "type_mismatch: key 'WORKERS' expects type int but got 'many'")


if __name__ == "__main__":
    unittest.main()
