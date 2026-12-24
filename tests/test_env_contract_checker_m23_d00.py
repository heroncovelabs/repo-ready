import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_m23_d00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
PORT=8000 # type: int
DEBUG=false  # type: bool
export SITE_URL="https://example.com/#home" # type: url
GREETING='hello # not a comment'
SESSION_SIGNER=changeme # type: secret
DB_PASSWORD=placeholder
LOG_LEVEL=info # optional

"""

VALID = {
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://app.example.com",
    "GREETING": "hi",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.spec),
            [
                "PORT",
                "DEBUG",
                "SITE_URL",
                "GREETING",
                "SESSION_SIGNER",
                "DB_PASSWORD",
                "LOG_LEVEL",
            ],
        )

    def test_type_annotations(self) -> None:
        types = {name: var.type for name, var in self.spec.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["SESSION_SIGNER"], "secret")
        self.assertEqual(types["GREETING"], "str")

    def test_quoted_values_keep_hash(self) -> None:
        self.assertEqual(self.spec["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(self.spec["GREETING"].default, "hello # not a comment")

    def test_unquoted_value_strips_inline_comment(self) -> None:
        self.assertEqual(self.spec["PORT"].default, "8000")
        self.assertEqual(self.spec["PORT"].line, 2)

    def test_optional_marker(self) -> None:
        self.assertFalse(self.spec["LOG_LEVEL"].required)
        self.assertTrue(self.spec["PORT"].required)

    def test_empty_value_with_annotation(self) -> None:
        spec = parse_env_example("API_TOKEN= # type: secret\nEMPTY=\n")
        self.assertEqual(spec["API_TOKEN"].type, "secret")
        self.assertEqual(spec["API_TOKEN"].default, "")
        self.assertEqual(spec["EMPTY"].default, "")

    def test_default_not_in_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.spec["SESSION_SIGNER"]))

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("OK=1\nnot a pair\n")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("X=1 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key X"):
            parse_env_example("X=1\nX=2\n")

    def test_unterminated_quote_raises_without_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('X="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.spec)


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        self.assertEqual(check_env_contract(self.spec, VALID), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_optional_key_may_be_present(self) -> None:
        candidate = dict(VALID, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.spec, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "DEBUG")}
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(MISSING, "DEBUG"), (MISSING, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(EXTRA, "ALPHA"), (EXTRA, "ZETA")],
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", SITE_URL="not a url", SESSION_SIGNER=""
        )
        diagnostics = check_env_contract(self.spec, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        port = next(d for d in diagnostics if d.key == "PORT")
        self.assertEqual(port.message, "expected type int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        spec = parse_env_example("N=0 # type: int\nB=0 # type: bool\nU=x # type: url\n")
        for n, b, u in [("-3", "YES", "postgres://db:5432/app"), ("+7", "off", "http://h")]:
            self.assertEqual(check_env_contract(spec, {"N": n, "B": b, "U": u}), [])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.spec, dict(VALID, PORT=8080))

    def test_deterministic_ordering(self) -> None:
        candidate = dict(VALID, EXTRA_ONE="x", PORT="bad")
        del candidate["DEBUG"]
        first = check_env_contract(self.spec, candidate)
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(self.spec, reordered))
        self.assertEqual(
            [(d.kind, d.key) for d in first],
            [(MISSING, "DEBUG"), (EXTRA, "EXTRA_ONE"), (TYPE_MISMATCH, "PORT")],
        )

    def test_format_diagnostics(self) -> None:
        text = format_diagnostics(
            [Diagnostic(MISSING, "PORT", "required key is not set")]
        )
        self.assertEqual(text, "missing: PORT: required key is not set")


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "SSH_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "KEYBOARD_LAYOUT"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_masked(self) -> None:
        # The name is not sensitive on its own; the annotation alone forces masking.
        spec = {"SESSION_SIGNER": EnvVarSpec("SESSION_SIGNER", type="secret")}
        self.assertFalse(is_sensitive_name("SESSION_SIGNER"))
        diagnostics = check_env_contract(spec, {"SESSION_SIGNER": ""})
        self.assertEqual(
            diagnostics[0].message, f"expected a non-empty secret, got {MASK}"
        )

    def test_sensitive_named_value_masked_on_type_mismatch(self) -> None:
        raw = "hunter" + "2-not-an-int"
        spec = parse_env_example("DB_PASSWORD=0 # type: int\nAPI_TOKEN=x # type: url\n")
        diagnostics = check_env_contract(
            spec, {"DB_PASSWORD": raw, "API_TOKEN": raw}
        )
        self.assertEqual(len(diagnostics), 2)
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw, output)
        self.assertEqual(output.count(MASK), 4)

    def test_extra_and_missing_never_show_values(self) -> None:
        raw = "hunter2"
        spec = parse_env_example("DB_PASSWORD=x\n")
        diagnostics = check_env_contract(spec, {"STRAY_VALUE": raw})
        self.assertEqual([d.kind for d in diagnostics], [MISSING, EXTRA])
        self.assertNotIn(raw, format_diagnostics(diagnostics) + repr(diagnostics))


if __name__ == "__main__":
    unittest.main()
