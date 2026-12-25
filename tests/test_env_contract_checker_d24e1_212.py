import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24e1_212 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo # not a comment"
PORT=8080  # type: int
DEBUG=false # type: bool, optional
BASE_URL='https://example.test/app' # type: url
SIGNING_SEED=changeme # type: secret
DB_PASSWORD=
GREETING="say \\"hi\\""

"""

RAW_SECRET = "hunter2-" + "s3cr3t-value"


def valid_candidate() -> dict:
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "BASE_URL": "https://example.test/app",
        "SIGNING_SEED": "seed",
        "DB_PASSWORD": "pw",
        "GREETING": "hello",
    }


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "BASE_URL",
                "SIGNING_SEED",
                "DB_PASSWORD",
                "GREETING",
            ],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo # not a comment")
        self.assertEqual(self.specs["BASE_URL"].example, "https://example.test/app")
        self.assertEqual(self.specs["GREETING"].example, 'say "hi"')

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("RAW='a\\nb # c'\n")
        self.assertEqual(specs["RAW"].example, "a\\nb # c")

    def test_unquoted_value_and_empty_value(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DB_PASSWORD"].example, "")

    def test_hash_comment_handling_in_unquoted_values(self) -> None:
        specs = parse_env_example("EMPTY=# type: int\nTAG=a#b # type: secret\n")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["EMPTY"].type, "int")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual(specs["TAG"].type, "secret")

    def test_type_annotations_and_optional(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": None,
                "PORT": "int",
                "DEBUG": "bool",
                "BASE_URL": "url",
                "SIGNING_SEED": "secret",
                "DB_PASSWORD": None,
                "GREETING": None,
            },
        )
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected_without_leaking_values(self) -> None:
        cases = {
            "not an entry\n": "expected KEY=value",
            f'TOKEN="{RAW_SECRET}\n': "unterminated quoted value",
            f'TOKEN="{RAW_SECRET}" junk\n': "unexpected text",
            "A=1\nA=2\n": "line 2: duplicate key A",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn(RAW_SECRET, str(ctx.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, valid_candidate()), [])
        self.assertEqual(format_findings([]), "OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = valid_candidate()
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"]
        del candidate["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            [
                EnvFinding("missing", "APP_NAME", "APP_NAME: required key is missing"),
                EnvFinding("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = valid_candidate()
        candidate["ZED"] = "1"
        candidate["EXTRA_TOKEN"] = RAW_SECRET
        findings = check_env_contract(self.specs, candidate)
        self.assertEqual(
            findings,
            [
                EnvFinding("extra", "EXTRA_TOKEN", "EXTRA_TOKEN: key is not documented"),
                EnvFinding("extra", "ZED", "ZED: key is not documented"),
            ],
        )

    def test_type_mismatches(self) -> None:
        candidate = valid_candidate()
        candidate.update(PORT="eighty", DEBUG="maybe", BASE_URL="not a url")
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            [
                EnvFinding(
                    "type_mismatch", "BASE_URL", "BASE_URL: expected url, got 'not a url'"
                ),
                EnvFinding("type_mismatch", "DEBUG", "DEBUG: expected bool, got 'maybe'"),
                EnvFinding("type_mismatch", "PORT", "PORT: expected int, got 'eighty'"),
            ],
        )

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for n, b, u in [
            ("-3", "TRUE", "postgres://db.internal:5432/app"),
            ("+42", "off", "http://localhost"),
            (" 7 ", "Yes", "https://example.test/path?q=1"),
        ]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(specs, {"N": n, "B": b, "U": u}), [])

    def test_empty_value_fails_typed_key(self) -> None:
        findings = check_env_contract(self.specs, {**valid_candidate(), "PORT": ""})
        self.assertEqual([f.kind for f in findings], ["type_mismatch"])

    def test_findings_are_deterministic_and_sorted(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"]
        candidate.update(AAA="1", DEBUG="nope")
        reordered = dict(reversed(list(candidate.items())))
        first = check_env_contract(self.specs, candidate)
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            [(f.key, f.kind) for f in first],
            [("AAA", "extra"), ("DEBUG", "type_mismatch"), ("PORT", "missing")],
        )
        self.assertEqual(
            format_findings(first),
            "[extra] AAA: key is not documented\n"
            "[type_mismatch] DEBUG: expected bool, got 'nope'\n"
            "[missing] PORT: required key is missing",
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "APIKEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ["PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "BASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))
        self.assertTrue(is_sensitive("PLAIN", "secret"))

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("SEED=x # type: secret\nAPI_KEY=1 # type: int\n")
        findings = check_env_contract(specs, {"SEED": RAW_SECRET, "API_KEY": RAW_SECRET})
        self.assertEqual(
            findings,
            [EnvFinding("type_mismatch", "API_KEY", f"API_KEY: expected int, got {MASK!r}")],
        )

    def test_raw_values_never_appear_in_diagnostics(self) -> None:
        specs = parse_env_example(
            f"DB_PASSWORD={RAW_SECRET} # type: int\n"
            f"AUTH_TOKEN={RAW_SECRET} # type: url\n"
            f"SEED='{RAW_SECRET}' # type: secret\n"
        )
        candidate = {
            "DB_PASSWORD": RAW_SECRET,
            "AUTH_TOKEN": RAW_SECRET,
            "SEED": RAW_SECRET,
            "SESSION_COOKIE": RAW_SECRET,
        }
        findings = check_env_contract(specs, candidate)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [
                ("AUTH_TOKEN", "type_mismatch"),
                ("DB_PASSWORD", "type_mismatch"),
                ("SESSION_COOKIE", "extra"),
            ],
        )
        outputs = [format_findings(findings), repr(findings), repr(specs)]
        for output in outputs:
            self.assertNotIn(RAW_SECRET, output)
        self.assertIn(MASK, format_findings(findings))

    def test_non_sensitive_spec_repr_shows_example(self) -> None:
        specs = parse_env_example("PORT=8080 # type: int\n")
        self.assertIn("example='8080'", repr(specs["PORT"]))


if __name__ == "__main__":
    unittest.main()
