import unittest

from repo_ready.env_contract_checker_d27o10c_156 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_findings,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
APP_NAME=demo
export PORT=8080              # type: int
DEBUG="false"                 # type: bool, optional
HOMEPAGE='https://example.com/#top' # type: url
API_TOKEN="change-me"         # type: secret
SESSION_PASSWORD=placeholder
SIGNING_SEED=seed # type: secret
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "HOMEPAGE": "https://example.org",
    "API_TOKEN": "hunter2",
    "SESSION_PASSWORD": "hunter3",
    "SIGNING_SEED": "hunter4",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "API_TOKEN", "SESSION_PASSWORD", "SIGNING_SEED"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo", "str", True, 2))
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "8080", "int", True, 3))
        self.assertEqual(entries["DEBUG"], EnvEntry("DEBUG", "false", "bool", False, 4))
        self.assertEqual(entries["HOMEPAGE"].default, "https://example.com/#top")
        self.assertEqual(entries["HOMEPAGE"].type, "url")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["SIGNING_SEED"].default, "seed")

    def test_hash_inside_unquoted_value_without_space_is_kept(self) -> None:
        entries = parse_env_example("COLOR=red#1 # note\nEMPTY=\nBLANK= # type: int\n")
        self.assertEqual(entries["COLOR"].default, "red#1")
        self.assertEqual(entries["EMPTY"].default, "")
        self.assertEqual(entries["BLANK"], EnvEntry("BLANK", "", "int", True, 3))

    def test_double_quote_escapes(self) -> None:
        entries = parse_env_example('GREETING="say \\"hi\\" \\\\ # not a comment"\n')
        self.assertEqual(entries["GREETING"].default, 'say "hi" \\ # not a comment')

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "NO_EQUALS\n": "expected KEY=value",
            "1BAD=x\n": "invalid key",
            'OPEN="abc\n': "unterminated",
            'TAIL="abc" junk\n': "unexpected text",
            "A=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate key",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)

    def test_parse_error_does_not_echo_secret_value(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_KEY="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(format_findings([]), "")

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertEqual(findings[1].message, "PORT: required key is missing")

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="z", ALPHA="a")
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertEqual(findings[0].message, "ALPHA: undocumented key (value 'a')")

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", HOMEPAGE="not a url", API_TOKEN="")
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "HOMEPAGE"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        messages = {f.key: f.message for f in findings}
        self.assertEqual(messages["PORT"], "PORT: expected int, got 'eighty'")
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["HOMEPAGE"])
        self.assertEqual(messages["API_TOKEN"], f"API_TOKEN: expected non-empty secret, got {MASK}")

    def test_accepted_type_values(self) -> None:
        contract = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b in (("-5", "TRUE"), ("+0", "off"), (" 42 ", "1")):
            with self.subTest(n=n, b=b):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": "postgres://db:5432/app"}), [])

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        kinds = [f.kind for f in check_env_contract(EXAMPLE, candidate)]
        self.assertEqual(kinds, [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH])

    def test_deterministic_regardless_of_candidate_order(self) -> None:
        candidate = dict(VALID, PORT="x", B_EXTRA="1", A_EXTRA="2")
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(check_env_contract(EXAMPLE, candidate), check_env_contract(EXAMPLE, reversed_candidate))


class MaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_non_sensitive_values_are_shown(self) -> None:
        findings = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc", "REGION": "eu"})
        report = format_findings(findings)
        self.assertIn("got 'abc'", report)
        self.assertIn("(value 'eu')", report)
        self.assertNotIn(MASK, report)

    def test_sensitive_values_never_appear_in_diagnostics(self) -> None:
        raw = "hunter2" + "-raw-value"
        contract = "DB_PASSWORD=x # type: int\nHOOK=x # type: secret\n"
        candidate = {"DB_PASSWORD": raw, "HOOK": "", "STRIPE_SECRET": raw, "GITHUB_TOKEN": raw}
        findings = check_env_contract(contract, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (EXTRA_KEY, "GITHUB_TOKEN"),
                (EXTRA_KEY, "STRIPE_SECRET"),
                (TYPE_MISMATCH, "DB_PASSWORD"),
                (TYPE_MISMATCH, "HOOK"),
            ],
        )
        report = format_findings(findings)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(findings))
        self.assertNotIn(raw, str([f.to_dict() for f in findings]))
        self.assertEqual(report.count(MASK), 4)

    def test_secret_type_mismatch_masks_value(self) -> None:
        contract = "SIGNING_SEED=x # type: secret\n"
        entries = parse_env_example(contract)
        self.assertTrue(entries["SIGNING_SEED"].sensitive)
        findings = check_env_contract(entries, {"SIGNING_SEED": ""})
        self.assertEqual(findings[0].message, f"SIGNING_SEED: expected non-empty secret, got {MASK}")


if __name__ == "__main__":
    unittest.main()
