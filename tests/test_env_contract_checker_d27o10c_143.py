import unittest

from repo_ready.env_contract_checker_d27o10c_143 import (
    KINDS,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    UNDOCUMENTED_KEY,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # the display name
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_KEY= # type: secret
GITHUB_TOKEN=changeme
GREETING="hello # not a comment"
RETRIES=3 # type: int, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_KEY": "hunter2",
    "GITHUB_TOKEN": "hunter3",
    "GREETING": "hi",
}


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_KEY",
                "GITHUB_TOKEN",
                "GREETING",
                "RETRIES",
            ],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, "demo app", 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["SESSION_KEY"].type, "secret")
        self.assertEqual(specs["SESSION_KEY"].default, "")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")
        self.assertFalse(specs["RETRIES"].required)
        self.assertTrue(specs["PORT"].required)

    def test_escaped_quotes_and_hash_inside_unquoted_value(self) -> None:
        specs = parse_env_example('A="say \\"hi\\""\nB=abc#def\nC=x # type: INT\n')
        self.assertEqual(specs["A"].default, 'say "hi"')
        self.assertEqual(specs["B"].default, "abc#def")
        self.assertEqual(specs["C"].type, "int")

    def test_rejects_malformed_input(self) -> None:
        for text in ("NOT A LINE\n", 'A="open\n', 'A="x" trailing\n', "A=1 # type: float\n", "A=1\nA=2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('PASSWORD="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))


class CheckTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(format_findings([]), "")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["GREETING"]
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING_KEY, "GREETING"), (MISSING_KEY, "PORT")])
        self.assertIsNone(findings[0].value)

    def test_optional_key_may_be_missing_but_is_still_type_checked(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        findings = check_env_contract(EXAMPLE, {**VALID, "RETRIES": "many"})
        self.assertEqual([(f.kind, f.key) for f in findings], [(TYPE_MISMATCH, "RETRIES")])

    def test_extra_undocumented_keys(self) -> None:
        findings = check_env_contract(EXAMPLE, {**VALID, "EXTRA": "1"})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].kind, UNDOCUMENTED_KEY)
        self.assertEqual(findings[0].key, "EXTRA")
        self.assertEqual(findings[0].value, "'1'")

    def test_type_mismatches(self) -> None:
        candidate = {**VALID, "PORT": "eighty", "DEBUG": "maybe", "DATABASE_URL": "not a url"}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(TYPE_MISMATCH, "DATABASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertIn("not a valid int", findings[2].message)

    def test_type_values_accepted(self) -> None:
        for value in ("0", "-5", "+12"):
            self.assertEqual(check_env_contract("N=1 # type: int", {"N": value}), [])
        for value in ("TRUE", "no", "On", "0"):
            self.assertEqual(check_env_contract("B=1 # type: bool", {"B": value}), [])
        self.assertEqual(check_env_contract("U= # type: url", {"U": "redis://cache:6379/0"}), [])

    def test_findings_are_sorted_deterministically(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        kinds = [f.kind for f in first]
        self.assertEqual(kinds, sorted(kinds, key=KINDS.index))

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("GITHUB_TOKEN", "DB_PASSWORD", "API_KEY", "AWS_SECRET_ACCESS_KEY", "KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "MONKEY", "KEYBOARD_LAYOUT"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_non_sensitive_value_is_shown_for_context(self) -> None:
        findings = check_env_contract("CONN=x # type: url", {"CONN": "nowhere"})
        self.assertEqual(findings[0].kind, TYPE_MISMATCH)
        self.assertEqual(findings[0].value, "'nowhere'")

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "sup3r-" + "s3cret"
        findings = check_env_contract("DB_PASSWORD= # type: int", {"DB_PASSWORD": raw})
        self.assertEqual(findings[0].kind, TYPE_MISMATCH)
        self.assertEqual(findings[0].value, MASK)
        self.assertNotIn(raw, findings[0].message)
        self.assertNotIn(raw, repr(findings))
        self.assertNotIn(raw, format_findings(findings))

    def test_undocumented_sensitive_values_are_masked(self) -> None:
        raw = "ghp_" + "abcd" * 9
        candidate = {**VALID, "STRIPE_API_KEY": raw, "OAUTH_TOKEN": raw}
        findings = check_env_contract(EXAMPLE, candidate)
        self.assertEqual({f.key for f in findings}, {"STRIPE_API_KEY", "OAUTH_TOKEN"})
        for finding in findings:
            self.assertEqual(finding.value, MASK)
        report = format_findings(findings)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(findings))
        self.assertIn(MASK, report)

    def test_secret_type_masks_non_sensitive_name(self) -> None:
        specs = {"SESSION": EnvVarSpec("SESSION", "secret")}
        self.assertTrue(specs["SESSION"].sensitive)
        spec = parse_env_example("BLOB=x # type: secret")
        self.assertTrue(spec["BLOB"].sensitive)
        self.assertEqual(check_env_contract(spec, {"BLOB": "hunter2"}), [])

    def test_no_raw_secret_in_full_report(self) -> None:
        raw = "hunter" + "2"
        candidate = {"SESSION_KEY": raw, "GITHUB_TOKEN": raw, "MY_SECRET": raw, "PORT": "bad"}
        report = format_findings(check_env_contract(EXAMPLE, candidate))
        self.assertNotIn(raw, report)
        self.assertIn("missing_key: APP_NAME is required but not set", report)
        self.assertIn("undocumented_key: MY_SECRET = ****", report)
        self.assertIn("type_mismatch: PORT = 'bad' is not a valid int", report)


if __name__ == "__main__":
    unittest.main()
