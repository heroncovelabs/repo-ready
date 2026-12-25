"""Tests for the masked ``.env.example`` runtime contract checker."""

import unittest

from repo_ready.env_contract_checker_d25o4_081 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# service settings

export PORT=8080 # type: int
DEBUG="false"  # type: bool
SITE='https://example.test/#top' # type: url
SIGNER=placeholder # type: secret
NAME="my # app"
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SITE": "http://localhost:8000",
    "SIGNER": "s3cr3t-value",
    "NAME": "",
}


def _kinds(report):
    return [(finding.kind, finding.key) for finding in report.findings]


class ParseTests(unittest.TestCase):
    def test_comments_quotes_and_annotations(self):
        entries, findings = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}" + EXAMPLE)
        self.assertEqual(findings, ())
        self.assertEqual(
            [(e.name, e.value, e.type) for e in entries],
            [
                ("PORT", "8080", "int"),
                ("DEBUG", "false", "bool"),
                ("SITE", "https://example.test/#top", "url"),
                ("SIGNER", "placeholder", "secret"),
                ("NAME", "my # app", None),
            ],
        )

    def test_hash_and_escapes(self):
        entries, _ = parse_env_example('A=x#y\nB= # type: int\nC="a\\"b\\n"\n')
        self.assertEqual([e.value for e in entries], ["x#y", "", 'a"b\n'])
        self.assertEqual(entries[1].type, "int")

    def test_multiline_value_lines_are_not_keys(self):
        entries, findings = parse_env_example('PEM="line1\nMIIabc=\nend"\nB=1\n')
        self.assertEqual([e.name for e in entries], ["PEM", "B"])
        self.assertEqual(findings, ())

    def test_malformed_lines_are_not_quoted(self):
        report = check_env_contract('hunter2\nA="hunter2\nMIIabc=\n', {})
        self.assertEqual(_kinds(report), [("malformed_line", ""), ("malformed_line", "")])
        self.assertNotIn("hunter2", report.render() + repr(report))
        self.assertNotIn("MIIabc", report.render())

    def test_repr_hides_values(self):
        entries, _ = parse_env_example("A=hunter2\n")
        self.assertNotIn("hunter2", repr(entries))


class CheckTests(unittest.TestCase):
    def test_valid_config(self):
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: PASS\n")

    def test_missing_and_extra_keys(self):
        candidate = {key: value for key, value in VALID.items() if key != "PORT"}
        candidate["ZED"] = "zed-value"
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(_kinds(report), [("missing_key", "PORT"), ("extra_key", "ZED")])
        self.assertNotIn("zed-value", report.render())

    def test_extra_keys_only_warn(self):
        self.assertTrue(check_env_contract("", {"EXTRA": "1"}).ok)

    def test_type_errors_show_harmless_values(self):
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", SITE="localhost", SIGNER="")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            _kinds(report),
            [("type_mismatch", key) for key in ("DEBUG", "PORT", "SIGNER", "SITE")],
        )
        self.assertIn("'eighty'", report.render())

    def test_bad_urls(self):
        for url in ("http://[bad", "http://host:abc", "http://a b", "http://:80"):
            with self.subTest(url=url):
                self.assertFalse(check_env_contract("U= # type: url\n", {"U": url}).ok)

    def test_unknown_type_and_duplicates(self):
        report = check_env_contract("A=1 # type: hunter2\nA=2\n", {"A": "x"})
        self.assertEqual(_kinds(report), [("unknown_type", "A"), ("duplicate_key", "A")])
        self.assertNotIn("hunter2", report.render())

    def test_deterministic_across_candidate_order(self):
        candidate = {"B": "1", "A": "2"}
        self.assertEqual(
            check_env_contract(EXAMPLE, candidate),
            check_env_contract(EXAMPLE, dict(reversed(list(candidate.items())))),
        )

    def test_rejects_non_string_input_without_echoing(self):
        with self.assertRaises(TypeError) as caught:
            check_env_contract("", {"A": 12345})
        self.assertNotIn("12345", str(caught.exception))
        with self.assertRaises(TypeError):
            check_env_contract("", [])


class MaskingTests(unittest.TestCase):
    def assert_masked(self, example, candidate, secret):
        report = check_env_contract(example, candidate)
        self.assertTrue(report.findings)
        self.assertNotIn(secret, report.render())
        self.assertNotIn(secret, repr(report))
        self.assertIn(MASK, report.render())

    def test_secret_annotation_wins_over_duplicate(self):
        self.assert_masked("A=1 # type: int\nA=2 # type: secret\n", {"A": "hunter2"}, "hunter2")

    def test_sensitive_name(self):
        for name in ("API_TOKEN", "db_password", "PRIVATE_KEY", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
                self.assert_masked(f"{name}= # type: int\n", {name: "hunter2"}, "hunter2")

    def test_unknown_annotation(self):
        self.assert_masked("A= # type: secrt\n", {"A": "hunter2", "B": "1"}, "hunter2")

    def test_secret_copied_into_plain_key(self):
        self.assert_masked("PORT= # type: int\nTOKEN=\n", {"PORT": "x-hunter2", "TOKEN": "hunter2"}, "hunter2")

    def test_url_credentials(self):
        self.assert_masked("PORT= # type: int\n", {"PORT": "http://u:hunter2@host"}, "hunter2")

    def test_secret_used_as_key_name(self):
        self.assert_masked("TOKEN=\n", {"TOKEN": "hunter2", "hunter2": "1", "a=hunter2": "1"}, "hunter2")


if __name__ == "__main__":
    unittest.main()
