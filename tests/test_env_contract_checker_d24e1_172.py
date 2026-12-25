import unittest
from unittest import mock

from repo_ready.env_contract_checker_d24e1_172 import (
    MASK,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app # not a comment"
PORT=8080  # type: int
DEBUG=false # type: bool
SITE_URL='https://example.com' # type: url
SESSION_SECRET=  # type: secret
DB_PASSWORD=changeme
SENTRY_DSN=  # type: url optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "True",
    "SITE_URL": "http://localhost:8000/path",
    "SESSION_SECRET": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_entries_in_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SECRET", "DB_PASSWORD", "SENTRY_DSN"],
        )

    def test_quoted_values_keep_hash(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["APP_NAME"].default, "demo app # not a comment")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["SITE_URL"].default, "https://example.com")

    def test_type_annotations_and_optional(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "8080", "int", True, 3))
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["SITE_URL"].type, "url")
        self.assertEqual(entries["SESSION_SECRET"].type, "secret")
        self.assertEqual(entries["SESSION_SECRET"].default, "")
        self.assertTrue(entries["PORT"].required)
        self.assertFalse(entries["SENTRY_DSN"].required)

    def test_unquoted_hash_without_space_is_value(self) -> None:
        entries = parse_env_example("CHANNEL=irc#general\nEMPTY=# type: int\n")
        self.assertEqual(entries["CHANNEL"].default, "irc#general")
        self.assertEqual(entries["EMPTY"].default, "")
        self.assertEqual(entries["EMPTY"].type, "int")

    def test_comments_and_blank_lines_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n# only comments\n   \n"), {})

    def test_rejects_malformed_input(self) -> None:
        for text in (
            "NOT_AN_ASSIGNMENT\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            "A=1 # type: float\n",
            'A="unterminated\n',
            'A="x" trailing\n',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract: ok")

    def test_accepts_parsed_entries(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), VALID_ENV)
        self.assertTrue(report.ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["SESSION_SECRET"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.key for f in report.by_kind("missing")], ["PORT", "SESSION_SECRET"])
        self.assertEqual(len(report.findings), 2)

    def test_optional_key_may_be_absent_but_is_typed(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, VALID_ENV).ok)
        env = dict(VALID_ENV, SENTRY_DSN="not a url")
        self.assertEqual([f.key for f in check_env_contract(EXAMPLE, env).findings], ["SENTRY_DSN"])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZED="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.key for f in report.by_kind("extra")], ["ALPHA", "ZED"])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="example.com", SESSION_SECRET="")
        report = check_env_contract(EXAMPLE, env)
        mismatches = {f.key: f.message for f in report.by_kind("type_mismatch")}
        self.assertEqual(sorted(mismatches), ["DEBUG", "PORT", "SESSION_SECRET", "SITE_URL"])
        self.assertEqual(mismatches["PORT"], "expected int, got 'eighty'")
        self.assertEqual(mismatches["DEBUG"], "expected bool, got 'maybe'")

    def test_type_validators(self) -> None:
        cases = {
            "int": (["0", "-12", "+7"], ["1.5", "", "abc"]),
            "bool": (["yes", "OFF", "1"], ["2", "", "y"]),
            "url": (["https://a.b/c", "postgres://u@h:5432/db"], ["a.b", "http://", "http://[::1"]),
        }
        for type_name, (good, bad) in cases.items():
            example = f"VALUE=  # type: {type_name}\n"
            for value in good:
                with self.subTest(type=type_name, value=value):
                    self.assertTrue(check_env_contract(example, {"VALUE": value}).ok)
            for value in bad:
                with self.subTest(type=type_name, value=value):
                    self.assertFalse(check_env_contract(example, {"VALUE": value}).ok)

    def test_findings_are_deterministic(self) -> None:
        env = {"ZED": "1", "PORT": "x", "AAA": "1"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [(f.key, f.kind) for f in first.findings]
        self.assertEqual(keys, sorted(keys))

    def test_defaults_to_os_environ(self) -> None:
        with mock.patch.dict("os.environ", {"PORT": "80"}, clear=True):
            self.assertTrue(check_env_contract("PORT=1 # type: int\n").ok)

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("PORT=1 # type: int\n", {"PORT": 80})


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_values_are_masked(self) -> None:
        raw = "hunter2"
        example = "API_KEY=  # type: int\nDB_PASSWORD=  # type: url\nPORT=  # type: int\n"
        env = {"API_KEY": raw, "DB_PASSWORD": raw, "PORT": raw, "UNDOCUMENTED_TOKEN": raw}
        report = check_env_contract(example, env)
        mismatches = {f.key: f.message for f in report.by_kind("type_mismatch")}
        self.assertEqual(mismatches["API_KEY"], f"expected int, got {MASK}")
        self.assertEqual(mismatches["DB_PASSWORD"], f"expected url, got {MASK}")
        self.assertEqual(mismatches["PORT"], "expected int, got 'hunter2'")
        self.assertEqual([f.key for f in report.by_kind("extra")], ["UNDOCUMENTED_TOKEN"])

    def test_raw_secrets_absent_from_all_output(self) -> None:
        raw = "hunter2"
        example = "API_KEY=  # type: int\nDB_PASSWORD=  # type: bool\n"
        env = {"API_KEY": raw, "DB_PASSWORD": raw, "GITHUB_TOKEN": raw, "UNLISTED": raw}
        report = check_env_contract(example, env)
        self.assertEqual(len(report.findings), 4)
        outputs = [report.format(), repr(report), repr([f.to_dict() for f in report.findings])]
        for output in outputs:
            with self.subTest(output=output):
                self.assertNotIn(raw, output)

    def test_secret_annotation_masks_regardless_of_name(self) -> None:
        entry = parse_env_example("SESSION=  # type: secret\n")["SESSION"]
        self.assertTrue(entry.sensitive)
        report = check_env_contract({"SESSION": entry}, {"SESSION": ""})
        self.assertEqual(report.findings[0].message, f"expected secret, got {MASK}")
        self.assertTrue(check_env_contract({"SESSION": entry}, {"SESSION": "hunter2"}).ok)


if __name__ == "__main__":
    unittest.main()
