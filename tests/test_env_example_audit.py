import tempfile
import unittest
from pathlib import Path

from repo_ready.env_example_audit import ENV_EXAMPLE, audit_env_example, parse_env_keys


class TestParseEnvKeys(unittest.TestCase):
    def test_parses_simple_assignments_in_order(self) -> None:
        self.assertEqual(parse_env_keys("B=2\nA=1\n"), {"B": "2", "A": "1"})

    def test_ignores_blank_comment_and_invalid_lines(self) -> None:
        text = "\n# comment\n   \nnot an assignment\n1BAD=x\n=novalue\nGOOD=yes\n"
        self.assertEqual(parse_env_keys(text), {"GOOD": "yes"})

    def test_export_prefix_and_whitespace_around_equals(self) -> None:
        self.assertEqual(parse_env_keys("export HOST = localhost\n  PORT=8080  \n"), {"HOST": "localhost", "PORT": "8080"})

    def test_quoted_values_are_unwrapped_and_keep_hashes(self) -> None:
        text = "A=\"hello # world\"\nB='single'\nC=\"unbalanced\n"
        self.assertEqual(parse_env_keys(text), {"A": "hello # world", "B": "single", "C": '"unbalanced'})

    def test_unquoted_inline_comment_is_dropped(self) -> None:
        self.assertEqual(parse_env_keys("URL=http://x/#frag # the url\n"), {"URL": "http://x/#frag"})

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env_keys("EMPTY=\nQUOTED=\"\"\n"), {"EMPTY": "", "QUOTED": ""})

    def test_repeated_key_keeps_last_value(self) -> None:
        self.assertEqual(parse_env_keys("A=1\nB=2\nA=3\n"), {"A": "3", "B": "2"})

    def test_empty_text_and_crlf(self) -> None:
        self.assertEqual(parse_env_keys(""), {})
        self.assertEqual(parse_env_keys("A=1\r\nB=2\r\n"), {"A": "1", "B": "2"})


class EnvExampleAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, text: str) -> None:
        (self.root / ENV_EXAMPLE).write_text(text, encoding="utf-8")


class TestAuditEnvExample(EnvExampleAuditTestCase):
    def test_happy_path(self) -> None:
        self.write("# Database\nDB_HOST=localhost\nDB_PASSWORD=changeme\n\n# API\nAPI_TOKEN=\nAPI_URL=https://api\n")
        result = audit_env_example(self.root, referenced_vars=["DB_HOST", "API_TOKEN"])
        self.assertEqual(
            result,
            {
                "env_example_present": True,
                "keys": ["DB_HOST", "DB_PASSWORD", "API_TOKEN", "API_URL"],
                "referenced": ["API_TOKEN", "DB_HOST"],
                "undocumented": [],
                "secret_values": [],
                "unsorted_groups": [],
                "ok": True,
            },
        )

    def test_accepts_str_root(self) -> None:
        self.write("A=1\n")
        self.assertTrue(audit_env_example(str(self.root))["ok"])

    def test_root_must_be_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_env_example(self.root / "missing")

    def test_missing_file_without_references_is_ok(self) -> None:
        result = audit_env_example(self.root)
        self.assertFalse(result["env_example_present"])
        self.assertEqual(result["keys"], [])
        self.assertTrue(result["ok"])

    def test_missing_file_reports_all_references_undocumented(self) -> None:
        result = audit_env_example(self.root, referenced_vars=("B", "A"))
        self.assertEqual(result["undocumented"], ["A", "B"])
        self.assertFalse(result["ok"])


class TestUndocumented(EnvExampleAuditTestCase):
    def test_reports_sorted_unique_missing_references(self) -> None:
        self.write("A=1\n")
        result = audit_env_example(self.root, referenced_vars=["C", "A", "B", "C"])
        self.assertEqual(result["referenced"], ["A", "B", "C"])
        self.assertEqual(result["undocumented"], ["B", "C"])
        self.assertFalse(result["ok"])

    def test_commented_out_key_does_not_document(self) -> None:
        self.write("# A=1\n")
        self.assertEqual(audit_env_example(self.root, referenced_vars=["A"])["undocumented"], ["A"])

    def test_names_are_case_sensitive(self) -> None:
        self.write("api_url=x\n")
        self.assertEqual(audit_env_example(self.root, referenced_vars=["API_URL"])["undocumented"], ["API_URL"])

    def test_accepts_generator(self) -> None:
        self.write("A=1\n")
        result = audit_env_example(self.root, referenced_vars=(name for name in ["A"]))
        self.assertEqual(result["undocumented"], [])


class TestSecretValues(EnvExampleAuditTestCase):
    def test_flags_real_looking_secret_without_echoing_it(self) -> None:
        value = "hunter2"
        self.write(f"DB_PASSWORD={value}\nSTRIPE_KEY=opensesame\n")
        result = audit_env_example(self.root)
        self.assertEqual(result["secret_values"], ["DB_PASSWORD", "STRIPE_KEY"])
        self.assertFalse(result["ok"])
        self.assertNotIn(value, repr(result))
        self.assertNotIn("opensesame", repr(result))

    def test_secret_name_parts(self) -> None:
        names = ["APIKEY", "AWS_CREDENTIALS", "GH_TOKEN", "JWT_SECRET", "MYSQL_PWD", "PRIVATE_PEM", "SMTP_PASSWD"]
        self.write("".join(f"{name}=hunter2\n" for name in names))
        self.assertEqual(audit_env_example(self.root)["secret_values"], names)

    def test_name_match_is_by_whole_part_and_case_insensitive(self) -> None:
        self.write("MONKEY=hunter2\nTOKENIZER=hunter2\nauth_token=hunter2\n")
        self.assertEqual(audit_env_example(self.root)["secret_values"], ["auth_token"])

    def test_non_secret_names_may_hold_any_value(self) -> None:
        self.write("DATABASE_URL=postgres://localhost/app\nDEBUG=true\n")
        self.assertEqual(audit_env_example(self.root)["secret_values"], [])

    def test_placeholders_are_accepted(self) -> None:
        placeholders = [
            "",
            '""',
            "changeme",
            "CHANGE_ME",
            "change-me",
            "your-api-key-here",
            "<token>",
            "${API_TOKEN}",
            "xxxxxxxx",
            "********",
            "example",
            "placeholder",
            "replace_with_real_value",
            "dummy",
            "REDACTED",
            "TODO",
        ]
        for placeholder in placeholders:
            with self.subTest(placeholder=placeholder):
                self.write(f"API_TOKEN={placeholder}\n")
                self.assertEqual(audit_env_example(self.root)["secret_values"], [])


class TestAlphabeticalGroups(EnvExampleAuditTestCase):
    def test_sorted_groups_pass(self) -> None:
        self.write("B=1\nC=1\n\nA=1\nD=1\n# section\nAA=1\nZ=1\n")
        self.assertEqual(audit_env_example(self.root)["unsorted_groups"], [])

    def test_reports_each_unsorted_group_with_first_line(self) -> None:
        self.write("# first\nB=1\nA=1\n\nC=1\nD=1\n# third\nZ=1\nY=1\n")
        result = audit_env_example(self.root)
        self.assertEqual(
            result["unsorted_groups"],
            [
                {"line": 2, "keys": ["B", "A"], "expected": ["A", "B"]},
                {"line": 8, "keys": ["Z", "Y"], "expected": ["Y", "Z"]},
            ],
        )
        self.assertFalse(result["ok"])

    def test_comment_splits_group(self) -> None:
        self.write("B=1\n# divider\nA=1\n")
        self.assertEqual(audit_env_example(self.root)["unsorted_groups"], [])

    def test_invalid_lines_do_not_split_group(self) -> None:
        self.write("B=1\nnot an assignment\nA=1\n")
        self.assertEqual(
            audit_env_example(self.root)["unsorted_groups"],
            [{"line": 1, "keys": ["B", "A"], "expected": ["A", "B"]}],
        )

    def test_empty_file_has_no_groups(self) -> None:
        self.write("")
        result = audit_env_example(self.root)
        self.assertTrue(result["env_example_present"])
        self.assertEqual(result["unsorted_groups"], [])
        self.assertTrue(result["ok"])


class TestDeterminism(EnvExampleAuditTestCase):
    def test_repeated_runs_are_identical(self) -> None:
        self.write("B_TOKEN=hunter2\nA=1\n")
        first = audit_env_example(self.root, referenced_vars={"Z", "Y", "A"})
        second = audit_env_example(self.root, referenced_vars={"A", "Y", "Z"})
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
