import re
import unittest

from repo_ready.secret_pattern_precommit_scanner import (
    SecretPatternFinding,
    scanSecretPatterns,
)

# Stand-in values only: nothing here resembles a real credential format.
PASSWORD = "hunter2hunter2"
TOKEN = "dummy" + "-" + "value" * 3


class TestHappyPaths(unittest.TestCase):
    def test_whole_match_is_located_and_redacted(self) -> None:
        files = {"app/settings.py": f"DEBUG = True\nkey = '{PASSWORD}'\n"}
        findings = scanSecretPatterns(files, {"hunter": r"hunter2\w+"})
        self.assertEqual(
            findings,
            [
                SecretPatternFinding(
                    path="app/settings.py",
                    line=2,
                    column=8,
                    rule="hunter",
                    redacted="hun********",
                )
            ],
        )

    def test_first_capture_group_is_the_secret(self) -> None:
        files = {"config.ini": f"[auth]\npassword = {PASSWORD}\n"}
        [finding] = scanSecretPatterns(files, {"password": r"password\s*=\s*(\S+)"})
        self.assertEqual((finding.line, finding.column), (2, 12))
        self.assertEqual(finding.redacted, "hun********")

    def test_named_secret_group_wins_over_first_group(self) -> None:
        files = {"x.env": f"TOKEN={TOKEN}"}
        pattern = r"(TOKEN)=(?P<secret>\S+)"
        [finding] = scanSecretPatterns(files, {"token": pattern})
        self.assertEqual(finding.column, 7)
        self.assertEqual(finding.redacted, TOKEN[:4] + "********")

    def test_compiled_patterns_are_accepted(self) -> None:
        files = {"a.txt": f"PassWord: {PASSWORD}"}
        regex = re.compile(r"password:\s*(\S+)", re.IGNORECASE)
        [finding] = scanSecretPatterns(files, {"pw": regex})
        self.assertEqual(finding.rule, "pw")
        self.assertEqual(finding.column, 11)

    def test_multiple_matches_rules_and_files_are_sorted(self) -> None:
        files = {
            "b.txt": f"pw={PASSWORD}\ntok={TOKEN}\n",
            "a.txt": f"tok={TOKEN} pw={PASSWORD}",
        }
        patterns = {"token": r"tok=(\S+)", "password": r"pw=(\S+)"}
        findings = scanSecretPatterns(files, patterns)
        self.assertEqual(
            [(f.path, f.line, f.column, f.rule) for f in findings],
            [
                ("a.txt", 1, 5, "token"),
                ("a.txt", 1, 30, "password"),
                ("b.txt", 1, 4, "password"),
                ("b.txt", 2, 5, "token"),
            ],
        )

    def test_overlapping_rules_each_report(self) -> None:
        files = {"f.txt": PASSWORD}
        findings = scanSecretPatterns(files, {"b": r"hunter2\w+", "a": r"\w{10,}"})
        self.assertEqual([f.rule for f in findings], ["a", "b"])

    def test_to_dict(self) -> None:
        [finding] = scanSecretPatterns({"f.txt": PASSWORD}, {"r": r"\w+"})
        self.assertEqual(
            finding.to_dict(),
            {
                "path": "f.txt",
                "line": 1,
                "column": 1,
                "rule": "r",
                "redacted": "hun********",
            },
        )

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        files = {"z.txt": f"pw={PASSWORD}", "m.txt": f"tok={TOKEN}"}
        patterns = {"pw": r"pw=(\S+)", "tok": r"tok=(\S+)"}
        first = scanSecretPatterns(files, patterns)
        second = scanSecretPatterns(
            dict(reversed(list(files.items()))), dict(reversed(list(patterns.items())))
        )
        self.assertEqual(first, second)


class TestRedaction(unittest.TestCase):
    def scan_secret(self, secret: str) -> str:
        [finding] = scanSecretPatterns({"f.txt": f"s={secret};"}, {"r": r"s=([^;]+)"})
        return finding.redacted

    def test_secret_never_appears_in_findings(self) -> None:
        findings = scanSecretPatterns({"f.txt": PASSWORD}, {"r": r"\w+"})
        self.assertNotIn(PASSWORD, repr(findings))

    def test_short_secrets_are_fully_masked(self) -> None:
        self.assertEqual(self.scan_secret("abc"), "********")

    def test_reveals_a_quarter_up_to_four_characters(self) -> None:
        self.assertEqual(self.scan_secret("abcdefgh"), "ab********")
        self.assertEqual(self.scan_secret("x" * 40), "xxxx********")

    def test_mask_hides_secret_length(self) -> None:
        self.assertEqual(self.scan_secret("q" * 20), self.scan_secret("q" * 60))


class TestEdgeCases(unittest.TestCase):
    def test_no_files_or_no_patterns_yield_nothing(self) -> None:
        self.assertEqual(scanSecretPatterns({}, {"r": r"\w+"}), [])
        self.assertEqual(scanSecretPatterns({"f.txt": PASSWORD}, {}), [])

    def test_clean_content_yields_nothing(self) -> None:
        files = {"README.md": "# Project\nNothing to see.\n"}
        self.assertEqual(scanSecretPatterns(files, {"pw": r"password=(\S+)"}), [])

    def test_empty_matches_are_skipped(self) -> None:
        files = {"f.txt": "abc"}
        self.assertEqual(scanSecretPatterns(files, {"empty": r"x*"}), [])

    def test_unmatched_optional_group_is_skipped(self) -> None:
        files = {"f.txt": "token="}
        self.assertEqual(scanSecretPatterns(files, {"t": r"token=(\w+)?"}), [])

    def test_bytes_content_is_decoded(self) -> None:
        files = {"bin.dat": b"\xff\xfe\npw=" + PASSWORD.encode()}
        [finding] = scanSecretPatterns(files, {"pw": r"pw=(\S+)"})
        self.assertEqual((finding.line, finding.column), (2, 4))

    def test_crlf_and_multiline_secrets_report_start_position(self) -> None:
        files = {"f.pem": "head\r\nBEGIN\nabc\ndef\nEND\n"}
        [finding] = scanSecretPatterns(files, {"block": r"(?s)BEGIN\n(.+?)\nEND"})
        self.assertEqual((finding.line, finding.column), (3, 1))

    def test_windows_paths_are_normalized(self) -> None:
        [finding] = scanSecretPatterns({"src\\app.py": PASSWORD}, {"r": r"\w+"})
        self.assertEqual(finding.path, "src/app.py")

    def test_duplicate_findings_are_collapsed(self) -> None:
        files = {"a/b.txt": PASSWORD, "a\\b.txt": PASSWORD}
        self.assertEqual(len(scanSecretPatterns(files, {"r": r"\w+"})), 1)


class TestErrors(unittest.TestCase):
    def test_files_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            scanSecretPatterns([("f.txt", "x")], {"r": "x"})  # type: ignore[arg-type]

    def test_patterns_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            scanSecretPatterns({"f.txt": "x"}, ["x"])  # type: ignore[arg-type]

    def test_bad_path_and_content_types(self) -> None:
        with self.assertRaises(TypeError):
            scanSecretPatterns({1: "x"}, {"r": "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            scanSecretPatterns({"f.txt": 1}, {"r": "x"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            scanSecretPatterns({"  ": "x"}, {"r": "x"})

    def test_bad_rules(self) -> None:
        with self.assertRaises(TypeError):
            scanSecretPatterns({}, {1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            scanSecretPatterns({}, {" ": "x"})
        with self.assertRaises(TypeError):
            scanSecretPatterns({}, {"r": 5})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            scanSecretPatterns({}, {"r": re.compile(b"x")})  # type: ignore[dict-item]

    def test_invalid_regex_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "'broken'"):
            scanSecretPatterns({}, {"broken": "(unclosed"})


if __name__ == "__main__":
    unittest.main()
