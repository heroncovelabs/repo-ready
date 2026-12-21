import re
import unittest

from repo_ready.repo_ops_secret_pattern_scanner import SecretFinding, scan_diff

# Stand-in values assembled at runtime so this file holds no literal secrets.
AWS = "AKIA" + "A" * 16
GITHUB = "ghp_" + "a1B2" * 9
SLACK = "xoxb-" + "1234567890" + "-abcdef"
STRIPE = "sk_" + "live_" + "a" * 24
GOOGLE = "AIza" + "B" * 35
KEY_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"
BEARER = "T" * 12 + "0123456789"


def diff(*added: str, path: str = "src/app.py", start: int = 1) -> str:
    body = "\n".join("+" + a for a in added)
    return (
        "diff --git a/" + path + " b/" + path + "\n"
        "--- a/" + path + "\n+++ b/" + path + "\n"
        "@@ -0,0 +" + str(start) + "," + str(len(added)) + " @@\n" + body + "\n"
    )


class TestDetection(unittest.TestCase):
    def test_api_key_families(self) -> None:
        cases = {
            "aws-access-key-id": AWS,
            "github-token": GITHUB,
            "slack-token": SLACK,
            "stripe-live-key": STRIPE,
            "google-api-key": GOOGLE,
        }
        for rule, secret in cases.items():
            with self.subTest(rule=rule):
                result = scan_diff(diff('key = "' + secret + '"'))
                self.assertEqual([f.rule for f in result], [rule])
                self.assertEqual(result[0].column, 8)
                self.assertEqual(result[0].line, 1)
                self.assertEqual(result[0].path, "src/app.py")

    def test_private_key_header(self) -> None:
        result = scan_diff(diff(KEY_HEADER))
        self.assertEqual([f.rule for f in result], ["private-key-block"])

    def test_bearer_token(self) -> None:
        result = scan_diff(diff("Authorization: Bearer " + BEARER))
        self.assertEqual([f.rule for f in result], ["bearer-token"])
        self.assertEqual(result[0].column, 23)

    def test_bearer_placeholders_and_short_values_ignored(self) -> None:
        self.assertEqual(scan_diff(diff("Authorization: Bearer short")), [])
        self.assertEqual(scan_diff(diff("Authorization: Bearer " + "x" * 30)), [])

    def test_near_misses_ignored(self) -> None:
        self.assertEqual(scan_diff(diff("AKIA" + "A" * 15)), [])
        self.assertEqual(scan_diff(diff("x" + AWS)), [])
        self.assertEqual(scan_diff(diff("-----BEGIN CERTIFICATE-----")), [])


class TestDiffHandling(unittest.TestCase):
    def test_only_added_lines_scanned(self) -> None:
        text = (
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,1 @@\n"
            "-old = " + AWS + "\n context " + GITHUB + "\n"
        )
        self.assertEqual(scan_diff(text), [])

    def test_line_numbers_follow_hunk_headers(self) -> None:
        text = (
            "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +10,4 @@\n"
            " keep\n-gone\n+ok\n+" + AWS + "\n"
        )
        result = scan_diff(text)
        self.assertEqual([(f.path, f.line) for f in result], [("f.txt", 12)])

    def test_plain_text_without_headers_uses_position(self) -> None:
        result = scan_diff("+one\n+" + AWS + "\n")
        self.assertEqual([(f.path, f.line) for f in result], [("", 2)])

    def test_header_line_not_treated_as_added(self) -> None:
        self.assertEqual(scan_diff("+++ b/" + AWS + ".txt\n"), [])

    def test_multiple_files_sorted(self) -> None:
        text = diff(AWS, path="b.py") + diff(GITHUB, path="a.py")
        result = scan_diff(text)
        self.assertEqual([f.path for f in result], ["a.py", "b.py"])

    def test_backslash_paths_normalized(self) -> None:
        self.assertEqual(scan_diff(diff(AWS, path="src\\x.py"))[0].path, "src/x.py")

    def test_two_matches_on_one_line(self) -> None:
        result = scan_diff(diff(AWS + " " + AWS))
        self.assertEqual([f.column for f in result], [1, 22])

    def test_deterministic(self) -> None:
        text = diff(AWS, GITHUB, KEY_HEADER)
        self.assertEqual(scan_diff(text), scan_diff(text))

    def test_empty_and_crlf(self) -> None:
        self.assertEqual(scan_diff(""), [])
        self.assertEqual(len(scan_diff(diff(AWS).replace("\n", "\r\n"))), 1)


class TestRedaction(unittest.TestCase):
    def test_secret_never_in_output(self) -> None:
        for finding in scan_diff(diff(AWS, GITHUB, STRIPE, "Bearer " + BEARER)):
            self.assertNotIn(finding.redacted, {AWS, GITHUB, STRIPE, BEARER})
            self.assertTrue(finding.redacted.endswith("********"))
            self.assertLessEqual(len(finding.redacted), 12)
            self.assertNotIn(BEARER, str(finding.to_dict()))

    def test_to_dict(self) -> None:
        finding = scan_diff(diff(AWS))[0]
        self.assertEqual(
            finding.to_dict(),
            {
                "path": "src/app.py",
                "line": 1,
                "column": 1,
                "rule": "aws-access-key-id",
                "redacted": "AKIA********",
            },
        )
        self.assertIsInstance(finding, SecretFinding)


class TestAllowlist(unittest.TestCase):
    def test_exact_string(self) -> None:
        self.assertEqual(scan_diff(diff(AWS), [AWS]), [])
        self.assertEqual(len(scan_diff(diff(AWS, GITHUB), [AWS])), 1)

    def test_substring_does_not_allow(self) -> None:
        self.assertEqual(len(scan_diff(diff(AWS), [AWS[:10]])), 1)

    def test_compiled_pattern_fullmatch(self) -> None:
        self.assertEqual(scan_diff(diff(AWS), [re.compile(r"AKIAA+")]), [])
        self.assertEqual(len(scan_diff(diff(AWS), [re.compile(r"AKIA")])), 1)

    def test_inline_marker(self) -> None:
        self.assertEqual(scan_diff(diff(AWS + "  # secret-scan: allow")), [])

    def test_tuple_and_generator_accepted(self) -> None:
        self.assertEqual(scan_diff(diff(AWS), (AWS,)), [])
        self.assertEqual(scan_diff(diff(AWS), (a for a in [AWS])), [])


class TestInvalidInput(unittest.TestCase):
    def test_bad_diff_text(self) -> None:
        for bad in (None, 5, b"+x", ["+x"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    scan_diff(bad)  # type: ignore[arg-type]

    def test_bad_allowlist(self) -> None:
        for bad in ("abc", None, 5):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    scan_diff("", bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_diff("", [1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            scan_diff("", [""])


if __name__ == "__main__":
    unittest.main()
