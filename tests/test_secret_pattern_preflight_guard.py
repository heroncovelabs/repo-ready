import math
import string
import unittest

from repo_ready.secret_pattern_preflight_guard import (
    PRE_COMMIT,
    PRE_DISPATCH,
    PRIVATE_REPO,
    PUBLIC_REPO,
    PreflightFinding,
    is_credential_file,
    run_preflight,
    shannon_entropy,
)

# Fixtures are assembled from parts so no realistic credential literal appears in source.
TOKEN = "Zq" + string.ascii_letters[2:22] + string.digits
HEX_TOKEN = string.hexdigits[:12] * 3
KEY_HEADER = "-----BEGIN " + "RSA PRIVATE" + " KEY-----"
PGP_HEADER = "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----"


def rules(report):
    return [finding.rule for finding in report.findings]


class TestShannonEntropy(unittest.TestCase):
    def test_empty_and_uniform(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)

    def test_distinct_characters(self) -> None:
        self.assertAlmostEqual(shannon_entropy("abcd"), 2.0)
        self.assertAlmostEqual(shannon_entropy(string.digits), math.log2(10))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            shannon_entropy(b"abc")  # type: ignore[arg-type]


class TestCredentialFiles(unittest.TestCase):
    def test_conventional_names(self) -> None:
        for path in (".env", "app/.env.local", "prod.env", "home/.ssh/id_rsa", "certs/server.pem",
                     "tls.KEY", ".git-credentials", ".netrc", "store.p12", "release.jks", "credentials.json"):
            with self.subTest(path=path):
                self.assertTrue(is_credential_file(path))

    def test_templates_and_ordinary_files_are_exempt(self) -> None:
        for path in (".env.example", ".env.sample", "config/.env.template", "example.env", "id_rsa.pub",
                     "README.md", "src/keys.py", "environment.yml"):
            with self.subTest(path=path):
                self.assertFalse(is_credential_file(path))

    def test_finding_has_no_location(self) -> None:
        report = run_preflight({"deploy/.env": "PORT=8080\n"})
        self.assertEqual(
            report.findings,
            (PreflightFinding("deploy/.env", 0, 0, "credential-file", ".env", "credential file staged"),),
        )

    def test_binary_credential_file_is_flagged_by_path_only(self) -> None:
        report = run_preflight({"store.p12": b"\x00\x01" + TOKEN.encode()})
        self.assertEqual(rules(report), ["credential-file"])


class TestPrivateKeyHeaders(unittest.TestCase):
    def test_pem_header_location(self) -> None:
        report = run_preflight({"notes.txt": "intro\n  " + KEY_HEADER + "\n"})
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual((finding.path, finding.line, finding.column, finding.rule), ("notes.txt", 2, 3, "private-key-header"))
        self.assertNotIn("PRIVATE", finding.redacted)

    def test_pgp_and_bare_headers(self) -> None:
        bare = "-----BEGIN " + "PRIVATE KEY-----"
        report = run_preflight({"a.txt": PGP_HEADER + "\n" + bare + "\n"})
        self.assertEqual(rules(report), ["private-key-header", "private-key-header"])

    def test_public_key_header_is_ignored(self) -> None:
        report = run_preflight({"a.txt": "-----BEGIN PUBLIC KEY-----\n"})
        self.assertEqual(report.findings, ())


class TestHighEntropyTokens(unittest.TestCase):
    def test_token_literal_is_flagged_and_redacted(self) -> None:
        report = run_preflight({"src/app.py": f'API = "{TOKEN}"\n'})
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual((finding.line, finding.column, finding.rule), (1, 8, "high-entropy-token"))
        self.assertEqual(finding.redacted, TOKEN[:4] + "*" * 8)
        self.assertNotIn(TOKEN, report.render())

    def test_hex_token_uses_scaled_threshold(self) -> None:
        self.assertLess(shannon_entropy(HEX_TOKEN), 4.0)
        report = run_preflight({"a.cfg": f"digest={HEX_TOKEN}\n"})
        self.assertEqual(rules(report), ["high-entropy-token"])

    def test_low_entropy_short_and_wordy_runs_are_ignored(self) -> None:
        content = "\n".join(
            [
                "value = " + "ab1" * 10,
                "short = " + TOKEN[-16:],
                "path = src/repo_ready/secret_pattern_preflight_guard",
                "name = " + string.ascii_letters,
            ]
        )
        self.assertEqual(run_preflight({"a.py": content}).findings, ())

    def test_options_change_sensitivity(self) -> None:
        files = {"a.py": TOKEN}
        self.assertEqual(run_preflight(files, entropy_threshold=6.5).findings, ())
        self.assertEqual(run_preflight(files, min_token_length=len(TOKEN) + 1).findings, ())
        self.assertEqual(len(run_preflight({"a.py": TOKEN[-16:]}, min_token_length=8).findings), 1)

    def test_allow_marker_suppresses_line(self) -> None:
        content = f'A = "{TOKEN}"  # Preflight: allow\nB = "{TOKEN}"\n'
        report = run_preflight({"a.py": content})
        self.assertEqual([f.line for f in report.findings], [2])

    def test_bytes_content_is_decoded(self) -> None:
        report = run_preflight({"a.py": TOKEN.encode() + b"\xff\n"})
        self.assertEqual(rules(report), ["high-entropy-token"])


class TestReport(unittest.TestCase):
    FILES = {
        "b.py": f"x = '{TOKEN}'\n",
        "a.txt": KEY_HEADER + "\n",
        ".env": "",
    }

    def test_public_repo_blocks_on_every_finding(self) -> None:
        report = run_preflight(self.FILES, visibility=PUBLIC_REPO)
        self.assertFalse(report.passed)
        self.assertEqual(report.blocking, report.findings)
        self.assertEqual(report.warnings, ())

    def test_private_repo_downgrades_heuristic_findings(self) -> None:
        report = run_preflight(self.FILES, visibility=PRIVATE_REPO)
        self.assertEqual([f.rule for f in report.blocking], ["credential-file", "private-key-header"])
        self.assertEqual([f.rule for f in report.warnings], ["high-entropy-token"])
        only_token = run_preflight({"b.py": self.FILES["b.py"]}, visibility=PRIVATE_REPO)
        self.assertTrue(only_token.passed)

    def test_clean_change_passes(self) -> None:
        report = run_preflight({"src/app.py": "print('hello')\n"}, stage=PRE_DISPATCH)
        self.assertTrue(report.passed)
        self.assertEqual(
            report.render(),
            "Secret preflight (pre-dispatch, public repo): passed\n0 blocking, 0 warning(s)\n-- The Ormas team",
        )

    def test_render_lists_findings(self) -> None:
        text = run_preflight(self.FILES, visibility=PRIVATE_REPO).render().splitlines()
        self.assertEqual(text[0], "Secret preflight (pre-commit, private repo): blocked")
        self.assertEqual(text[1], "2 blocking, 1 warning(s)")
        self.assertTrue(text[2].startswith("  BLOCK .env [credential-file]"))
        self.assertTrue(text[3].startswith("  BLOCK a.txt:1:1 [private-key-header]"))
        self.assertTrue(text[4].startswith("  WARN b.py:1:6 [high-entropy-token]"))
        self.assertEqual(text[-1], "-- The Ormas team")

    def test_deterministic_and_order_independent(self) -> None:
        forward = run_preflight(self.FILES)
        backward = run_preflight(dict(reversed(list(self.FILES.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual(forward.stage, PRE_COMMIT)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        report = run_preflight({"./src\\app.py": TOKEN, "src/app.py": TOKEN})
        self.assertEqual([(f.path, f.line) for f in report.findings], [("src/app.py", 1)])


class TestInvalidInput(unittest.TestCase):
    def test_type_errors(self) -> None:
        cases = [
            lambda: run_preflight([("a.py", "x")]),  # type: ignore[arg-type]
            lambda: run_preflight({1: "x"}),  # type: ignore[dict-item]
            lambda: run_preflight({"a.py": 3}),  # type: ignore[dict-item]
            lambda: run_preflight({}, entropy_threshold="4"),  # type: ignore[arg-type]
            lambda: run_preflight({}, entropy_threshold=True),
            lambda: run_preflight({}, min_token_length=20.0),  # type: ignore[arg-type]
        ]
        for index, case in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(TypeError):
                case()

    def test_value_errors(self) -> None:
        cases = [
            lambda: run_preflight({}, stage="post-commit"),
            lambda: run_preflight({}, visibility="internal"),
            lambda: run_preflight({}, entropy_threshold=0),
            lambda: run_preflight({}, entropy_threshold=math.nan),
            lambda: run_preflight({}, min_token_length=4),
            lambda: run_preflight({" ": "x"}),
            lambda: run_preflight({".": "x"}),
            lambda: run_preflight({"/etc/app.cfg": "x"}),
            lambda: run_preflight({"C:\\app.cfg": "x"}),
            lambda: run_preflight({"../app.cfg": "x"}),
            lambda: is_credential_file(""),
        ]
        for index, case in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                case()

    def test_empty_mapping_passes(self) -> None:
        self.assertTrue(run_preflight({}).passed)


if __name__ == "__main__":
    unittest.main()
