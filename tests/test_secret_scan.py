import dataclasses
import os
import string
import tempfile
import unittest
from pathlib import Path

from repo_ready.secret_scan import SecretMatch, scan_tree_for_secrets

# Credential-shaped values are assembled from parts so no literal appears in source.
AWS_KEY = "AKIA" + "ABCD2345" * 2
GHP_TOKEN = "ghp" + "_" + "aB3d" * 9
FINE_GRAINED_PAT = "github" + "_pat_" + "11ABCDEFG" + "0x" * 20
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE" + " KEY-----"
OPENSSH_HEADER = "-----BEGIN " + "OPENSSH PRIVATE" + " KEY-----"
HIGH_ENTROPY = (string.ascii_letters + string.digits)[::3] + "-._~+/"
LOW_ENTROPY = "a" * 40


class SecretScanTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.outside = Path(tmp.name).resolve() / "outside"
        self.outside.mkdir()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def keys(self) -> list[tuple[str, str, int, int]]:
        return [(m.rule_id, m.relpath, m.line, m.column) for m in scan_tree_for_secrets(self.root)]


class TestSecretMatch(SecretScanTestCase):
    def test_match_is_frozen(self) -> None:
        match = SecretMatch("aws_access_key", "a", 1, 1, "AKIA****")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            match.preview = "x"  # type: ignore[misc]

    def test_preview_is_redacted_and_never_raw(self) -> None:
        secrets = [AWS_KEY, GHP_TOKEN, FINE_GRAINED_PAT, f"Bearer {HIGH_ENTROPY}"]
        self.write("config.txt", "\n".join(secrets) + "\n")
        matches = scan_tree_for_secrets(self.root)
        self.assertEqual(
            [m.preview for m in matches],
            ["AKIA****", "ghp_****", "gith****", HIGH_ENTROPY[:4] + "****"],
        )
        for match in matches:
            for secret in (AWS_KEY, GHP_TOKEN, FINE_GRAINED_PAT, HIGH_ENTROPY):
                self.assertNotIn(secret, match.preview)
                self.assertNotIn(secret, repr(match))


class TestDetection(SecretScanTestCase):
    def test_clean_repository_has_no_matches(self) -> None:
        self.write("README.md", "hello\npassword = hunter2\n")
        self.assertEqual(scan_tree_for_secrets(self.root), [])

    def test_empty_repository_and_empty_file(self) -> None:
        self.assertEqual(scan_tree_for_secrets(self.root), [])
        self.write("empty.txt", "")
        self.assertEqual(scan_tree_for_secrets(self.root), [])

    def test_aws_access_key(self) -> None:
        self.write("src/settings.py", f'KEY = "{AWS_KEY}"\n')
        self.assertEqual(self.keys(), [("aws_access_key", "src/settings.py", 1, 8)])

    def test_aws_key_boundaries(self) -> None:
        self.write(
            "a.txt",
            "\n".join(
                [
                    "X" + AWS_KEY,  # embedded in a longer word
                    AWS_KEY + "Z",  # too long
                    AWS_KEY[:-1],  # too short
                    AWS_KEY.lower(),  # wrong case
                ]
            ),
        )
        self.assertEqual(self.keys(), [])

    def test_github_tokens(self) -> None:
        self.write("ci.env", f"TOKEN={GHP_TOKEN}\nPAT={FINE_GRAINED_PAT}\n")
        self.assertEqual(
            self.keys(),
            [("github_pat", "ci.env", 1, 7), ("github_pat", "ci.env", 2, 5)],
        )

    def test_short_github_token_is_ignored(self) -> None:
        self.write("ci.env", f"TOKEN={GHP_TOKEN[:-1]}\n")
        self.assertEqual(self.keys(), [])

    def test_private_key_headers(self) -> None:
        self.write("keys/id_rsa", f"{PEM_HEADER}\nMIIE\n")
        self.write("keys/id_ed25519", f"{OPENSSH_HEADER}\n")
        self.write("keys/cert.pem", "-----BEGIN CERTIFICATE-----\n")
        self.assertEqual(
            self.keys(),
            [
                ("private_key", "keys/id_ed25519", 1, 1),
                ("private_key", "keys/id_rsa", 1, 1),
            ],
        )

    def test_high_entropy_bearer_token(self) -> None:
        self.write("client.py", f'headers = {{"Authorization": "Bearer {HIGH_ENTROPY}"}}\n')
        self.write("lower.py", f"auth = 'bearer {HIGH_ENTROPY}'\n")
        self.assertEqual(
            self.keys(),
            [("bearer_token", "client.py", 1, 37), ("bearer_token", "lower.py", 1, 16)],
        )

    def test_low_entropy_and_short_bearer_tokens_are_ignored(self) -> None:
        self.write(
            "client.py",
            f"Bearer {LOW_ENTROPY}\nBearer {HIGH_ENTROPY[:19]}\nBearer <token>\nBearer\n",
        )
        self.assertEqual(self.keys(), [])

    def test_bearer_github_token_is_reported_once(self) -> None:
        self.write("client.py", f"Authorization: Bearer {GHP_TOKEN}\n")
        self.assertEqual(self.keys(), [("github_pat", "client.py", 1, 23)])

    def test_multiple_matches_on_one_line(self) -> None:
        self.write("mixed.txt", f"{GHP_TOKEN} {AWS_KEY}\n")
        self.assertEqual(
            self.keys(),
            [("github_pat", "mixed.txt", 1, 1), ("aws_access_key", "mixed.txt", 1, 42)],
        )


class TestSkipping(SecretScanTestCase):
    def test_git_and_venv_are_skipped(self) -> None:
        self.write(".git/config", AWS_KEY)
        self.write(".venv/lib/site.py", AWS_KEY)
        self.write("sub/.git/HEAD", AWS_KEY)
        self.write("pkg/.venv_notes.txt", AWS_KEY)
        self.assertEqual(self.keys(), [("aws_access_key", "pkg/.venv_notes.txt", 1, 1)])

    def test_binary_files_are_skipped(self) -> None:
        (self.root / "blob.bin").write_bytes(b"\x00\x01" + AWS_KEY.encode())
        self.assertEqual(self.keys(), [])

    def test_invalid_utf8_text_is_scanned(self) -> None:
        (self.root / "latin.txt").write_bytes(b"caf\xe9 " + AWS_KEY.encode() + b"\n")
        self.assertEqual(self.keys(), [("aws_access_key", "latin.txt", 1, 6)])

    def test_symlinks_are_not_followed(self) -> None:
        secret = self.outside / "secret.txt"
        secret.write_text(AWS_KEY, encoding="utf-8")
        os.symlink(secret, self.root / "leak.txt")
        os.symlink(self.outside, self.root / "linked_dir")
        self.assertEqual(self.keys(), [])


class TestErrorsAndDeterminism(SecretScanTestCase):
    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            scan_tree_for_secrets(self.root / "missing")

    def test_file_root_raises(self) -> None:
        path = self.write("file.txt", "x")
        with self.assertRaises(NotADirectoryError):
            scan_tree_for_secrets(path)

    def test_accepts_string_path_and_is_deterministic(self) -> None:
        self.write("z.txt", AWS_KEY)
        self.write("a/b.txt", f"\n\n{PEM_HEADER}\n")
        self.write("a.txt", f"x {GHP_TOKEN}\r\n{AWS_KEY}\n")
        first = scan_tree_for_secrets(self.root)
        self.assertEqual(first, scan_tree_for_secrets(str(self.root)))  # type: ignore[arg-type]
        self.assertEqual(
            [(m.relpath, m.line, m.rule_id) for m in first],
            [
                ("a.txt", 1, "github_pat"),
                ("a.txt", 2, "aws_access_key"),
                ("a/b.txt", 3, "private_key"),
                ("z.txt", 1, "aws_access_key"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
