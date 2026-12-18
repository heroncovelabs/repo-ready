import tempfile
import unittest
from pathlib import Path

from repo_ready.precommit_audit import PRECOMMIT_CONFIG, audit_precommit_config, parse_precommit_repos

TYPICAL = """\
# See https://pre-commit.com
default_stages: [pre-commit]
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.5.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
        args: [--fix]
  - repo: https://github.com/psf/black
    rev: 24.1.0
    hooks:
      - id: black
  - repo: local
    hooks:
      - id: unit-tests
        name: unit tests
        entry: pytest
        language: system
"""


class TestParsePrecommitRepos(unittest.TestCase):
    def test_typical_config(self) -> None:
        repos = parse_precommit_repos(TYPICAL)
        self.assertEqual(
            [(r["repo"], r["rev"], r["line"], r["rev_line"]) for r in repos],
            [
                ("https://github.com/pre-commit/pre-commit-hooks", "v4.5.0", 4, 5),
                ("https://github.com/psf/black", "24.1.0", 10, 11),
                ("local", None, 14, None),
            ],
        )
        self.assertEqual(
            [[(h["id"], h["line"]) for h in r["hooks"]] for r in repos],
            [[("trailing-whitespace", 7), ("end-of-file-fixer", 8)], [("black", 13)], [("unit-tests", 16)]],
        )

    def test_empty_and_unrelated_text(self) -> None:
        self.assertEqual(parse_precommit_repos(""), [])
        self.assertEqual(parse_precommit_repos("ci:\n  autofix: true\n"), [])

    def test_keys_in_any_order_and_unindented_sequences(self) -> None:
        text = "repos:\n- hooks:\n  - id: a\n  rev: v1\n  repo: https://x/y\n"
        [repo] = parse_precommit_repos(text)
        self.assertEqual((repo["repo"], repo["rev"], repo["rev_line"]), ("https://x/y", "v1", 4))
        self.assertEqual([h["id"] for h in repo["hooks"]], ["a"])

    def test_bare_dash_items(self) -> None:
        text = "repos:\n  -\n    repo: https://x/y\n    rev: v1\n    hooks:\n      -\n        id: a\n"
        [repo] = parse_precommit_repos(text)
        self.assertEqual((repo["repo"], repo["rev"], repo["line"]), ("https://x/y", "v1", 2))
        self.assertEqual([h["id"] for h in repo["hooks"]], ["a"])

    def test_quotes_and_comments(self) -> None:
        text = (
            "---\n"
            "repos:  # all repos\n"
            "  - repo: 'https://x/y'  # upstream\n"
            '    rev: "v1#2"  # pinned\n'
            "    hooks:\n"
            "      # - id: commented-out\n"
            "      - id: \"a\"\n"
            "...\n"
        )
        [repo] = parse_precommit_repos(text)
        self.assertEqual((repo["repo"], repo["rev"]), ("https://x/y", "v1#2"))
        self.assertEqual([h["id"] for h in repo["hooks"]], ["a"])

    def test_empty_rev_is_none(self) -> None:
        [repo] = parse_precommit_repos("repos:\n  - repo: https://x/y\n    rev:\n    hooks: []\n")
        self.assertIsNone(repo["rev"])
        self.assertEqual(repo["rev_line"], 3)

    def test_nested_values_are_not_mistaken_for_keys(self) -> None:
        text = (
            "repos:\n"
            "  - repo: local\n"
            "    hooks:\n"
            "      - id: a\n"
            "        additional_dependencies:\n"
            "          - id: not-a-hook\n"
            "        entry: |\n"
            "          rev: main\n"
            "    exclude:\n"
            "      - id: not-a-hook-either\n"
        )
        [repo] = parse_precommit_repos(text)
        self.assertIsNone(repo["rev"])
        self.assertEqual([h["id"] for h in repo["hooks"]], ["a"])

    def test_later_top_level_key_ends_repos(self) -> None:
        text = "repos:\n  - repo: https://x/y\n    rev: v1\nci:\n  - repo: https://ignored\n"
        self.assertEqual([r["repo"] for r in parse_precommit_repos(text)], ["https://x/y"])

    def test_hooks_without_id_are_skipped(self) -> None:
        text = "repos:\n  - repo: local\n    hooks:\n      - name: nameless\n      - id: b\n"
        [repo] = parse_precommit_repos(text)
        self.assertEqual([h["id"] for h in repo["hooks"]], ["b"])

    def test_crlf_line_endings(self) -> None:
        [repo] = parse_precommit_repos("repos:\r\n  - repo: https://x/y\r\n    rev: v1\r\n")
        self.assertEqual((repo["repo"], repo["rev"]), ("https://x/y", "v1"))


class PrecommitAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def audit(self, text: str) -> dict:
        (self.root / PRECOMMIT_CONFIG).write_text(text, encoding="utf-8")
        return audit_precommit_config(self.root)


class TestAuditPrecommitConfig(PrecommitAuditTestCase):
    def test_clean_config(self) -> None:
        result = self.audit(TYPICAL)
        self.assertEqual(
            result,
            {
                "config_present": True,
                "repos": [
                    {
                        "repo": "https://github.com/pre-commit/pre-commit-hooks",
                        "rev": "v4.5.0",
                        "line": 4,
                        "hook_ids": ["trailing-whitespace", "end-of-file-fixer"],
                    },
                    {"repo": "https://github.com/psf/black", "rev": "24.1.0", "line": 10, "hook_ids": ["black"]},
                    {"repo": "local", "rev": None, "line": 14, "hook_ids": ["unit-tests"]},
                ],
                "mutable_revs": [],
                "missing_revs": [],
                "duplicate_hook_ids": [],
                "ok": True,
            },
        )

    def test_missing_config(self) -> None:
        result = audit_precommit_config(self.root)
        self.assertFalse(result["config_present"])
        self.assertEqual(result["repos"], [])
        self.assertTrue(result["ok"])

    def test_not_a_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_precommit_config(self.root / "missing")

    def test_accepts_string_root(self) -> None:
        (self.root / PRECOMMIT_CONFIG).write_text(TYPICAL, encoding="utf-8")
        self.assertTrue(audit_precommit_config(str(self.root))["ok"])

    def test_mutable_revs_are_flagged(self) -> None:
        text = (
            "repos:\n"
            "  - repo: https://a\n"
            "    rev: main\n"
            "  - repo: https://b\n"
            "    rev: 'master'\n"
            "  - repo: https://c\n"
            "    rev: HEAD\n"
            "  - repo: https://d\n"
            "    rev: main-v2\n"
            "  - repo: https://e\n"
            "    rev: 0123456789abcdef0123456789abcdef01234567\n"
        )
        result = self.audit(text)
        self.assertEqual(
            result["mutable_revs"],
            [
                {"repo": "https://a", "rev": "main", "line": 3},
                {"repo": "https://b", "rev": "master", "line": 5},
                {"repo": "https://c", "rev": "HEAD", "line": 7},
            ],
        )
        self.assertEqual(result["missing_revs"], [])
        self.assertFalse(result["ok"])

    def test_missing_revs_are_flagged_except_local_and_meta(self) -> None:
        text = (
            "repos:\n"
            "  - repo: https://a\n"
            "    hooks:\n"
            "      - id: a\n"
            "  - repo: https://b\n"
            "    rev: ''\n"
            "  - repo: local\n"
            "  - repo: meta\n"
            "    hooks:\n"
            "      - id: check-hooks-apply\n"
            "  - hooks:\n"
            "      - id: c\n"
        )
        result = self.audit(text)
        self.assertEqual(
            result["missing_revs"],
            [{"repo": "https://a", "line": 2}, {"repo": "https://b", "line": 5}, {"repo": None, "line": 11}],
        )
        self.assertEqual(result["mutable_revs"], [])
        self.assertFalse(result["ok"])

    def test_duplicate_hook_ids_across_and_within_repos(self) -> None:
        text = (
            "repos:\n"
            "  - repo: https://a\n"
            "    rev: v1\n"
            "    hooks:\n"
            "      - id: zeta\n"
            "      - id: alpha\n"
            "      - id: zeta\n"
            "  - repo: local\n"
            "    hooks:\n"
            "      - id: alpha\n"
            "      - id: unique\n"
        )
        result = self.audit(text)
        self.assertEqual(
            result["duplicate_hook_ids"],
            [{"id": "alpha", "lines": [6, 10]}, {"id": "zeta", "lines": [5, 7]}],
        )
        self.assertFalse(result["ok"])

    def test_all_findings_together(self) -> None:
        text = (
            "repos:\n"
            "  - repo: https://a\n"
            "    rev: master\n"
            "    hooks:\n"
            "      - id: x\n"
            "  - repo: https://b\n"
            "    hooks:\n"
            "      - id: x\n"
        )
        result = self.audit(text)
        self.assertEqual(result["mutable_revs"], [{"repo": "https://a", "rev": "master", "line": 3}])
        self.assertEqual(result["missing_revs"], [{"repo": "https://b", "line": 6}])
        self.assertEqual(result["duplicate_hook_ids"], [{"id": "x", "lines": [5, 8]}])
        self.assertFalse(result["ok"])

    def test_empty_config_is_ok(self) -> None:
        result = self.audit("")
        self.assertTrue(result["config_present"])
        self.assertEqual(result["repos"], [])
        self.assertTrue(result["ok"])

    def test_deterministic(self) -> None:
        self.assertEqual(self.audit(TYPICAL), self.audit(TYPICAL))


if __name__ == "__main__":
    unittest.main()
