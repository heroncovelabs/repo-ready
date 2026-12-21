import dataclasses
import json
import unittest

from repo_ready.repo_ops_git_worktree_hygiene import (
    DEFAULT_TEMP_PATTERNS,
    WorktreeEntry,
    WorktreeFinding,
    audit_worktree_hygiene,
    parse_worktree_porcelain,
)

SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40

LISTING = f"""\
worktree /srv/public-repo
HEAD {SHA_A}
branch refs/heads/main

worktree /tmp/public-repo-detached
HEAD {SHA_B}
detached

worktree /srv/public-repo/.worktrees/gone
HEAD {SHA_C}
branch refs/heads/feature
prunable gitdir file points to non-existent location

worktree /srv/private-repo-tmp-clean
HEAD {SHA_A}
branch refs/heads/clean

worktree /tmp/private-repo-feature
HEAD {SHA_B}
branch refs/heads/graded
locked in use

worktree /home/ci/private-repo-review
HEAD {SHA_C}
detached
"""


class TestParsePorcelain(unittest.TestCase):
    def test_parses_all_attributes(self) -> None:
        entries = parse_worktree_porcelain(LISTING)
        self.assertEqual(len(entries), 6)
        self.assertEqual(
            entries[0], WorktreeEntry("/srv/public-repo", SHA_A, "refs/heads/main")
        )
        self.assertTrue(entries[1].detached)
        self.assertIsNone(entries[1].branch)
        self.assertEqual(
            entries[2].prunable, "gitdir file points to non-existent location"
        )
        self.assertEqual(entries[4].locked, "in use")
        self.assertIsNone(entries[4].prunable)

    def test_reason_less_locked_and_prunable(self) -> None:
        text = f"worktree /r\nHEAD {SHA_A}\nbranch refs/heads/main\n\nworktree /tmp/x\nHEAD {SHA_B}\ndetached\nlocked\nprunable\n"
        entry = parse_worktree_porcelain(text)[1]
        self.assertEqual(entry.locked, "")
        self.assertEqual(entry.prunable, "")

    def test_bare_main_worktree(self) -> None:
        text = f"worktree /srv/public-repo.git\nbare\n\nworktree /tmp/wt\nHEAD {SHA_A}\ndetached\n"
        entries = parse_worktree_porcelain(text)
        self.assertTrue(entries[0].bare)
        self.assertIsNone(entries[0].head)

    def test_nul_separated_listing(self) -> None:
        text = f"worktree /r\0HEAD {SHA_A}\0branch refs/heads/main\0\0worktree /tmp/x\0HEAD {SHA_B}\0detached\0\0"
        entries = parse_worktree_porcelain(text)
        self.assertEqual([e.path for e in entries], ["/r", "/tmp/x"])

    def test_paths_with_spaces_and_crlf(self) -> None:
        text = f"worktree /srv/my repo\r\nHEAD {SHA_A}\r\nbranch refs/heads/main\r\n"
        self.assertEqual(parse_worktree_porcelain(text)[0].path, "/srv/my repo")

    def test_sha256_object_ids(self) -> None:
        sha = "d" * 64
        text = f"worktree /r\nHEAD {sha}\nbranch refs/heads/main\n"
        self.assertEqual(parse_worktree_porcelain(text)[0].head, sha)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_worktree_porcelain(b"worktree /r")  # type: ignore[arg-type]

    def test_invalid_listings(self) -> None:
        cases = {
            "empty": "",
            "blank": "\n\n  \n",
            "attribute first": f"HEAD {SHA_A}\n",
            "empty path": f"worktree \nHEAD {SHA_A}\ndetached\n",
            "missing separator": f"worktree /r\nHEAD {SHA_A}\ndetached\nworktree /s\nHEAD {SHA_A}\ndetached\n",
            "duplicate attribute": f"worktree /r\nHEAD {SHA_A}\nHEAD {SHA_B}\ndetached\n",
            "short sha": "worktree /r\nHEAD abc123\ndetached\n",
            "upper sha": f"worktree /r\nHEAD {SHA_A.upper()}\ndetached\n",
            "bad branch": f"worktree /r\nHEAD {SHA_A}\nbranch main\n",
            "flag with value": f"worktree /r\nHEAD {SHA_A}\ndetached yes\n",
            "unknown attribute": f"worktree /r\nHEAD {SHA_A}\ndetached\nmystery 1\n",
            "missing head": "worktree /r\nbranch refs/heads/main\n",
            "branch and detached": f"worktree /r\nHEAD {SHA_A}\nbranch refs/heads/main\ndetached\n",
            "neither branch nor detached": f"worktree /r\nHEAD {SHA_A}\n",
            "bare with head": f"worktree /r\nbare\nHEAD {SHA_A}\n",
            "duplicate path": f"worktree /r\nHEAD {SHA_A}\ndetached\n\nworktree /r\nHEAD {SHA_A}\ndetached\n",
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                parse_worktree_porcelain(text)

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 3"):
            parse_worktree_porcelain(f"worktree /r\nHEAD {SHA_A}\nbranch main\n")


class TestAudit(unittest.TestCase):
    def test_classifies_linked_worktrees(self) -> None:
        report = audit_worktree_hygiene(
            LISTING,
            dirty_paths=["/tmp/private-repo-feature", "/home/ci/private-repo-review"],
        )
        self.assertEqual(report.main_path, "/srv/public-repo")
        self.assertEqual(
            report.findings,
            (
                WorktreeFinding("/tmp/public-repo-detached", True, ("detached",)),
                WorktreeFinding("/srv/public-repo/.worktrees/gone", True, ("stale",)),
                WorktreeFinding("/srv/private-repo-tmp-clean", False, ()),
                WorktreeFinding("/tmp/private-repo-feature", True, ("dirty",)),
                WorktreeFinding("/home/ci/private-repo-review", False, ("detached", "dirty")),
            ),
        )
        self.assertEqual(
            [f.path for f in report.flagged],
            [
                "/tmp/public-repo-detached",
                "/srv/public-repo/.worktrees/gone",
                "/tmp/private-repo-feature",
            ],
        )
        self.assertFalse(report.ok)

    def test_issue_order_is_fixed(self) -> None:
        text = f"worktree /r\nHEAD {SHA_A}\nbranch refs/heads/main\n\nworktree /tmp/x\nHEAD {SHA_B}\nprunable\ndetached\n"
        report = audit_worktree_hygiene(text, dirty_paths={"/tmp/x"})
        self.assertEqual(report.flagged[0].issues, ("detached", "stale", "dirty"))

    def test_main_worktree_is_never_flagged(self) -> None:
        text = f"worktree /tmp/main\nHEAD {SHA_A}\ndetached\n"
        report = audit_worktree_hygiene(text, dirty_paths=["/tmp/main"])
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)

    def test_custom_temp_patterns(self) -> None:
        report = audit_worktree_hygiene(LISTING, temp_patterns=["/home/ci/*"])
        self.assertEqual([f.path for f in report.flagged], ["/home/ci/private-repo-review"])
        self.assertEqual(audit_worktree_hygiene(LISTING, temp_patterns=()).flagged, ())

    def test_default_patterns_are_case_sensitive(self) -> None:
        text = f"worktree /r\nHEAD {SHA_A}\nbranch refs/heads/main\n\nworktree /TMP/x\nHEAD {SHA_B}\ndetached\n"
        self.assertTrue(audit_worktree_hygiene(text).ok)
        self.assertIn("/tmp/*", DEFAULT_TEMP_PATTERNS)

    def test_to_dict_is_json_serializable_and_deterministic(self) -> None:
        first = audit_worktree_hygiene(LISTING, dirty_paths={"/tmp/private-repo-feature"})
        second = audit_worktree_hygiene(LISTING, dirty_paths=["/tmp/private-repo-feature"])
        self.assertEqual(first, second)
        payload = json.loads(json.dumps(first.to_dict()))
        self.assertEqual(payload["main_path"], "/srv/public-repo")
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["findings"][0]["issues"], ["detached"])
        self.assertEqual(len(payload["flagged"]), 3)

    def test_unknown_dirty_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "/nowhere"):
            audit_worktree_hygiene(LISTING, dirty_paths=["/nowhere"])

    def test_invalid_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            audit_worktree_hygiene(LISTING, dirty_paths="/tmp/private-repo-feature")
        with self.assertRaises(TypeError):
            audit_worktree_hygiene(LISTING, dirty_paths=[1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            audit_worktree_hygiene(LISTING, temp_patterns="/tmp/*")
        with self.assertRaises(ValueError):
            audit_worktree_hygiene(LISTING, temp_patterns=[""])

    def test_results_are_frozen(self) -> None:
        report = audit_worktree_hygiene(LISTING)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.main_path = "/elsewhere"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
