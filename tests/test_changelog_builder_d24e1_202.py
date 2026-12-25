import unittest

from repo_ready.changelog_builder_d24e1_202 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    build_release,
    compute_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages):
    return [parse_commit(message) for message in messages]


class ParseCommitTest(unittest.TestCase):
    def test_plain_type_and_subject(self):
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self):
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_lowercased(self):
        self.assertEqual(parse_commit("FEAT(api): x").type, "feat")

    def test_bang_marks_breaking(self):
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self):
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Rewrites the loader.\n\n"
            "BREAKING CHANGE: `config.yml` is no longer read\n"
            "  use `config.toml` instead\n"
            "Refs: #12\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("`config.yml` is no longer read use `config.toml` instead",),
        )

    def test_hyphenated_breaking_footer_and_multiple_notes(self):
        commit = parse_commit(
            "fix: x\n\nBREAKING-CHANGE: first\nBREAKING CHANGE: second"
        )
        self.assertEqual(commit.breaking_notes, ("first", "second"))

    def test_lowercase_breaking_footer_is_ignored(self):
        commit = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self):
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            ": no type",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)


class NextVersionTest(unittest.TestCase):
    def test_stable_bumps(self):
        cases = [
            (("fix: a",), PATCH, "1.2.4"),
            (("perf: a",), PATCH, "1.2.4"),
            (("fix: a", "feat: b"), MINOR, "1.3.0"),
            (("feat: b", "fix!: c"), MAJOR, "2.0.0"),
            (("fix: a\n\nBREAKING CHANGE: gone",), MAJOR, "2.0.0"),
            (("docs: a", "Update README"), None, "1.2.3"),
            ((), None, "1.2.3"),
        ]
        for messages, bump, version in cases:
            with self.subTest(messages=messages):
                commits = _commits(*messages)
                self.assertEqual(compute_bump("1.2.3", commits), bump)
                self.assertEqual(next_version("1.2.3", commits), version)

    def test_pre_1_0_bumps(self):
        cases = [
            (("fix: a",), PATCH, "0.4.2"),
            (("feat: b",), PATCH, "0.4.2"),
            (("feat(api)!: c",), MINOR, "0.5.0"),
            (("chore: a\n\nBREAKING CHANGE: gone",), MINOR, "0.5.0"),
            (("chore: a",), None, "0.4.1"),
        ]
        for messages, bump, version in cases:
            with self.subTest(messages=messages):
                commits = _commits(*messages)
                self.assertEqual(compute_bump("0.4.1", commits), bump)
                self.assertEqual(next_version("0.4.1", commits), version)

    def test_initial_development_version(self):
        self.assertEqual(next_version("0.0.0", _commits("feat!: init")), "0.1.0")

    def test_v_prefix_is_accepted(self):
        self.assertEqual(next_version("v1.0.0", _commits("feat: a")), "1.1.0")

    def test_invalid_versions(self):
        for version in ("1.2", "1.2.3-rc.1", "01.2.3", "latest", ""):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])
        with self.assertRaises(TypeError):
            next_version(None, [])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = (
        "Update README",
        "fix(parser): handle tabs",
        "docs: clarify usage",
        "feat(cli): add --json flag",
        "feat: add plugin hooks",
        "fix: crash on empty file",
        "feat(api)!: remove v1 endpoints\n\nBREAKING CHANGE: v1 clients must upgrade",
    )

    def test_grouped_markdown(self):
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1 endpoints\n"
            "  - v1 clients must upgrade\n"
            "\n"
            "### Features\n"
            "\n"
            "- add plugin hooks\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- docs: clarify usage\n",
        )

    def test_order_independent(self):
        forward = render_release_notes("1.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self):
        notes = render_release_notes("1.0.1", _commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self):
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class BuildReleaseTest(unittest.TestCase):
    def test_build_release(self):
        release = build_release("0.9.0", ["feat(core): faster", "Tidy up"])
        self.assertEqual(release.version, "0.9.1")
        self.assertEqual(release.bump, PATCH)
        self.assertTrue(release.notes.startswith("## 0.9.1\n\n### Features\n"))
        self.assertIn("- Tidy up\n", release.notes)


if __name__ == "__main__":
    unittest.main()
