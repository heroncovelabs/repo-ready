"""Tests for repo_ready.readme_command_verifier."""

from __future__ import annotations

import json
import unittest

from repo_ready.readme_command_verifier import (
    CommandFinding,
    verify_readme_commands,
    verifyReadmeCommands,
)


def _targets(findings: list[CommandFinding]) -> list[tuple[int, str, str]]:
    return [(finding.line, finding.runner, finding.target) for finding in findings]


class TestHappyPaths(unittest.TestCase):
    def test_all_known_targets_produce_no_findings(self) -> None:
        readme = "\n".join(
            [
                "# Project",
                "```bash",
                "make test",
                "npm run build",
                "just lint",
                "./scripts/setup.sh",
                "```",
            ]
        )
        known = ["test", "build", "lint", "scripts/setup.sh"]
        self.assertEqual(verifyReadmeCommands(readme, known), [])

    def test_unknown_make_target_is_reported(self) -> None:
        readme = "Intro\n\n```sh\nmake test\nmake deploy\n```\n"
        findings = verifyReadmeCommands(readme, ["test"])
        self.assertEqual(
            findings,
            [
                CommandFinding(
                    line=5,
                    command="make deploy",
                    runner="make",
                    target="deploy",
                    message="make target 'deploy' is not a known script target",
                )
            ],
        )

    def test_to_dict_is_json_ready(self) -> None:
        findings = verifyReadmeCommands("```sh\nmake ship\n```", [])
        payload = json.loads(json.dumps([finding.to_dict() for finding in findings]))
        self.assertEqual(
            payload,
            [
                {
                    "line": 2,
                    "command": "make ship",
                    "runner": "make",
                    "target": "ship",
                    "message": "make target 'ship' is not a known script target",
                }
            ],
        )

    def test_snake_case_alias(self) -> None:
        self.assertIs(verify_readme_commands, verifyReadmeCommands)

    def test_findings_follow_readme_order_and_are_deterministic(self) -> None:
        readme = "```sh\nmake b a\n```\n\n```bash\nnpm run c\n```\n"
        first = verifyReadmeCommands(readme, [])
        self.assertEqual(
            _targets(first),
            [(2, "make", "b"), (2, "make", "a"), (6, "npm", "c")],
        )
        self.assertEqual(verifyReadmeCommands(readme, []), first)


class TestRunners(unittest.TestCase):
    def check(self, command: str, expected: list[tuple[str, str]]) -> None:
        findings = verifyReadmeCommands(f"```sh\n{command}\n```", [])
        self.assertEqual(
            [(finding.runner, finding.target) for finding in findings], expected
        )

    def test_make_skips_flags_values_and_assignments(self) -> None:
        self.check(
            "make -C build -j 4 -f other.mk VERBOSE=1 --silent all",
            [("make", "all")],
        )

    def test_make_without_target_reports_nothing(self) -> None:
        self.check("make", [])

    def test_gmake_is_a_make_runner(self) -> None:
        self.check("gmake check", [("gmake", "check")])

    def test_just_reports_only_the_recipe(self) -> None:
        self.check("just --verbose release 1.2.3", [("just", "release")])

    def test_package_runners(self) -> None:
        self.check("npm run-script build", [("npm", "build")])
        self.check("pnpm run --silent dev", [("pnpm", "dev")])
        self.check("yarn run lint", [("yarn", "lint")])
        self.check("bun run bench", [("bun", "bench")])

    def test_npm_shortcuts(self) -> None:
        self.check("npm test", [("npm", "test")])
        self.check("npm start", [("npm", "start")])

    def test_package_install_is_not_a_target(self) -> None:
        self.check("npm install", [])
        self.check("yarn add left-pad", [])
        self.check("npm run", [])

    def test_script_paths(self) -> None:
        self.check("./scripts/bootstrap.sh --fast", [("script", "./scripts/bootstrap.sh")])
        self.check("bash scripts/ci.sh", [("bash", "scripts/ci.sh")])
        self.check("sh -c 'echo hi'", [])

    def test_unrelated_commands_are_ignored(self) -> None:
        self.check("pip install -e .", [])
        self.check("cd src", [])
        self.check("/usr/bin/env python -V", [])
        self.check("~/bin/tool", [])

    def test_compound_commands_are_split(self) -> None:
        self.check(
            "make build && npm run deploy || ./bin/fix; just tidy | tee log.txt",
            [
                ("make", "build"),
                ("npm", "deploy"),
                ("script", "./bin/fix"),
                ("just", "tidy"),
            ],
        )

    def test_leading_assignments_are_dropped(self) -> None:
        self.check("CI=1 DEBUG=yes make test", [("make", "test")])

    def test_redirections_are_ignored(self) -> None:
        self.check("make test > out.log 2> err.log", [("make", "test")])

    def test_inline_comment_is_ignored(self) -> None:
        self.check("make test  # runs the suite", [("make", "test")])

    def test_quoted_arguments(self) -> None:
        self.check('make "my target"', [("make", "my target")])

    def test_unbalanced_quotes_fall_back_to_whitespace_split(self) -> None:
        self.check("make 'oops", [("make", "'oops")])


class TestExtraction(unittest.TestCase):
    def test_non_shell_blocks_are_ignored(self) -> None:
        readme = "```python\nmake = 1\n```\n```\nmake untagged\n```\n```json\n{}\n```"
        self.assertEqual(verifyReadmeCommands(readme, []), [])

    def test_commands_outside_fences_are_ignored(self) -> None:
        self.assertEqual(verifyReadmeCommands("Run `make deploy` now.\nmake x\n", []), [])

    def test_language_tag_is_case_insensitive_and_takes_first_word(self) -> None:
        readme = "```Bash title=setup\nmake go\n```"
        self.assertEqual(_targets(verifyReadmeCommands(readme, [])), [(2, "make", "go")])

    def test_tilde_fence_and_longer_closing(self) -> None:
        readme = "~~~shell\nmake a\n```\nmake b\n~~~~\nmake outside\n"
        self.assertEqual(
            _targets(verifyReadmeCommands(readme, [])),
            [(2, "make", "a"), (4, "make", "b")],
        )

    def test_shorter_fence_does_not_close_block(self) -> None:
        readme = "````sh\nmake a\n```\nmake b\n````\n"
        self.assertEqual(
            _targets(verifyReadmeCommands(readme, [])),
            [(2, "make", "a"), (4, "make", "b")],
        )

    def test_fence_with_info_does_not_close_block(self) -> None:
        readme = "```sh\nmake a\n```sh\nmake b\n```\n"
        self.assertEqual(
            _targets(verifyReadmeCommands(readme, [])),
            [(2, "make", "a"), (4, "make", "b")],
        )

    def test_indented_fence_up_to_three_spaces(self) -> None:
        readme = "   ```sh\n   make a\n   ```\n    ```sh\n    make b\n    ```\n"
        self.assertEqual(_targets(verifyReadmeCommands(readme, [])), [(2, "make", "a")])

    def test_unclosed_fence_runs_to_end(self) -> None:
        readme = "```bash\nmake a\nmake b"
        self.assertEqual(
            _targets(verifyReadmeCommands(readme, [])),
            [(2, "make", "a"), (3, "make", "b")],
        )

    def test_comments_blank_lines_and_prompts(self) -> None:
        readme = "```sh\n# make hidden\n\n$ make shown\n```"
        self.assertEqual(_targets(verifyReadmeCommands(readme, [])), [(4, "make", "shown")])

    def test_console_blocks_only_read_prompted_lines(self) -> None:
        readme = "```console\n$ make check\nmake: *** No rule\nok\n```"
        self.assertEqual(_targets(verifyReadmeCommands(readme, [])), [(2, "make", "check")])

    def test_line_continuations_are_joined(self) -> None:
        readme = "```sh\nmake \\\n  lint \\\n  test\n```"
        findings = verifyReadmeCommands(readme, ["lint"])
        self.assertEqual(_targets(findings), [(2, "make", "test")])
        self.assertEqual(findings[0].command, "make lint test")

    def test_continuation_does_not_leak_past_closing_fence(self) -> None:
        readme = "```sh\nmake a \\\n```\n```sh\nmake b\n```"
        self.assertEqual(_targets(verifyReadmeCommands(readme, [])), [(5, "make", "b")])

    def test_crlf_line_endings(self) -> None:
        readme = "```sh\r\nmake a\r\n```\r\n"
        self.assertEqual(_targets(verifyReadmeCommands(readme, [])), [(2, "make", "a")])

    def test_empty_readme(self) -> None:
        self.assertEqual(verifyReadmeCommands("", []), [])


class TestKnownTargets(unittest.TestCase):
    def test_dot_slash_is_ignored_on_both_sides(self) -> None:
        readme = "```sh\n./scripts/a.sh\nbash scripts/b.sh\n```"
        self.assertEqual(
            verifyReadmeCommands(readme, ["scripts/a.sh", "./scripts/b.sh"]), []
        )

    def test_known_targets_are_stripped(self) -> None:
        self.assertEqual(verifyReadmeCommands("```sh\nmake test\n```", [" test "]), [])

    def test_known_targets_accept_any_iterable(self) -> None:
        readme = "```sh\nmake test\n```"
        self.assertEqual(verifyReadmeCommands(readme, (name for name in ["test"])), [])
        self.assertEqual(verifyReadmeCommands(readme, frozenset({"test"})), [])

    def test_target_matching_is_case_sensitive(self) -> None:
        findings = verifyReadmeCommands("```sh\nmake Test\n```", ["test"])
        self.assertEqual(_targets(findings), [(2, "make", "Test")])


class TestErrors(unittest.TestCase):
    def test_readme_must_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            verifyReadmeCommands(b"```sh\nmake\n```", [])  # type: ignore[arg-type]

    def test_known_targets_must_not_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            verifyReadmeCommands("", "test")

    def test_known_targets_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            verifyReadmeCommands("", 3)  # type: ignore[arg-type]

    def test_known_target_must_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            verifyReadmeCommands("", ["ok", 1])  # type: ignore[list-item]

    def test_known_target_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            verifyReadmeCommands("", ["  "])


if __name__ == "__main__":
    unittest.main()
