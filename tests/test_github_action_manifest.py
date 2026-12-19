import dataclasses
import json
import unittest

from repo_ready.github_action_manifest import (
    ACTION_REPOSITORY,
    MAX_DESCRIPTION_LENGTH,
    ActionInput,
    ActionManifest,
    ActionManifestError,
    ActionOutput,
    ActionStep,
    audit_action_yml,
    default_manifest,
    marketplace_metadata,
    render_action_yml,
    validate_manifest,
)


def minimal_manifest(**changes: object) -> ActionManifest:
    manifest = ActionManifest(
        name="Demo",
        description="Demo action.",
        author="someone",
        icon="zap",
        color="blue",
        steps=(ActionStep("Say hi", run="echo hi\n", shell="bash"),),
    )
    return dataclasses.replace(manifest, **changes)


def run_step(**changes: object) -> ActionStep:
    return dataclasses.replace(ActionStep("Step", run="echo ok\n", shell="bash"), **changes)


class TestDefaultManifest(unittest.TestCase):
    def test_default_manifest_is_valid(self) -> None:
        self.assertEqual(validate_manifest(default_manifest()), ())

    def test_render_is_deterministic(self) -> None:
        self.assertEqual(
            render_action_yml(default_manifest()), render_action_yml(default_manifest())
        )

    def test_render_contains_expected_sections(self) -> None:
        text = render_action_yml(default_manifest())
        self.assertTrue(text.startswith('name: "repo-ready check"\n'))
        self.assertTrue(text.endswith('branding:\n  icon: "check-circle"\n  color: "green"\n'))
        self.assertIn("  using: composite\n", text)
        self.assertIn("      uses: actions/setup-python@v5.6.0\n", text)
        self.assertIn('    value: "${{ steps.check.outputs.exit-code }}"\n', text)
        self.assertIn('        INPUT_PATH: "${{ inputs.path }}"\n', text)
        self.assertIn('        repo-ready check "$INPUT_PATH" --format "$INPUT_FORMAT"\n', text)

    def test_rendered_action_passes_audit(self) -> None:
        self.assertEqual(audit_action_yml(render_action_yml(default_manifest())), ())

    def test_run_scripts_never_interpolate_expressions(self) -> None:
        for step in default_manifest().steps:
            if step.run is not None:
                self.assertNotIn("${{", step.run)


class TestRenderActionYml(unittest.TestCase):
    def test_minimal_manifest_layout(self) -> None:
        self.assertEqual(
            render_action_yml(minimal_manifest()),
            'name: "Demo"\n'
            'author: "someone"\n'
            'description: "Demo action."\n'
            "runs:\n"
            "  using: composite\n"
            "  steps:\n"
            '    - name: "Say hi"\n'
            "      shell: bash\n"
            "      run: |\n"
            "        echo hi\n"
            "branding:\n"
            '  icon: "zap"\n'
            '  color: "blue"\n',
        )

    def test_required_input_without_default(self) -> None:
        manifest = minimal_manifest(inputs=(ActionInput("token", "API token.", required=True),))
        text = render_action_yml(manifest)
        self.assertIn('  token:\n    description: "API token."\n    required: true\n', text)
        self.assertNotIn("default:", text)

    def test_empty_default_is_rendered(self) -> None:
        manifest = minimal_manifest(inputs=(ActionInput("extra", "Extra args.", default=""),))
        self.assertIn('    default: ""\n', render_action_yml(manifest))

    def test_values_are_quoted_against_yaml_injection(self) -> None:
        manifest = minimal_manifest(
            description='Say "hi": #1 \\ done',
            inputs=(ActionInput("version", "Version.", default="3.10"),),
        )
        text = render_action_yml(manifest)
        self.assertIn('description: "Say \\"hi\\": #1 \\\\ done"\n', text)
        self.assertIn('    default: "3.10"\n', text)
        self.assertEqual(json.loads(text.splitlines()[2].split(": ", 1)[1]), manifest.description)

    def test_non_ascii_text_is_kept(self) -> None:
        manifest = minimal_manifest(name="Prüfung")
        self.assertIn('name: "Prüfung"\n', render_action_yml(manifest))

    def test_multiline_run_keeps_blank_lines_and_indentation(self) -> None:
        step = run_step(run="if true; then\n  echo a\nfi\n\necho b\n")
        text = render_action_yml(minimal_manifest(steps=(step,)))
        self.assertIn(
            "      run: |\n"
            "        if true; then\n"
            "          echo a\n"
            "        fi\n"
            "\n"
            "        echo b\n",
            text,
        )

    def test_invalid_manifest_raises(self) -> None:
        with self.assertRaises(ActionManifestError) as raised:
            render_action_yml(minimal_manifest(color="pink", icon="Bad Icon"))
        self.assertIn("branding color", str(raised.exception))
        self.assertIn("branding icon", str(raised.exception))


class TestValidateManifest(unittest.TestCase):
    def assertProblem(self, manifest: ActionManifest, fragment: str) -> None:
        problems = validate_manifest(manifest)
        self.assertTrue(
            any(fragment in problem for problem in problems),
            f"{fragment!r} not in {problems!r}",
        )

    def test_empty_text_fields(self) -> None:
        self.assertProblem(minimal_manifest(name=" "), "name must not be empty")
        self.assertProblem(minimal_manifest(description=""), "description must not be empty")
        self.assertProblem(minimal_manifest(author=""), "author must not be empty")

    def test_control_characters_rejected(self) -> None:
        self.assertProblem(minimal_manifest(name="a\nb"), "name must be a single line")
        self.assertProblem(minimal_manifest(description="a\tb"), "description must be a single line")

    def test_description_length_limit(self) -> None:
        exact = minimal_manifest(description="x" * MAX_DESCRIPTION_LENGTH)
        self.assertEqual(validate_manifest(exact), ())
        self.assertProblem(
            minimal_manifest(description="x" * (MAX_DESCRIPTION_LENGTH + 1)),
            f"the Marketplace allows at most {MAX_DESCRIPTION_LENGTH}",
        )

    def test_branding(self) -> None:
        self.assertProblem(minimal_manifest(icon="Zap"), "branding icon")
        self.assertProblem(minimal_manifest(icon=""), "branding icon")
        self.assertProblem(minimal_manifest(color="gray"), "branding color")
        self.assertEqual(validate_manifest(minimal_manifest(color="gray-dark")), ())

    def test_input_ids(self) -> None:
        self.assertProblem(
            minimal_manifest(inputs=(ActionInput("1st", "First."),)), "input id must start"
        )
        self.assertProblem(
            minimal_manifest(inputs=(ActionInput("a b", "Spaced."),)), "input id must start"
        )
        duplicated = (ActionInput("Path", "One."), ActionInput("path", "Two."))
        self.assertProblem(minimal_manifest(inputs=duplicated), "duplicate input 'path'")

    def test_input_fields(self) -> None:
        self.assertProblem(
            minimal_manifest(inputs=(ActionInput("x", ""),)), "input 'x' description"
        )
        self.assertProblem(
            minimal_manifest(inputs=(ActionInput("x", "X.", default="a\nb"),)),
            "input 'x' default",
        )

    def test_outputs(self) -> None:
        self.assertProblem(
            minimal_manifest(outputs=(ActionOutput("result", "Result.", ""),)),
            "output 'result' value must not be empty",
        )
        self.assertProblem(
            minimal_manifest(outputs=(ActionOutput("re sult", "Result.", "v"),)),
            "output id must start",
        )
        duplicated = (ActionOutput("a", "A.", "1"), ActionOutput("a", "A.", "2"))
        self.assertProblem(minimal_manifest(outputs=duplicated), "duplicate output 'a'")

    def test_steps_required(self) -> None:
        self.assertProblem(minimal_manifest(steps=()), "at least one step")

    def test_step_needs_exactly_one_action(self) -> None:
        both = run_step(uses="actions/checkout@v4.2.2")
        neither = ActionStep("Nothing")
        self.assertProblem(minimal_manifest(steps=(both,)), "exactly one of 'uses' or 'run'")
        self.assertProblem(minimal_manifest(steps=(neither,)), "exactly one of 'uses' or 'run'")

    def test_uses_must_be_pinned(self) -> None:
        for uses in ("actions/checkout", "checkout@v4", "actions/checkout@"):
            with self.subTest(uses=uses):
                self.assertProblem(
                    minimal_manifest(steps=(ActionStep("Checkout", uses=uses),)),
                    "'uses' must be pinned",
                )
        pinned = ActionStep("Checkout", uses="actions/checkout@v4.2.2")
        self.assertEqual(validate_manifest(minimal_manifest(steps=(pinned,))), ())

    def test_run_rejects_expressions(self) -> None:
        step = run_step(run="echo ${{ inputs.path }}\n")
        self.assertProblem(minimal_manifest(steps=(step,)), "must not contain '${{' expressions")

    def test_run_shape(self) -> None:
        self.assertProblem(minimal_manifest(steps=(run_step(run="  \n"),)), "'run' must not be empty")
        self.assertProblem(
            minimal_manifest(steps=(run_step(run="  echo\n"),)), "must not start with whitespace"
        )

    def test_shell_rules(self) -> None:
        self.assertProblem(minimal_manifest(steps=(run_step(shell=None),)), "requires 'shell'")
        self.assertProblem(minimal_manifest(steps=(run_step(shell="zsh"),)), "requires 'shell'")
        uses_with_shell = ActionStep("Checkout", uses="actions/checkout@v4.2.2", shell="bash")
        self.assertProblem(minimal_manifest(steps=(uses_with_shell,)), "only valid with 'run'")

    def test_step_ids_and_maps(self) -> None:
        steps = (run_step(id="one"), run_step(id="one"))
        self.assertProblem(minimal_manifest(steps=steps), "duplicate step 'one'")
        self.assertProblem(minimal_manifest(steps=(run_step(id="bad id"),)), "step 1 id")
        env = (("A", "1"), ("A", "2"))
        self.assertProblem(minimal_manifest(steps=(run_step(env=env),)), "duplicate step 1 env key 'A'")
        self.assertProblem(
            minimal_manifest(steps=(run_step(env=(("A", "x\ny"),)),)), "step 1 env 'A'"
        )
        self.assertProblem(
            minimal_manifest(steps=(run_step(with_=(("bad key", "1"),)),)), "step 1 with id"
        )

    def test_problems_are_reported_in_stable_order(self) -> None:
        broken = minimal_manifest(name="", color="pink", steps=())
        self.assertEqual(validate_manifest(broken), validate_manifest(broken))
        self.assertEqual(len(validate_manifest(broken)), 3)


class TestMarketplaceMetadata(unittest.TestCase):
    def test_default_listing(self) -> None:
        self.assertEqual(
            marketplace_metadata(default_manifest(), "0.4.0"),
            {
                "repository": ACTION_REPOSITORY,
                "name": "repo-ready check",
                "description": "Check test reproducibility and task readiness of a repository.",
                "author": "heroncovelabs",
                "branding": {"icon": "check-circle", "color": "green"},
                "release_tag": "v0.4.0",
                "major_tag": "v0",
                "uses": "heroncovelabs/repo-ready@v0",
                "marketplace_url": "https://github.com/marketplace/actions/repo-ready-check",
            },
        )

    def test_slug_collapses_punctuation(self) -> None:
        metadata = marketplace_metadata(minimal_manifest(name="  Repo -- Ready!! v2 "), "12.0.3")
        self.assertEqual(
            metadata["marketplace_url"], "https://github.com/marketplace/actions/repo-ready-v2"
        )
        self.assertEqual(metadata["uses"], "heroncovelabs/repo-ready@v12")

    def test_rejects_bad_versions(self) -> None:
        for version in ("v0.4.0", "0.4", "01.2.3", "1.2.3-rc1", ""):
            with self.subTest(version=version):
                with self.assertRaises(ActionManifestError):
                    marketplace_metadata(default_manifest(), version)

    def test_rejects_name_without_slug(self) -> None:
        with self.assertRaises(ActionManifestError):
            marketplace_metadata(minimal_manifest(name="!!!"), "1.0.0")

    def test_rejects_invalid_manifest(self) -> None:
        with self.assertRaises(ActionManifestError):
            marketplace_metadata(minimal_manifest(color="pink"), "1.0.0")


class TestAuditActionYml(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(
            audit_action_yml(""),
            (
                "missing required key 'name'",
                "missing required key 'description'",
                "missing required key 'runs'",
                "missing 'branding' (required for a Marketplace listing)",
            ),
        )

    def test_unknown_and_duplicate_keys(self) -> None:
        text = (
            "name: a\n"
            "description: b\n"
            "runs:\n"
            "  using: node20\n"
            "  name: nested keys are ignored\n"
            "branding:\n"
            "  color: blue\n"
            "on: push\n"
            "name: again\n"
        )
        self.assertEqual(
            audit_action_yml(text),
            ("unknown top-level key 'on'", "duplicate top-level key 'name'"),
        )

    def test_comments_are_ignored(self) -> None:
        text = "# name: commented\ndescription: b\nruns:\nbranding:\n"
        self.assertEqual(audit_action_yml(text), ("missing required key 'name'",))


if __name__ == "__main__":
    unittest.main()
