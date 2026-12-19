"""Tests for the dead-code entrypoint detector.

The detector is a pure static analysis: it never imports or executes the
repository under test, so every case is expressed as an in-memory file map.
"""

import dataclasses
import inspect
import json
import unittest
from pathlib import Path

from repo_ready.dead_code_entrypoint_detector import (
    EntrypointFinding,
    detectDeadCodeEntrypoints,
)

CLI_SOURCE = """\
def main(argv=None):
    return 0


def other(argv=None):
    return 1
"""


def cli_files(**extra: str) -> dict[str, str]:
    return {"src/pkg/cli.py": CLI_SOURCE, **extra}


def only(findings: list[EntrypointFinding]) -> EntrypointFinding:
    assert len(findings) == 1, findings
    return findings[0]


class TestPublicApi(unittest.TestCase):
    def test_exported_names(self) -> None:
        import repo_ready.dead_code_entrypoint_detector as module

        self.assertEqual(
            set(module.__all__), {"EntrypointFinding", "detectDeadCodeEntrypoints"}
        )

    def test_signature_parameter_names(self) -> None:
        params = inspect.signature(detectDeadCodeEntrypoints).parameters
        self.assertEqual(list(params), ["entrypoints", "files"])

    def test_finding_dataclass_fields(self) -> None:
        names = {field.name for field in dataclasses.fields(EntrypointFinding)}
        self.assertEqual(
            names,
            {
                "name",
                "target",
                "module",
                "attribute",
                "kind",
                "source",
                "searched_files",
                "references",
                "dead",
            },
        )

    def test_finding_is_frozen(self) -> None:
        finding = detectDeadCodeEntrypoints(["pkg.cli:main"], cli_files())[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.dead = False  # type: ignore[misc]

    def test_no_entrypoints_returns_empty_list(self) -> None:
        self.assertEqual(detectDeadCodeEntrypoints([], cli_files()), [])
        self.assertEqual(detectDeadCodeEntrypoints(iter(()), cli_files()), [])

    def test_empty_files_still_report_declared_entrypoint(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], {}))
        self.assertTrue(finding.dead)
        self.assertEqual(finding.searched_files, ())
        self.assertEqual(finding.references, ())


class TestDeclarationParsing(unittest.TestCase):
    def test_colon_target_splits_module_and_attribute(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], cli_files()))
        self.assertEqual(finding.module, "pkg.cli")
        self.assertEqual(finding.attribute, "main")
        self.assertEqual(finding.kind, "module")
        self.assertIsNone(finding.name)
        self.assertIsNone(finding.source)
        self.assertEqual(finding.target, "pkg.cli:main")

    def test_nested_attribute_is_preserved(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:Commands.run"], cli_files()))
        self.assertEqual(finding.module, "pkg.cli")
        self.assertEqual(finding.attribute, "Commands.run")

    def test_dotted_target_resolves_longest_module_prefix(self) -> None:
        files = {
            "src/pkg/__init__.py": "",
            "src/pkg/cli.py": CLI_SOURCE,
            "src/pkg/cli/main.py": CLI_SOURCE,
        }
        self.assertEqual(
            only(detectDeadCodeEntrypoints(["pkg.cli.main"], files)).module,
            "pkg.cli.main",
        )
        finding = only(detectDeadCodeEntrypoints(["pkg.cli.main.main"], files))
        self.assertEqual(finding.module, "pkg.cli.main")
        self.assertEqual(finding.attribute, "main")

    def test_dotted_target_without_module_keeps_whole_name(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["ghost.tool:main"], {}))
        self.assertEqual(finding.module, "ghost.tool")
        self.assertEqual(finding.attribute, "main")

    def test_name_equals_target_string(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["pkg-tool = pkg.cli:main"], cli_files()))
        self.assertEqual(finding.name, "pkg-tool")
        self.assertEqual(finding.target, "pkg.cli:main")
        self.assertEqual(finding.kind, "console_script")

    def test_mapping_declaration_carries_metadata(self) -> None:
        declaration = {
            "name": "pkg-tool",
            "target": "pkg.cli:main",
            "source": "pyproject.toml",
            "kind": "console_script",
            "extra": "ignored",
        }
        finding = only(
            detectDeadCodeEntrypoints(
                [declaration], cli_files(**{"pyproject.toml": ""})
            )
        )
        self.assertEqual(finding.name, "pkg-tool")
        self.assertEqual(finding.target, "pkg.cli:main")
        self.assertEqual(finding.source, "pyproject.toml")
        self.assertEqual(finding.kind, "console_script")

    def test_mapping_without_name_is_a_module_entrypoint(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints([{"target": "pkg.cli:main"}], cli_files())
        )
        self.assertIsNone(finding.name)
        self.assertEqual(finding.kind, "module")

    def test_explicit_kind_overrides_default(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "tool", "target": "pkg.cli:main", "kind": "hook"}],
                cli_files(),
            )
        )
        self.assertEqual(finding.kind, "hook")

    def test_file_target_maps_to_module_without_attribute(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["src/pkg/cli.py"], cli_files()))
        self.assertEqual(finding.module, "pkg.cli")
        self.assertIsNone(finding.attribute)

    def test_file_target_without_source_prefix(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["pkg/cli.py"], cli_files()))
        self.assertEqual(finding.module, "pkg.cli")

    def test_file_target_lib_prefix_and_windows_separator(self) -> None:
        files = {"lib/pkg/cli.py": CLI_SOURCE, "app.py": "import pkg.cli\n"}
        finding = only(detectDeadCodeEntrypoints([r"lib\pkg\cli.py"], files))
        self.assertEqual(finding.module, "pkg.cli")
        self.assertEqual(finding.references, ("app.py",))

    def test_package_target_names_package(self) -> None:
        files = {"src/pkg/__init__.py": "", "src/pkg/__main__.py": "from .cli import main\n"}
        finding = only(detectDeadCodeEntrypoints(["src/pkg/__init__.py"], files))
        self.assertEqual(finding.module, "pkg")
        self.assertIsNone(finding.attribute)

    def test_duplicate_declarations_each_get_a_finding(self) -> None:
        findings = detectDeadCodeEntrypoints(["pkg.cli:main", "pkg.cli:main"], cli_files())
        self.assertEqual(len(findings), 2)

    def test_entrypoint_property_formats_resolved_target(self) -> None:
        with_attr = only(detectDeadCodeEntrypoints(["pkg.cli:main"], cli_files()))
        without_attr = only(detectDeadCodeEntrypoints(["pkg.cli"], cli_files()))
        self.assertEqual(with_attr.entrypoint, "pkg.cli:main")
        self.assertEqual(without_attr.entrypoint, "pkg.cli")

    def test_to_dict_round_trips_through_json(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "tool", "target": "pkg.cli:main"}],
                cli_files(**{"app.py": "import pkg.cli\n"}),
            )
        )
        data = finding.to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(data["references"], ["app.py"])
        self.assertIs(data["dead"], False)
        self.assertIsInstance(data["searched_files"], list)


class TestCodeReferences(unittest.TestCase):
    def test_plain_import_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"], cli_files(**{"src/pkg/app.py": "import pkg.cli\n"})
            )
        )
        self.assertFalse(finding.dead)
        self.assertEqual(finding.references, ("src/pkg/app.py",))

    def test_from_import_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "from pkg.cli import main\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_aliased_import_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "import pkg.cli as cli\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_from_package_import_submodule_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "from pkg import cli\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_from_package_import_other_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "from pkg import other\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_relative_import_same_package_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "from .cli import main\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_relative_parent_import_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/sub/app.py": "from ..cli import main\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_relative_import_of_other_module_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "from .other import main\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_import_of_submodule_attribute_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "from pkg.cli.main import f\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_dotted_usage_of_attribute_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "entry = pkg.cli.main\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_nested_attribute_head_is_not_enough(self) -> None:
        head_only = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:Commands.run"],
                cli_files(**{"src/pkg/app.py": "x = pkg.cli.Commands\n"}),
            )
        )
        self.assertTrue(head_only.dead)
        full = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:Commands.run"],
                cli_files(**{"src/pkg/app.py": "x = pkg.cli.Commands.run\n"}),
            )
        )
        self.assertFalse(full.dead)

    def test_module_only_entrypoint_referenced_by_split_import(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli"], cli_files(**{"src/pkg/app.py": "from pkg import cli\n"})
            )
        )
        self.assertFalse(finding.dead)

    def test_package_entrypoint_referenced_by_import(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["src/pkg/__init__.py"],
                {"src/pkg/__init__.py": "", "src/pkg/app.py": "import pkg\n"},
            )
        )
        self.assertFalse(finding.dead)

    def test_file_target_referenced_by_dotted_import(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["src/pkg/cli.py"], cli_files(**{"app.py": "import pkg.cli\n"})
            )
        )
        self.assertFalse(finding.dead)

    def test_file_target_referenced_by_split_import(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["src/pkg/cli.py"], cli_files(**{"app.py": "from pkg import cli\n"})
            )
        )
        self.assertFalse(finding.dead)

    def test_prefix_collision_is_not_a_reference(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(
                    **{
                        "src/pkg/client.py": "import pkg.client\n",
                        "src/pkg/cli_extra.py": "import pkg.cli_extra\n",
                    }
                ),
            )
        )
        self.assertTrue(finding.dead)

    def test_docstring_looking_like_import_is_not_a_reference(self) -> None:
        source = '"""\nimport pkg.cli\nfrom pkg.cli import main\n"""\n'
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"], cli_files(**{"src/pkg/app.py": source})
            )
        )
        self.assertTrue(finding.dead)

    def test_path_named_only_in_a_string_is_not_code(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["src/pkg/cli.py"],
                cli_files(**{"app.py": 'x = "src/pkg/cli.py"\n'}),
            )
        )
        self.assertTrue(finding.dead)


class TestTextReferences(unittest.TestCase):
    def test_console_script_name_in_markdown_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"docs/usage.md": "Run pkg-tool --help for options.\n"}),
            )
        )
        self.assertFalse(finding.dead)
        self.assertEqual(finding.references, ("docs/usage.md",))

    def test_console_script_name_in_shell_wrapper_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"bin/pkg-tool": '#!/bin/sh\nexec pkg-tool "$@"\n'}),
            )
        )
        self.assertFalse(finding.dead)

    def test_console_script_name_in_python_string_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"src/pkg/help.py": 'USAGE = "run pkg-tool first"\n'}),
            )
        )
        self.assertFalse(finding.dead)

    def test_console_script_name_in_python_comment_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"src/pkg/x.py": "# pkg-tool\nx = 1\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_console_script_name_in_test_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"tests/test_tool.py": 'COMMAND = ["pkg-tool"]\n'}),
            )
        )
        self.assertTrue(finding.dead)

    def test_dotted_target_literal_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"], cli_files(**{"src/pkg/app.py": 'ENTRY = "pkg.cli:main"\n'})
            )
        )
        self.assertFalse(finding.dead)

    def test_dotted_target_in_markdown_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"], cli_files(**{"README.md": "Entry: `pkg.cli:main`\n"})
            )
        )
        self.assertFalse(finding.dead)

    def test_short_target_without_package_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"], cli_files(**{"README.md": "entry: cli:main\n"})
            )
        )
        self.assertFalse(finding.dead)

    def test_dotted_target_in_test_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"tests/test_cli.py": 'DESCRIPTION = "pkg.cli:main"\n'}),
            )
        )
        self.assertTrue(finding.dead)

    def test_plain_module_target_prose_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli"], cli_files(**{"README.md": "Run pkg.cli to start\n"})
            )
        )
        self.assertFalse(finding.dead)

    def test_comment_naming_target_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(
                    **{"src/pkg/app.py": "# started via pkg.cli:main\ndef f():\n    pass\n"}
                ),
            )
        )
        self.assertFalse(finding.dead)

    def test_comment_naming_console_script_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"src/pkg/app.py": "# pkg-tool: pkg.cli:main\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_comment_with_only_the_console_script_name_is_noise(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main"}],
                cli_files(**{"src/pkg/app.py": "# pkg-tool\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_comment_in_test_file_is_ignored(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"tests/test_x.py": "# pkg.cli:main\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_noqa_comment_is_ignored(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "# noqa pkg.cli:main\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_inline_comment_is_not_evidence(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "x = 1  # pkg.cli:main\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_module_name_alone_in_comment_is_not_evidence(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": "# see pkg.cli\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_short_name_with_identifier_suffix_is_not_a_match(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "tool", "target": "pkg.cli:main"}],
                cli_files(**{"a.py": 'x = "tool_extra"\n'}),
            )
        )
        self.assertTrue(finding.dead)

    def test_escaped_quotes_do_not_confuse_literal_matching(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/app.py": 'x = "say \\"pkg.cli:main\\""\n'}),
            )
        )
        self.assertFalse(finding.dead)


class TestCommandInvocation(unittest.TestCase):
    def test_python_dash_m_in_string_list_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"src/pkg/runner.py": "run(['python', '-m', 'pkg.cli'])\n"}),
            )
        )
        self.assertFalse(finding.dead)
        self.assertEqual(finding.references, ("src/pkg/runner.py",))

    def test_python_dash_m_in_shell_script_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"bin/run": '#!/bin/sh\nexec python -m pkg.cli "$@"\n'}),
            )
        )
        self.assertFalse(finding.dead)

    def test_python_dash_m_with_attribute_argument(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"run.sh": "python -m pkg.cli main\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_dash_m_of_another_module_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"run.sh": "python -m pkg.client\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_dash_m_hyphenated_word_is_dead(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"run.sh": "python-m pkg.cli\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_dash_m_in_test_file_marks_alive(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:main"],
                cli_files(**{"tests/test_cli.py": 'run(["python", "-m", "pkg.cli"])\n'}),
            )
        )
        self.assertFalse(finding.dead)

    def test_package_entrypoint_dash_m_main(self) -> None:
        files = {"src/pkg/__init__.py": "", "src/pkg/__main__.py": ""}
        finding = only(
            detectDeadCodeEntrypoints(
                ["src/pkg/__init__.py"], {**files, "run.sh": "python -m pkg.__main__\n"}
            )
        )
        self.assertFalse(finding.dead)

    def test_dash_m_for_nested_attribute_full_path(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:Commands.run"],
                cli_files(**{"run.sh": "python -m pkg.cli.Commands.run\n"}),
            )
        )
        self.assertFalse(finding.dead)

    def test_dash_m_for_nested_attribute_head_is_not_enough(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:Commands.run"],
                cli_files(**{"run.sh": "python -m pkg.cli.Commands\n"}),
            )
        )
        self.assertTrue(finding.dead)

    def test_dash_m_for_nested_attribute_argument_is_not_enough(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["pkg.cli:Commands.run"],
                cli_files(**{"run.sh": "python -m pkg.cli.Commands run\n"}),
            )
        )
        self.assertTrue(finding.dead)


class TestDeadCodeFindings(unittest.TestCase):
    def test_unreferenced_entrypoint_is_dead(self) -> None:
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], cli_files()))
        self.assertTrue(finding.dead)
        self.assertEqual(finding.references, ())

    def test_own_module_is_not_searched_for_itself(self) -> None:
        files = cli_files(
            **{
                "src/pkg/cli.py": CLI_SOURCE + "\n# pkg.cli:main\n",
                "app.py": "x = 1\n",
            }
        )
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], files))
        self.assertNotIn("src/pkg/cli.py", finding.searched_files)
        self.assertEqual(finding.searched_files, ("app.py",))
        self.assertTrue(finding.dead)

    def test_declaration_source_is_not_searched(self) -> None:
        files = cli_files(
            **{"pyproject.toml": '[project.scripts]\npkg-tool = "pkg.cli:main"\n'}
        )
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "pkg-tool", "target": "pkg.cli:main", "source": "pyproject.toml"}],
                files,
            )
        )
        self.assertTrue(finding.dead)
        self.assertNotIn("pyproject.toml", finding.searched_files)

    def test_manifest_repetition_without_source_is_not_a_reference(self) -> None:
        files = cli_files(
            **{"pyproject.toml": '[project.scripts]\npkg-tool = "pkg.cli:main"\n'}
        )
        finding = only(
            detectDeadCodeEntrypoints([{"name": "pkg-tool", "target": "pkg.cli:main"}], files)
        )
        self.assertTrue(finding.dead)
        self.assertEqual(finding.references, ())

    def test_manifest_line_with_a_different_name_is_no_reference(self) -> None:
        files = cli_files(**{"pyproject.toml": '[tool.other]\nentry = "pkg.cli:main"\n'})
        finding = only(
            detectDeadCodeEntrypoints([{"name": "pkg-tool", "target": "pkg.cli:main"}], files)
        )
        self.assertTrue(finding.dead)

    def test_manifest_comment_mentioning_the_name_counts(self) -> None:
        files = cli_files(
            **{"pyproject.toml": '# run with pkg-tool\n[tool.other]\nx = 1\n'}
        )
        finding = only(
            detectDeadCodeEntrypoints([{"name": "pkg-tool", "target": "pkg.cli:main"}], files)
        )
        self.assertFalse(finding.dead)

    def test_searched_files_exclude_own_and_source_and_are_sorted(self) -> None:
        files = cli_files(
            **{
                "pyproject.toml": "",
                "docs/a.md": "notes\n",
                "z.py": "x = 1\n",
                "src/pkg/other.py": "y = 2\n",
            }
        )
        finding = only(
            detectDeadCodeEntrypoints(
                [{"name": "tool", "target": "pkg.cli:main", "source": "pyproject.toml"}],
                files,
            )
        )
        self.assertEqual(
            finding.searched_files,
            ("docs/a.md", "src/pkg/other.py", "z.py"),
        )

    def test_references_are_sorted(self) -> None:
        files = cli_files(
            **{
                "src/pkg/z.py": "import pkg.cli\n",
                "src/pkg/a.py": "import pkg.cli\n",
                "src/pkg/m.py": "import pkg.cli\n",
            }
        )
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], files))
        self.assertEqual(
            finding.references,
            ("src/pkg/a.py", "src/pkg/m.py", "src/pkg/z.py"),
        )

    def test_entrypoint_without_source_file_is_still_reported(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(
                ["ghost.mod:main"], cli_files(**{"app.py": "import pkg.cli\n"})
            )
        )
        self.assertTrue(finding.dead)
        self.assertEqual(finding.module, "ghost.mod")
        self.assertEqual(finding.searched_files, ("app.py", "src/pkg/cli.py"))

    def test_two_attributes_share_evidence_but_are_reported_separately(self) -> None:
        findings = detectDeadCodeEntrypoints(
            ["pkg.cli:main", "pkg.cli:missing"],
            cli_files(**{"app.py": "from pkg.cli import main\n"}),
        )
        by_attribute = {f.attribute: f.dead for f in findings}
        self.assertEqual(by_attribute, {"main": False, "missing": False})

    def test_dead_attribute_is_dead_when_module_unimported(self) -> None:
        finding = only(
            detectDeadCodeEntrypoints(["pkg.cli:missing"], cli_files())
        )
        self.assertTrue(finding.dead)


class TestDeterminism(unittest.TestCase):
    def test_findings_sorted_by_module_attribute_name(self) -> None:
        files = {"src/pkg/zz.py": "", "src/pkg/aa.py": "", "src/pkg/mm.py": ""}
        entrypoints = [
            {"name": "zeta", "target": "pkg.zz:main"},
            {"name": "alpha", "target": "pkg.aa:main"},
            {"target": "pkg.aa:main"},
            "pkg.mm",
        ]
        findings = detectDeadCodeEntrypoints(entrypoints, files)
        keys = [(f.module, f.attribute or "", f.name or "", f.target) for f in findings]
        self.assertEqual(keys, sorted(keys))

    def test_input_order_does_not_change_result(self) -> None:
        files = cli_files(**{"src/pkg/app.py": "import pkg.cli\n"})
        forward = detectDeadCodeEntrypoints(["pkg.cli:main", "pkg.cli:other"], files)
        backward = detectDeadCodeEntrypoints(
            ["pkg.cli:other", "pkg.cli:main"], dict(reversed(list(files.items())))
        )
        self.assertEqual(forward, backward)

    def test_repeated_calls_are_identical(self) -> None:
        files = cli_files(**{"app.py": "import pkg.cli\n"})
        first = detectDeadCodeEntrypoints(["pkg.cli:main"], files)
        second = detectDeadCodeEntrypoints(["pkg.cli:main"], files)
        self.assertEqual(first, second)

    def test_bytes_content_matches_str_content(self) -> None:
        text = cli_files(**{"app.py": "import pkg.cli\n"})
        as_bytes = {path: value.encode("utf-8") for path, value in text.items()}
        self.assertEqual(
            detectDeadCodeEntrypoints(["pkg.cli:main"], text),
            detectDeadCodeEntrypoints(["pkg.cli:main"], as_bytes),
        )

    def test_utf8_bom_is_ignored(self) -> None:
        files = cli_files(**{"app.py": "\ufeffimport pkg.cli\n"})
        self.assertFalse(only(detectDeadCodeEntrypoints(["pkg.cli:main"], files)).dead)

    def test_unicode_content_is_handled(self) -> None:
        files = cli_files(
            **{"app.py": "label = 'héllo pkg.cli:main ✓'\n"}
        )
        self.assertFalse(only(detectDeadCodeEntrypoints(["pkg.cli:main"], files)).dead)

    def test_paths_normalized_to_posix(self) -> None:
        files = {"src/pkg/cli.py": CLI_SOURCE, "src\\pkg\\app.py": "import pkg.cli\n"}
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], files))
        self.assertEqual(finding.references, ("src/pkg/app.py",))
        self.assertIn("src/pkg/app.py", finding.searched_files)

    def test_double_slash_and_dot_segments_collapse(self) -> None:
        files = {"src//pkg/./cli.py": CLI_SOURCE, "src/pkg/app.py": "import pkg.cli\n"}
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], files))
        self.assertEqual(finding.module, "pkg.cli")
        self.assertFalse(finding.dead)

    def test_empty_source_files(self) -> None:
        files = {"src/pkg/cli.py": "", "src/pkg/empty.py": "", "README.md": ""}
        finding = only(detectDeadCodeEntrypoints(["pkg.cli:main"], files))
        self.assertTrue(finding.dead)
        self.assertEqual(finding.searched_files, ("README.md", "src/pkg/empty.py"))


class TestErrors(unittest.TestCase):
    def test_bad_declarations_raise_value_error(self) -> None:
        bad_targets = [
            "",
            "   ",
            "mod:",
            ":attr",
            "mod:a:b",
            "mod:a..b",
            "1mod:attr",
            "mod:1attr",
            "mod name:attr",
            "pkg/not_python.txt",
            "tool = ",
            "= mod:attr",
            "*.txt",
        ]
        for target in bad_targets:
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    detectDeadCodeEntrypoints([target], cli_files())

    def test_bad_files_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints([], [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints([], {"a.py": 3})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints([], {1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints([], None)  # type: ignore[arg-type]

    def test_bare_string_or_mapping_entrypoints_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints("pkg.cli:main", cli_files())
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints(b"pkg.cli:main", cli_files())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            detectDeadCodeEntrypoints(
                {"target": "pkg.cli:main"}, cli_files()  # type: ignore[arg-type]
            )

    def test_bad_entrypoint_items_raise_type_error(self) -> None:
        bad_items = (
            3,
            None,
            {"name": "x"},
            {"target": 3},
            {"target": "a:main", "name": 3},
            {"target": "a:main", "source": 3},
        )
        for item in bad_items:
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    detectDeadCodeEntrypoints([item], cli_files())  # type: ignore[list-item]

    def test_escaping_paths_raise_value_error(self) -> None:
        for path in ("../x.py", "/abs/x.py", "a/../../x.py"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    detectDeadCodeEntrypoints([], {path: ""})

    def test_error_messages_do_not_leak_file_contents(self) -> None:
        secret = "super-secret-content"
        with self.assertRaises(TypeError) as ctx:
            detectDeadCodeEntrypoints(
                [], {"a.py": 3, "b.py": secret}  # type: ignore[dict-item]
            )
        self.assertNotIn(secret, str(ctx.exception))


class TestRepositoryLayouts(unittest.TestCase):
    def test_flat_layout_with_console_script(self) -> None:
        files = {
            "mytool/__init__.py": "",
            "mytool/cli.py": CLI_SOURCE,
            "bin/mytool": "#!/bin/sh\npython -m mytool.cli\n",
            "README.md": "# mytool\n\n`mytool --help`\n",
        }
        findings = detectDeadCodeEntrypoints(
            [
                {"name": "mytool", "target": "mytool.cli:main", "source": "pyproject.toml"},
                {"name": "mytool-dead", "target": "mytool.cli:gone"},
            ],
            files,
        )
        result = {(f.name, f.dead) for f in findings}
        self.assertEqual(result, {("mytool", False), ("mytool-dead", True)})

    def test_monorepo_member_entries(self) -> None:
        files = {
            "packages/a/src/a/cli.py": CLI_SOURCE,
            "packages/a/src/a/__init__.py": "",
            "packages/a/pyproject.toml": '[project.scripts]\na-tool = "a.cli:main"\n',
            "packages/a/README.md": "Run `a-tool` to start.\n",
            "packages/b/src/b/cli.py": CLI_SOURCE,
            "packages/b/README.md": "no mention\n",
        }
        findings = detectDeadCodeEntrypoints(
            [
                {"name": "a-tool", "target": "a.cli:main", "source": "packages/a/pyproject.toml"},
                {"name": "b-tool", "target": "b.cli:main", "source": "packages/b/pyproject.toml"},
            ],
            files,
        )
        self.assertEqual(len(findings), 2)
        a_finding = [f for f in findings if f.module == "a.cli"][0]
        b_finding = [f for f in findings if f.module == "b.cli"][0]
        self.assertFalse(a_finding.dead)
        self.assertTrue(b_finding.dead)
        self.assertIn("packages/a/README.md", a_finding.references)

    def test_existing_repo_pyproject_script_is_found_alive(self) -> None:
        root = Path(__file__).resolve().parents[1]
        src = root / "src" / "repo_ready"
        files: dict[str, str] = {}
        for path in sorted(src.glob("*.py")):
            files[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
        files["pyproject.toml"] = (root / "pyproject.toml").read_text(encoding="utf-8")
        finding = only(
            detectDeadCodeEntrypoints(
                [
                    {
                        "name": "repo-ready",
                        "target": "repo_ready.cli:main",
                        "source": "pyproject.toml",
                    }
                ],
                files,
            )
        )
        self.assertEqual(finding.module, "repo_ready.cli")
        self.assertEqual(finding.attribute, "main")
        self.assertFalse(finding.dead)
        self.assertNotIn("src/repo_ready/cli.py", finding.searched_files)
        self.assertIn("src/repo_ready/__main__.py", finding.references)


if __name__ == "__main__":
    unittest.main()
