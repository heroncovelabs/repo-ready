import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.cli import main
from repo_ready.report import FORMATS
from repo_ready.skill import SKILL_SCHEMA_VERSION, export_skill_manifest, render_skill_manifest

TOOL_NAMES = ["repo_ready_check", "repo_ready_emit_contract"]


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


def tools_by_name() -> dict[str, dict]:
    return {tool["name"]: tool for tool in export_skill_manifest()["tools"]}


class TestDeterminism(unittest.TestCase):
    def test_repeated_export_is_equal(self) -> None:
        self.assertEqual(export_skill_manifest(), export_skill_manifest())

    def test_repeated_render_is_identical(self) -> None:
        self.assertEqual(render_skill_manifest(), render_skill_manifest())

    def test_render_is_canonical_sorted_json(self) -> None:
        text = render_skill_manifest()
        expected = json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"
        self.assertEqual(text, expected)

    def test_export_returns_independent_copies(self) -> None:
        manifest = export_skill_manifest()
        manifest["tools"][0]["input_schema"]["properties"].clear()
        self.assertEqual(json.loads(render_skill_manifest()), export_skill_manifest())
        self.assertTrue(export_skill_manifest()["tools"][0]["input_schema"]["properties"])

    def test_no_host_or_volatile_values(self) -> None:
        text = render_skill_manifest()
        self.assertNotIn(str(Path.cwd()), text)
        for key in ("timestamp", "generated_at", "uuid"):
            self.assertNotIn(key, text)


class TestManifestSchema(unittest.TestCase):
    def test_top_level_fields(self) -> None:
        manifest = export_skill_manifest()
        self.assertEqual(manifest["schema_version"], SKILL_SCHEMA_VERSION)
        self.assertEqual(manifest["name"], "repo-ready")
        self.assertEqual(sorted(manifest["exit_codes"]), ["0", "1", "2"])

    def test_declares_both_tools(self) -> None:
        names = [tool["name"] for tool in export_skill_manifest()["tools"]]
        self.assertEqual(names, TOOL_NAMES)

    def test_tools_have_typed_input_schemas(self) -> None:
        for name, tool in tools_by_name().items():
            with self.subTest(tool=name):
                schema = tool["input_schema"]
                self.assertEqual(schema["type"], "object")
                self.assertFalse(schema["additionalProperties"])
                self.assertEqual(schema["properties"]["path"]["type"], "string")
                self.assertEqual(schema["properties"]["repeat"]["type"], "integer")
                self.assertEqual(schema["properties"]["repeat"]["minimum"], 2)
                for prop in schema["properties"].values():
                    self.assertIn("type", prop)

    def test_check_tool_parameters(self) -> None:
        props = tools_by_name()["repo_ready_check"]["input_schema"]["properties"]
        self.assertEqual(sorted(props), ["emit_contract", "format", "path", "repeat"])
        self.assertEqual(props["format"]["enum"], list(FORMATS))
        self.assertEqual(props["emit_contract"]["type"], "boolean")

    def test_emit_contract_tool_command(self) -> None:
        tool = tools_by_name()["repo_ready_emit_contract"]
        self.assertIn("--emit-contract", tool["command"])
        self.assertEqual(sorted(tool["input_schema"]["properties"]), ["path", "repeat"])

    def test_tools_declare_exit_codes_and_output_schema(self) -> None:
        for name, tool in tools_by_name().items():
            with self.subTest(tool=name):
                self.assertEqual(sorted(tool["exit_codes"]), ["0", "1", "2"])
                output = tool["output_schema"]
                self.assertEqual(output["type"], "object")
                self.assertEqual(
                    sorted(output["required"]),
                    sorted(output["properties"]),
                )
                self.assertIn("findings", output["properties"])
                self.assertIn("contract", output["properties"])


class TestEmitSkillCommand(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_prints_manifest(self) -> None:
        code, out, err = run_cli("emit-skill")
        self.assertEqual(code, 0)
        self.assertEqual(out, render_skill_manifest())
        self.assertEqual(err, "")

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(run_cli("emit-skill"), run_cli("emit-skill"))

    def test_check_matching_file_exits_zero(self) -> None:
        path = self.dir / "skill.json"
        path.write_text(render_skill_manifest(), encoding="utf-8")
        code, out, err = run_cli("emit-skill", "--check", str(path))
        self.assertEqual((code, out, err), (0, "", ""))

    def test_check_drift_exits_one(self) -> None:
        manifest = export_skill_manifest()
        manifest["schema_version"] = "stale"
        path = self.dir / "skill.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        code, out, err = run_cli("emit-skill", "--check", str(path))
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("out of date", err)
        self.assertIn('"stale"', err)

    def test_check_whitespace_drift_exits_one(self) -> None:
        path = self.dir / "skill.json"
        path.write_text(json.dumps(export_skill_manifest(), sort_keys=True), encoding="utf-8")
        code, _, err = run_cli("emit-skill", "--check", str(path))
        self.assertEqual(code, 1)
        self.assertIn("out of date", err)

    def test_check_missing_file_exits_two(self) -> None:
        code, out, err = run_cli("emit-skill", "--check", str(self.dir / "missing.json"))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("cannot read", err)

    def test_check_directory_exits_two(self) -> None:
        code, out, err = run_cli("emit-skill", "--check", str(self.dir))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("cannot read", err)

    def test_check_undecodable_file_exits_two(self) -> None:
        path = self.dir / "skill.json"
        path.write_bytes(b"\xff\xfe\xfa")
        code, _, err = run_cli("emit-skill", "--check", str(path))
        self.assertEqual(code, 2)
        self.assertIn("cannot read", err)

    def test_help_lists_check_option(self) -> None:
        code, out, _ = run_cli("emit-skill", "--help")
        self.assertEqual(code, 0)
        self.assertIn("--check", out)

    def test_check_requires_path(self) -> None:
        code, out, err = run_cli("emit-skill", "--check")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("usage:", err)


if __name__ == "__main__":
    unittest.main()
