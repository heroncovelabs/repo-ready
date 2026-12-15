"""Agent-native skill manifest describing repo-ready as JSON-Schema tools.

The manifest is built from constants only: no timestamps, random IDs, host
paths, or environment values, so rendering it is byte-for-byte deterministic.
"""

from __future__ import annotations

import json
from typing import Any

from . import __version__
from .models import SCHEMA_VERSION, SEVERITIES
from .report import EXIT_ERROR, EXIT_FINDINGS, EXIT_OK, FORMATS

SKILL_SCHEMA_VERSION = "0.1"

_PATH_PARAMETER = {
    "type": "string",
    "description": "Repository root to check, relative to the working directory.",
    "default": ".",
}
_REPEAT_PARAMETER = {
    "type": "integer",
    "minimum": 2,
    "description": "Run the single discovered test command N times to detect flakiness.",
}
_STRING_LIST = {"type": "array", "items": {"type": "string"}}

_FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "severity": {"type": "string", "enum": list(SEVERITIES)},
        "message": {"type": "string"},
        "evidence": _STRING_LIST,
    },
    "required": ["evidence", "id", "message", "severity"],
    "additionalProperties": False,
}
_REPEAT_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "command": {"type": "string"},
        "runs": {"type": "integer", "minimum": 2},
        "passed": {"type": "integer", "minimum": 0},
        "failed": {"type": "integer", "minimum": 0},
    },
    "required": ["command", "failed", "passed", "runs"],
    "additionalProperties": False,
}
_CONTRACT_SCHEMA = {
    "type": ["object", "null"],
    "additionalProperties": {"type": "string"},
}
_REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "status": {"type": "string", "enum": list(SEVERITIES)},
        "projects": _STRING_LIST,
        "test_commands": _STRING_LIST,
        "findings": {"type": "array", "items": _FINDING_SCHEMA},
        "repeat": _REPEAT_SCHEMA,
        "contract": _CONTRACT_SCHEMA,
    },
    "required": [
        "contract",
        "findings",
        "projects",
        "repeat",
        "schema_version",
        "status",
        "test_commands",
    ],
    "additionalProperties": False,
}

_EXIT_CODES = {
    str(EXIT_OK): "PASS or SKIP: no warnings or failures",
    str(EXIT_FINDINGS): "WARN or FAIL: at least one finding needs attention",
    str(EXIT_ERROR): "usage, path, or runtime error; no report is produced",
}


def _tool(
    name: str,
    description: str,
    argv: list[str],
    properties: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "command": argv,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": [],
            "additionalProperties": False,
        },
        "output_schema": _REPORT_SCHEMA,
        "exit_codes": _EXIT_CODES,
    }


def export_skill_manifest() -> dict[str, Any]:
    """Return the skill manifest as a fresh, JSON-serializable dict."""
    tools = [
        _tool(
            "repo_ready_check",
            "Statically check a repository for test reproducibility and task readiness.",
            ["repo-ready", "check", "--format", "json"],
            {
                "path": _PATH_PARAMETER,
                "format": {
                    "type": "string",
                    "enum": list(FORMATS),
                    "default": "json",
                    "description": "Report format; only json matches output_schema.",
                },
                "repeat": _REPEAT_PARAMETER,
                "emit_contract": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include a bounded verification contract in the report.",
                },
            },
        ),
        _tool(
            "repo_ready_emit_contract",
            "Check a repository and emit a bounded verification contract.",
            ["repo-ready", "check", "--emit-contract", "--format", "json"],
            {"path": _PATH_PARAMETER, "repeat": _REPEAT_PARAMETER},
        ),
    ]
    manifest = {
        "schema_version": SKILL_SCHEMA_VERSION,
        "name": "repo-ready",
        "version": __version__,
        "description": "Local-first check of test reproducibility and task readiness.",
        "exit_codes": _EXIT_CODES,
        "tools": tools,
    }
    # Round-trip so callers never share or mutate the module-level schema constants.
    return json.loads(json.dumps(manifest))


def render_skill_manifest() -> str:
    """Render the manifest as canonical JSON: sorted keys, 2-space indent, trailing newline."""
    return json.dumps(export_skill_manifest(), indent=2, sort_keys=True) + "\n"
