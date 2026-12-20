import ast
import dataclasses
import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from repo_ready import runtime_eol_checker
from repo_ready.runtime_eol_checker import (
    DEFAULT_WARN_DAYS,
    EOL,
    NEAR_EOL,
    RUNTIMES,
    STATUSES,
    SUPPORTED,
    UNKNOWN,
    RuntimeEolFinding,
    checkRuntimeEndOfLife,
    check_runtime_end_of_life,
    lowestVersion,
    lowest_version,
)

TODAY = date(2026, 1, 1)

# End-of-life dates chosen so each declaration below has a clear status on TODAY.
SCHEDULE = {
    "python": {
        "3.8": "2024-10-07",
        "3.9": "2025-10-31",
        "3.10": "2026-10-31",
        "3.12": "2028-10-31",
        "3.13": None,
    },
    "node": {
        "16": "2023-09-11",
        "18": "2025-04-30",
        "20": "2026-04-30",
        "22": "2027-04-30",
        "24": None,
    },
}


def write_files(files: dict[str, str], schedule: dict | None = None, **kwargs) -> list[RuntimeEolFinding]:
    kwargs.setdefault("today", TODAY)
    return checkRuntimeEndOfLife(files, SCHEDULE if schedule is None else schedule, **kwargs)


def summary(findings: list[RuntimeEolFinding]) -> list[tuple]:
    """Compact ``(runtime, cycle, status, path, source)`` rows for assertions."""
    return [(f.runtime, f.cycle, f.status, f.path, f.source) for f in findings]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        self.assertEqual(
            sorted(runtime_eol_checker.__all__),
            sorted(
                [
                    "DEFAULT_WARN_DAYS",
                    "EOL",
                    "NEAR_EOL",
                    "RUNTIMES",
                    "STATUSES",
                    "SUPPORTED",
                    "UNKNOWN",
                    "RuntimeEolFinding",
                    "checkRuntimeEndOfLife",
                    "check_runtime_end_of_life",
                    "lowestVersion",
                    "lowest_version",
                ]
            ),
        )
        for name in runtime_eol_checker.__all__:
            self.assertTrue(hasattr(runtime_eol_checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(RUNTIMES, ("python", "node"))
        self.assertEqual(STATUSES, ("eol", "near_eol", "supported", "unknown"))
        self.assertEqual((EOL, NEAR_EOL, SUPPORTED, UNKNOWN), ("eol", "near_eol", "supported", "unknown"))
        self.assertEqual(DEFAULT_WARN_DAYS, 180)
        self.assertIs(check_runtime_end_of_life, checkRuntimeEndOfLife)
        self.assertIs(lowestVersion, lowest_version)

    def test_module_uses_only_the_standard_library(self) -> None:
        source = Path(runtime_eol_checker.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__"}
        self.assertTrue(imported <= allowed, imported - allowed)
        self.assertNotIn("repo_ready", imported)


class TestLowestVersion(unittest.TestCase):
    def test_plain_and_prefixed_versions(self) -> None:
        self.assertEqual(lowest_version("3.8"), "3.8")
        self.assertEqual(lowest_version("18"), "18")
        self.assertEqual(lowest_version("v18.17.0"), "18.17.0")
        self.assertEqual(lowest_version("go1.21.0"), "1.21.0")
        self.assertEqual(lowest_version("openjdk8"), "8")
        self.assertEqual(lowest_version("18.x"), "18")
        self.assertEqual(lowest_version("3.12.x"), "3.12")

    def test_ranges_resolve_to_lower_bound(self) -> None:
        self.assertEqual(lowest_version(">=3.8,<4"), "3.8")
        self.assertEqual(lowest_version("<4, >=3.9"), "3.9")
        self.assertEqual(lowest_version(">= 14 < 17"), "14")
        self.assertEqual(lowest_version(">=18 <19"), "18")
        self.assertEqual(lowest_version("^3.10"), "3.10")
        self.assertEqual(lowest_version("~3.11.1"), "3.11.1")
        self.assertEqual(lowest_version("==3.12.*"), "3.12")
        self.assertEqual(lowest_version("!=3.8.*, >=3.9"), "3.9")

    def test_compatible_release_and_exclusions(self) -> None:
        # ``~=3.11.0`` admits ``3.11.*`` and nothing older; ``!=`` names no lower bound.
        self.assertEqual(lowest_version("~=3.11.0"), "3.11")
        self.assertIsNone(lowest_version("!="))
        self.assertIsNone(lowest_version("<4"))
        self.assertIsNone(lowest_version("<=3.12"))
        self.assertIsNone(lowest_version("!=3.10"))

    def test_alternatives_take_the_minimum(self) -> None:
        self.assertEqual(lowest_version("^16 || ^14"), "14")
        self.assertEqual(lowest_version("^20 || ^18.12"), "18.12")
        self.assertEqual(lowest_version("14.x || 16.x"), "14")
        self.assertEqual(lowest_version(">=3.12 || >=3.10"), "3.10")

    def test_no_version(self) -> None:
        for spec in ("lts/*", "latest", "node", "current", "*", "", "   ", "<4", "<=3.12", "||"):
            with self.subTest(spec=spec):
                self.assertIsNone(lowest_version(spec))

    def test_plain_range_spelling_without_v_prefix(self) -> None:
        self.assertEqual(lowest_version("^18.12.0"), "18.12.0")
        self.assertEqual(lowest_version("~18.12"), "18.12")


class TestFindingDataclass(unittest.TestCase):
    def test_fields_and_dict(self) -> None:
        finding = RuntimeEolFinding(
            runtime="python",
            cycle="3.9",
            version="3.9",
            declared=">=3.9,<4",
            status=EOL,
            eol="2025-10-31",
            days_remaining=-62,
            warn_days=180,
            path="pyproject.toml",
            source="project.requires-python",
            message="past end of life",
        )
        self.assertTrue(dataclasses.is_dataclass(finding))
        self.assertTrue(finding.is_finding)
        self.assertEqual(finding.severity, "error")
        self.assertEqual(finding.to_dict()["status"], EOL)
        self.assertEqual(finding.to_dict()["path"], "pyproject.toml")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.status = NEAR_EOL  # type: ignore[misc]

    def test_near_eol_severity_and_dict_is_json_serializable(self) -> None:
        [finding] = write_files({"package.json": '{"engines": {"node": "20"}}'})
        self.assertEqual(finding.severity, "warning")
        self.assertTrue(finding.is_finding)
        json.dumps(finding.to_dict())
        self.assertEqual(
            finding.to_dict(),
            {
                "runtime": "node",
                "cycle": "20",
                "version": "20",
                "declared": "20",
                "status": NEAR_EOL,
                "eol": "2026-04-30",
                "days_remaining": 119,
                "warn_days": 180,
                "path": "package.json",
                "source": "engines.node",
                "message": finding.message,
            },
        )


class TestEmptyInputs(unittest.TestCase):
    def test_empty_mapping(self) -> None:
        self.assertEqual(write_files({}), [])

    def test_empty_schedule_reports_nothing(self) -> None:
        files = {"pyproject.toml": '[project]\nrequires-python = ">=3.8"\n'}
        self.assertEqual(write_files(files, schedule={}), [])

    def test_irrelevant_files_are_ignored(self) -> None:
        files = {
            "README.md": "# python 3.8, node 16\n",
            "src/app.py": 'REQUIRES = ">=3.8"\n',
            "requirements.txt": "python==3.8\nnode==16\n",
            "config/ci.yml": "python-version: 3.8\nnode-version: 16\n",
            "sub/.gitlab-ci.yml": "image: python:3.8\n",
            "docs/image.txt": "FROM python:3.8\n",
        }
        self.assertEqual(write_files(files), [])

    def test_unknown_runtime_in_schedule_is_ignored(self) -> None:
        files = {"pyproject.toml": '[project]\nrequires-python = ">=3.8"\n'}
        schedule = {"ruby": {"3.0": "2024-03-31"}, "python": {"3.8": "2024-10-07"}}
        self.assertEqual(
            summary(write_files(files, schedule)),
            [("python", "3.8", EOL, "pyproject.toml", "project.requires-python")],
        )


class TestPyproject(unittest.TestCase):
    def test_requires_python_range(self) -> None:
        [finding] = write_files({"pyproject.toml": '[project]\nname = "demo"\nrequires-python = ">=3.9,<4"\n'})
        self.assertEqual(
            (finding.runtime, finding.cycle, finding.version, finding.declared, finding.status),
            ("python", "3.9", "3.9", ">=3.9,<4", EOL),
        )
        self.assertEqual((finding.eol, finding.days_remaining), ("2025-10-31", -62))
        self.assertEqual(
            finding.message,
            "Python 3.9 reached end of life on 2025-10-31 (already passed; declared '>=3.9,<4')",
        )

    def test_poetry_python_dependency(self) -> None:
        files = {
            "pyproject.toml": '[tool.poetry.dependencies]\npython = "^3.8"\nrequests = "^2.0"\n',
        }
        self.assertEqual(
            summary(write_files(files)),
            [("python", "3.8", EOL, "pyproject.toml", "tool.poetry.dependencies.python")],
        )

    def test_poetry_table_form_and_upper_bound_only(self) -> None:
        files = {
            "pyproject.toml": '[tool.poetry.dependencies]\npython = {version = "~3.9", optional = true}\n',
        }
        self.assertEqual(len(write_files(files)), 1)
        # An upper bound alone does not name a supported runtime cycle.
        files = {"pyproject.toml": '[project]\nrequires-python = "<4"\n'}
        self.assertEqual(write_files(files), [])

    def test_invalid_or_incomplete_toml_is_skipped(self) -> None:
        for text in ("[project\n", "[project]\nname = 'demo'\n", "[project]\nrequires-python = 38\n"):
            with self.subTest(text=text):
                self.assertEqual(write_files({"pyproject.toml": text}), [])


class TestPackageJson(unittest.TestCase):
    def test_engines_node_range(self) -> None:
        files = {"package.json": json.dumps({"engines": {"node": ">=18"}, "dependencies": {"node": "16"}})}
        [finding] = write_files(files)
        self.assertEqual(
            summary([finding]),
            [("node", "18", EOL, "package.json", "engines.node"),],
        )
        self.assertEqual(finding.declared, ">=18")

    def test_other_engine_fields_are_ignored(self) -> None:
        files = {"package.json": json.dumps({"engines": {"pnpm": ">=7", "npm": ">=8", "node": ">=22"}})}
        self.assertEqual(write_files(files), [])

    def test_unresolvable_and_malformed_package_json(self) -> None:
        for text in ("{not json", "[]", json.dumps({"engines": "node 18"}), json.dumps({"engines": {"node": 18}})):
            with self.subTest(text=text):
                self.assertEqual(write_files({"package.json": text}), [])
        files = {"package.json": json.dumps({"engines": {"node": "lts/*"}})}
        self.assertEqual(write_files(files), [])


class TestVersionFiles(unittest.TestCase):
    def test_python_version_and_nvmrc(self) -> None:
        files = {
            ".python-version": "# pinned\n3.9\n\n3.12 # supported\n",
            ".nvmrc": "18\n",
        }
        self.assertEqual(
            summary(write_files(files)),
            [
                ("python", "3.9", EOL, ".python-version", "2"),
                ("node", "18", EOL, ".nvmrc", "1"),
            ],
        )

    def test_nvmrc_lts_placeholder_is_skipped(self) -> None:
        self.assertEqual(write_files({".nvmrc": "lts/*\n"}), [])
        # Blank lines and comments do not shift physical line numbers.
        [finding] = write_files({".nvmrc": "\n# legacy\n18\n"})
        self.assertEqual(finding.source, "3")


class TestDockerfiles(unittest.TestCase):
    def test_from_images(self) -> None:
        dockerfile = (
            "ARG BASE=python:3.8\n"
            "FROM --platform=linux/amd64 python:3.9-slim AS build\n"
            "FROM docker.io/library/node:18-alpine@sha256:abc123\n"
            "FROM build AS final\n"
            "FROM ${BASE}\n"
            "FROM python:latest\n"
            "FROM node:lts-alpine\n"
            "FROM node:22\n"
            "from localhost:5000/python:3.8-bookworm\n"
        )
        self.assertEqual(
            summary(write_files({"Dockerfile": dockerfile})),
            [
                ("python", "3.8", EOL, "Dockerfile", "9"),
                ("python", "3.9", EOL, "Dockerfile", "2"),
                ("node", "18", EOL, "Dockerfile", "3"),
            ],
        )

    def test_variant_prefixed_tags(self) -> None:
        files = {"Dockerfile": "FROM python:alpine3.9\nFROM node:bookworm-slim-18\n"}
        self.assertEqual(
            summary(write_files(files)),
            [
                ("python", "3.9", EOL, "Dockerfile", "1"),
                ("node", "18", EOL, "Dockerfile", "2"),
            ],
        )

    def test_dockerfile_name_variants(self) -> None:
        files = {
            "Dockerfile.jvm": "FROM eclipse-temurin:11-jre\n",
            "Dockerfile.dev": "FROM python:3.8\n",
            "api.Dockerfile": "FROM node:16.20\n",
            "docs/Dockerfile": "FROM python:3.9\n",
        }
        self.assertEqual(
            summary(write_files(files)),
            [
                ("python", "3.8", EOL, "Dockerfile.dev", "1"),
                ("python", "3.9", EOL, "docs/Dockerfile", "1"),
                ("node", "16", EOL, "api.Dockerfile", "1"),
            ],
        )

    def test_untemplated_tags_and_other_images_are_skipped(self) -> None:
        files = {
            "Dockerfile": (
                "FROM golang:1.20\nFROM openjdk:8\nFROM python\nFROM node\n"
                "FROM python:3.8-${{ env.FLAVOR }}\nFROM node:${NODE}\n"
            )
        }
        self.assertEqual(write_files(files), [])


class TestCiConfigs(unittest.TestCase):
    WORKFLOW = """\
name: ci
on: push
jobs:
  test:
    runs-on: ubuntu-latest
    container: node:18  # legacy
    strategy:
      matrix:
        python-version: ["3.8", '3.12']
        node-version:
          - 16
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - uses: actions/setup-node@v4
        with:
          node-version: '20'
  other:
    container: python:3.9
    steps:
      - uses: actions/setup-node@v4
        with:
          node-version: lts/*
"""

    def test_github_workflow(self) -> None:
        rel = ".github/workflows/ci.yml"
        self.assertEqual(
            summary(write_files({rel: self.WORKFLOW})),
            [
                ("python", "3.8", EOL, rel, "9"),
                ("python", "3.9", EOL, rel, "20"),
                ("node", "16", EOL, rel, "11"),
                ("node", "18", EOL, rel, "6"),
                ("node", "20", NEAR_EOL, rel, "18"),
            ],
        )

    def test_flow_list_keeps_every_entry(self) -> None:
        files = {".github/workflows/ci.yaml": 'python-version: ["3.8", "3.12"]\n'}
        self.assertEqual(
            summary(write_files(files)),
            [("python", "3.8", EOL, ".github/workflows/ci.yaml", "1")],
        )

    def test_nested_workflows_are_not_read(self) -> None:
        files = {".github/workflows/sub/ci.yml": "python-version: 3.8\n"}
        self.assertEqual(write_files(files), [])

    def test_gitlab_circleci_and_travis(self) -> None:
        files = {
            ".gitlab-ci.yml": "image: python:3.8\ntest:\n  image: 'node:18'\n",
            ".circleci/config.yml": "jobs:\n  build:\n    docker:\n      - image: cimg/node:16.20\n",
            ".travis.yml": "language: python\npython:\n  - \"3.8\"\n  - \"3.12\"\nnode_js: 18\n",
        }
        self.assertEqual(
            summary(write_files(files)),
            [
                ("python", "3.8", EOL, ".gitlab-ci.yml", "1"),
                ("python", "3.8", EOL, ".travis.yml", "3"),
                ("node", "16", EOL, ".circleci/config.yml", "4"),
                ("node", "18", EOL, ".gitlab-ci.yml", "3"),
                ("node", "18", EOL, ".travis.yml", "5"),
            ],
        )

    def test_travis_keys_are_not_read_from_workflows(self) -> None:
        files = {".github/workflows/ci.yml": "env:\n  python: 3.8\n  node_js: 18\n"}
        self.assertEqual(write_files(files), [])

    def test_comments_are_ignored(self) -> None:
        files = {
            ".github/workflows/ci.yml": "# python-version: 3.8\nx: 1 # node-version: 18\n"
        }
        self.assertEqual(write_files(files), [])

    def test_quoted_hash_inside_value_is_not_a_comment(self) -> None:
        files = {".github/workflows/ci.yml": "python-version: '3.8' # pinned\n"}
        self.assertEqual(len(write_files(files)), 1)
        # A ``#`` inside quotes is part of the value, so it survives comment
        # stripping as the declared text.
        files = {".github/workflows/ci.yml": 'python-version: "3.8 # not a comment"\n'}
        [finding] = write_files(files)
        self.assertEqual(finding.declared, "3.8 # not a comment")


class TestScheduleForms(unittest.TestCase):
    def test_runtime_names_are_case_insensitive(self) -> None:
        files = {
            "pyproject.toml": '[project]\nrequires-python = ">=3.8"\n',
            "package.json": '{"engines": {"node": "16"}}',
        }
        for schedule in (
            {"Python": {"3.8": "2024-10-07"}, "NODE": {"16": "2023-09-11"}},
            {"python": {"3.8": "2024-10-07"}, "nodejs": {"16": "2023-09-11"}},
            {"python": {"3.8": "2024-10-07"}, "node.js": {"16": "2023-09-11"}},
        ):
            with self.subTest(schedule=schedule):
                self.assertEqual(len(write_files(files, schedule)), 2)

    def test_date_and_mapping_shapes(self) -> None:
        files = {"Dockerfile": "FROM python:3.8\nFROM node:18\n"}
        schedule = {
            "python": {"3.8": {"eol": date(2024, 10, 7)}},
            "node": {"18": {"end_of_life": datetime(2025, 4, 30, 12, 0)}},
        }
        self.assertEqual(len(write_files(files, schedule)), 2)
        for key in ("eol", "end_of_life", "eol_date", "date", "end", "end_date", "until"):
            with self.subTest(key=key):
                findings = write_files(files, {"python": {"3.8": {key: "2024-10-07"}}})
                self.assertEqual(summary(findings), [("python", "3.8", EOL, "Dockerfile", "1")])

    def test_cycle_key_spellings(self) -> None:
        files = {"pyproject.toml": '[project]\nrequires-python = ">=3.8"\n'}
        for cycles in ({"3.8": "2024-10-07"}, {"v3.8": "2024-10-07"}, {3.8: "2024-10-07"}):
            with self.subTest(cycles=cycles):
                self.assertEqual(len(write_files(files, {"python": cycles})), 1)
        files = {"package.json": '{"engines": {"node": "16"}}'}
        for cycles in ({"16": "2023-09-11"}, {16: "2023-09-11"}, {"v16": "2023-09-11"}, {"16.x": "2023-09-11"}):
            with self.subTest(cycles=cycles):
                self.assertEqual(len(write_files(files, {"node": cycles})), 1)

    def test_list_of_cycle_records(self) -> None:
        files = {"Dockerfile": "FROM python:3.8\nFROM node:18\n"}
        schedule = {
            "python": [{"cycle": "3.8", "eol": "2024-10-07"}],
            "node": [{"version": "18", "eol_date": "2025-04-30"}],
        }
        self.assertEqual(len(write_files(files, schedule)), 2)

    def test_unlisted_runtime_and_cycle_are_not_reported(self) -> None:
        files = {"Dockerfile": "FROM python:3.8\nFROM node:18\n"}
        self.assertEqual(write_files(files, {"python": {"3.8": "2024-10-07"}}), [
            f for f in write_files(files, {"python": {"3.8": "2024-10-07"}}) if f.runtime == "python"
        ])
        self.assertEqual(write_files(files, {"python": {"3.12": "2028-10-31"}, "node": {"22": "2027-04-30"}}), [])

    def test_no_announced_eol_is_supported(self) -> None:
        files = {"Dockerfile": "FROM python:3.13\nFROM node:24\n"}
        schedule = {"python": {"3.13": None}, "node": {"24": None}}
        self.assertEqual(write_files(files, schedule), [])
        schedule = {"python": {"3.13": ""}, "node": {"24": {"eol": None}}}
        self.assertEqual(write_files(files, schedule), [])

    def test_runtime_specific_warn_days_override(self) -> None:
        schedule = {"python": {"3.12": {"eol": "2028-10-31", "warn_days": 1200}}}
        files = {"pyproject.toml": '[project]\nrequires-python = ">=3.12"\n'}
        [finding] = write_files(files, schedule)
        self.assertEqual((finding.status, finding.warn_days, finding.days_remaining), (NEAR_EOL, 1200, 1034))
        schedule = {"python": {"3.12": {"eol": "2028-10-31", "warn_days": 10}}}
        self.assertEqual(write_files(files, schedule, warn_days=5000), [])


class TestThresholds(unittest.TestCase):
    files = {"pyproject.toml": '[project]\nrequires-python = ">=3.10"\n'}  # EOL 2026-10-31

    def test_eol_date_itself_counts_as_eol(self) -> None:
        [finding] = checkRuntimeEndOfLife(self.files, SCHEDULE, today=date(2026, 10, 31))
        self.assertEqual((finding.status, finding.days_remaining), (EOL, 0))
        self.assertIn("reached end of life on 2026-10-31 (today", finding.message)

    def test_near_eol_boundary(self) -> None:
        # 180 days before 2026-10-31 is 2026-05-04; exactly ``warn_days`` is supported.
        boundary = date(2026, 5, 4)
        self.assertEqual(checkRuntimeEndOfLife(self.files, SCHEDULE, today=boundary), [])
        [finding] = checkRuntimeEndOfLife(self.files, SCHEDULE, today=date(2026, 5, 5))
        self.assertEqual((finding.status, finding.days_remaining), (NEAR_EOL, 179))
        self.assertIn("in 179 days", finding.message)

    def test_warn_days_argument(self) -> None:
        [finding] = write_files(self.files, warn_days=400)
        self.assertEqual((finding.status, finding.warn_days, finding.days_remaining), (NEAR_EOL, 400, 303))
        self.assertEqual(write_files(self.files, warn_days=0), [])
        self.assertEqual(write_files(self.files, warn_days=303), [])
        self.assertEqual(len(write_files(self.files, warn_days=304)), 1)

    def test_supported_cycle_is_not_reported(self) -> None:
        files = {"pyproject.toml": '[project]\nrequires-python = ">=3.12"\n'}
        self.assertEqual(write_files(files), [])

    def test_today_accepts_iso_string_and_datetime(self) -> None:
        as_string = checkRuntimeEndOfLife(self.files, SCHEDULE, today="2026-10-31")
        as_date = checkRuntimeEndOfLife(self.files, SCHEDULE, today=date(2026, 10, 31))
        as_datetime = checkRuntimeEndOfLife(self.files, SCHEDULE, today=datetime(2026, 10, 31, 23, 59, 59))
        self.assertEqual(as_string, as_date)
        self.assertEqual(as_datetime, as_date)

    def test_today_defaults_to_the_current_date(self) -> None:
        # A cycle whose end of life is decades away is never flagged with any today.
        schedule = {"python": {"3.10": "2999-01-01"}}
        self.assertEqual(checkRuntimeEndOfLife(self.files, schedule), [])
        schedule = {"python": {"3.10": "1900-01-01"}}
        self.assertEqual(len(checkRuntimeEndOfLife(self.files, schedule)), 1)


class TestNodeMinorCycles(unittest.TestCase):
    def test_minor_only_version_uses_its_listed_cycle(self) -> None:
        files = {"package.json": json.dumps({"engines": {"node": "^20.10"}})}
        [finding] = write_files(
            files, {"node": {"20.10": "2025-10-01", "20.19": "2026-04-30"}}
        )
        self.assertEqual((finding.cycle, finding.version, finding.status), ("20.10", "20.10", EOL))
        self.assertEqual(write_files(files, {"node": {"20.19": "2026-04-30"}}), [])

    def test_narrower_cycle_is_used_when_listed(self) -> None:
        files = {"package.json": json.dumps({"engines": {"node": ">=18.17"}})}
        [finding] = write_files(files, {"node": {"18.17": "2026-02-01", "18.20": "2027-01-01"}})
        self.assertEqual((finding.cycle, finding.version, finding.status), ("18.17", "18.17", NEAR_EOL))
        # Without a narrower entry the major cycle applies.
        [finding] = write_files(files, {"node": {"18": "2025-04-30"}})
        self.assertEqual((finding.cycle, finding.version, finding.status), ("18", "18.17", EOL))

    def test_major_cycle_is_used_by_default(self) -> None:
        files = {"Dockerfile": "FROM node:18.17.0\n"}
        [finding] = write_files(files)
        self.assertEqual((finding.cycle, finding.version), ("18", "18.17.0"))
        self.assertEqual(finding.status, EOL)


class TestDeclarationParsing(unittest.TestCase):
    def test_templated_and_hosted_values(self) -> None:
        files = {
            "Dockerfile": "FROM node:${NODE_VERSION}\nFROM python:${{ matrix.python }}\n",
            ".github/workflows/ci.yml": "node-version: ${{ matrix.node }}\npython-version: $PY\n",
            "package.json": json.dumps({"engines": {"node": "$NODE"}}),
        }
        self.assertEqual(write_files(files), [])

    def test_whitespace_and_range_forms_are_normalised(self) -> None:
        files = {".github/workflows/ci.yml": "python-version: '3.8 - 3.12'\n"}
        [finding] = write_files(files)
        self.assertEqual(finding.version, "3.8")
        self.assertEqual(finding.declared, "3.8 - 3.12")
        # A declaration that is only a template names nothing.
        files = {".github/workflows/ci.yml": "node-version: ${{ matrix.node }}\n"}
        self.assertEqual(write_files(files), [])

    def test_yml_and_yaml_workflows_are_read(self) -> None:
        files = {
            ".github/workflows/a.yml": "python-version: 3.8\n",
            ".github/workflows/b.yaml": "node-version: 16\n",
        }
        self.assertEqual(
            summary(write_files(files)),
            [
                ("python", "3.8", EOL, ".github/workflows/a.yml", "1"),
                ("node", "16", EOL, ".github/workflows/b.yaml", "1"),
            ],
        )

    def test_paths_are_normalised(self) -> None:
        files = {
            "./Dockerfile": "FROM python:3.8\n",
            "web\\Dockerfile": "FROM node:16\n",
        }
        self.assertEqual(
            summary(write_files(files)),
            [("python", "3.8", EOL, "Dockerfile", "1"), ("node", "16", EOL, "web/Dockerfile", "1")],
        )

    def test_wildcard_declaration_is_skipped(self) -> None:
        for files in (
            {"pyproject.toml": '[project]\nrequires-python = "3.x"\n'},
            {"pyproject.toml": '[project]\nrequires-python = ">=3.x"\n'},
            {"package.json": json.dumps({"engines": {"node": "16.x"}})},
        ):
            with self.subTest(files=files):
                if "node" in files.get("package.json", ""):
                    # ``16.x`` names major 16 and is reported.
                    self.assertEqual(len(write_files(files)), 1)
                else:
                    self.assertEqual(write_files(files), [])


class TestFileSources(unittest.TestCase):
    def test_bytes_and_lines_sources(self) -> None:
        files = {
            "Dockerfile": "FROM node:16\n",
            "extra/package.json": ['{"engines": {', '"node": "18"}}'],
            "web/Dockerfile": "FROM python:3.8\n".encode("utf-8"),
        }
        self.assertEqual(
            summary(write_files(files)),
            [
                ("python", "3.8", EOL, "web/Dockerfile", "1"),
                ("node", "16", EOL, "Dockerfile", "1"),
                ("node", "18", EOL, "extra/package.json", "engines.node"),
            ],
        )

    def test_none_source_reads_the_file_at_the_key(self) -> None:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            self.addCleanup(os.chdir, cwd)
            target = Path("on_disk/Dockerfile")
            target.parent.mkdir(parents=True)
            target.write_text("FROM python:3.8\n", encoding="utf-8")
            self.assertEqual(
                summary(checkRuntimeEndOfLife({"on_disk/Dockerfile": None}, SCHEDULE, today=TODAY)),
                [("python", "3.8", EOL, "on_disk/Dockerfile", "1")],
            )
            self.assertEqual(checkRuntimeEndOfLife({"missing/Dockerfile": None}, SCHEDULE, today=TODAY), [])

    def test_undecodable_bytes_are_replaced_not_raised(self) -> None:
        self.assertEqual(write_files({"Dockerfile": b"FROM python:3.8\n\xff\n"})[0].cycle, "3.8")

    def test_directory_input_matches_mapping_input(self) -> None:
        repo = {
            "pyproject.toml": '[project]\nrequires-python = ">=3.9"\n',
            "package.json": '{"engines": {"node": ">=18"}}',
            "services/api/Dockerfile": "FROM python:3.8\n",
            "notes.txt": "node 16\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in repo.items():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
            from_dir = checkRuntimeEndOfLife(root, SCHEDULE, today=TODAY)
            from_str = checkRuntimeEndOfLife(str(root), SCHEDULE, today=TODAY)
            from_map = write_files(repo)
        self.assertEqual(from_dir, from_map)
        self.assertEqual(from_str, from_map)

    def test_directory_without_relevant_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "README.md").write_text("python 3.8\n", encoding="utf-8")
            self.assertEqual(checkRuntimeEndOfLife(tmp, SCHEDULE, today=TODAY), [])


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_findings_are_sorted_and_deduplicated(self) -> None:
        files = {
            "z/Dockerfile": "FROM node:18\nFROM python:3.9\n",
            "package.json": '{"engines": {"node": "20"}}',
            "Dockerfile": "FROM python:3.8\nFROM node:16\nFROM python:3.9\n",
            "pyproject.toml": '[project]\nrequires-python = ">=3.9,<4"\n',
        }
        findings = write_files(files)
        self.assertEqual(
            summary(findings),
            [
                ("python", "3.8", EOL, "Dockerfile", "1"),
                ("python", "3.9", EOL, "Dockerfile", "3"),
                ("python", "3.9", EOL, "pyproject.toml", "project.requires-python"),
                ("python", "3.9", EOL, "z/Dockerfile", "2"),
                ("node", "16", EOL, "Dockerfile", "2"),
                ("node", "18", EOL, "z/Dockerfile", "1"),
                ("node", "20", NEAR_EOL, "package.json", "engines.node"),
            ],
        )

    def test_output_does_not_depend_on_input_order(self) -> None:
        files = {
            "b/Dockerfile": "FROM node:18\n",
            "a/Dockerfile": "FROM node:18\n",
            "pyproject.toml": '[project]\nrequires-python = ">=3.9"\n',
        }
        reversed_files = dict(reversed(list(files.items())))
        self.assertEqual(write_files(files), write_files(reversed_files))

    def test_duplicate_declarations_in_one_file(self) -> None:
        files = {".github/workflows/ci.yml": "python-version: ['3.9', '3.9', '3.12']\n"}
        self.assertEqual(len(write_files(files)), 1)
        files = {"Dockerfile": "FROM python:3.9\nFROM python:3.9-slim\n"}
        self.assertEqual(len(write_files(files)), 2)

    def test_repeated_calls_are_equal(self) -> None:
        files = {"Dockerfile": "FROM node:20\nFROM python:3.9\n"}
        self.assertEqual(write_files(files), write_files(files))


class TestErrors(unittest.TestCase):
    def test_schedule_must_be_a_mapping(self) -> None:
        for schedule in (None, [], "python", 5):
            with self.subTest(schedule=schedule):
                with self.assertRaises(TypeError):
                    checkRuntimeEndOfLife({}, schedule, today=TODAY)

    def test_files_must_be_mapping_or_directory_path(self) -> None:
        for files in (None, [], 5, b"x"):
            with self.subTest(files=files):
                with self.assertRaises(TypeError):
                    checkRuntimeEndOfLife(files, SCHEDULE, today=TODAY)

    def test_bad_file_keys_and_content(self) -> None:
        with self.assertRaises(TypeError):
            checkRuntimeEndOfLife({1: "FROM python:3.8\n"}, SCHEDULE, today=TODAY)
        for content in (5, {"text": "x"}, object()):
            with self.subTest(content=content):
                with self.assertRaises(TypeError):
                    checkRuntimeEndOfLife({"Dockerfile": content}, SCHEDULE, today=TODAY)
        with self.assertRaises(TypeError):
            checkRuntimeEndOfLife({"Dockerfile": ["FROM python:3.8\n", 5]}, SCHEDULE, today=TODAY)

    def test_bad_schedule_dates_and_entries(self) -> None:
        bad_schedules = [
            {"python": {"3.8": [2024, 10, 7]}},
            {"python": "2024-10-07"},
            {"python": {"3.8": "not-a-date"}},
            {"python": {"3.8": "2024-13-01"}},
            {"python": {"3.8": 20241007}},
            {"python": {"3.8": {"version": "3.9"}}},
            {"python": {"3.8": True}},
            {"python": {"3.8": {"eol": "2024-10-07", "warn_days": -1}}},
            {"python": {"3.8": {"eol": "2024-10-07", "warn_days": "180"}}},
            {"python": {"3.8": {"eol": "2024-10-07", "warn_days": True}}},
            {"python": {True: "2024-10-07"}},
            {"python": {"3.x.y": "2024-10-07"}},
            {"python": {"3.8.1.2": "2024-10-07"}},
            {"python": [-1]},
            {"python": ["3.8"]},
            {5: {"3.8": "2024-10-07"}},
        ]
        for schedule in bad_schedules:
            with self.subTest(schedule=schedule):
                with self.assertRaises(ValueError):
                    checkRuntimeEndOfLife({}, schedule, today=TODAY)

    def test_bad_today_and_warn_days(self) -> None:
        for today in ("not-a-date", "2026-02-30", 5, []):
            with self.subTest(today=today):
                with self.assertRaises(ValueError):
                    checkRuntimeEndOfLife({}, SCHEDULE, today=today)
        for warn_days in (-1, True, "180", 1.5, None):
            with self.subTest(warn_days=warn_days):
                with self.assertRaises(ValueError):
                    checkRuntimeEndOfLife({}, SCHEDULE, today=TODAY, warn_days=warn_days)


if __name__ == "__main__":
    unittest.main()
