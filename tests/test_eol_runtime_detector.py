import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from repo_ready.eol_runtime_detector import (
    EOL_DATES,
    classify,
    detect_eol_runtimes,
    lowest_version,
)

TODAY = date(2026, 12, 19)


def write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def by_source(result: dict) -> dict:
    """Map ``source`` to ``(subject, cycle, status)`` for compact assertions."""
    return {f["source"]: (f["subject"], f["cycle"], f["status"]) for f in result["findings"]}


class TestLowestVersion(unittest.TestCase):
    def test_plain_and_prefixed_versions(self) -> None:
        self.assertEqual(lowest_version("3.8"), "3.8")
        self.assertEqual(lowest_version("v18.17.0"), "18.17.0")
        self.assertEqual(lowest_version("go1.21.0"), "1.21.0")
        self.assertEqual(lowest_version("openjdk8"), "8")
        self.assertEqual(lowest_version("14.x"), "14")

    def test_ranges_resolve_to_lower_bound(self) -> None:
        self.assertEqual(lowest_version(">=3.8,<4"), "3.8")
        self.assertEqual(lowest_version("<4, >=3.9"), "3.9")
        self.assertEqual(lowest_version(">= 14 < 17"), "14")
        self.assertEqual(lowest_version("^3.10"), "3.10")
        self.assertEqual(lowest_version("~=3.11"), "3.11")

    def test_alternatives_take_the_minimum(self) -> None:
        self.assertEqual(lowest_version("^16 || ^14"), "14")
        self.assertEqual(lowest_version("^20 || ^18.12"), "18.12")

    def test_no_version(self) -> None:
        self.assertIsNone(lowest_version("lts/*"))
        self.assertIsNone(lowest_version("latest"))
        self.assertIsNone(lowest_version("<4"))
        self.assertIsNone(lowest_version(""))


class TestClassify(unittest.TestCase):
    def test_eol_near_eol_and_supported(self) -> None:
        self.assertEqual(classify("python", "3.8", TODAY)["status"], "eol")
        self.assertEqual(classify("python", "3.11", TODAY)["status"], "supported")
        self.assertEqual(classify("node", "20", TODAY)["status"], "eol")
        self.assertEqual(classify("go", "1.26", TODAY)["status"], "near_eol")
        self.assertEqual(classify("java", "17", TODAY)["status"], "supported")

    def test_result_shape(self) -> None:
        self.assertEqual(
            classify("python", ">=3.9,<4", TODAY),
            {
                "subject": "python",
                "version": "3.9",
                "cycle": "3.9",
                "eol": "2025-10-31",
                "status": "eol",
            },
        )

    def test_eol_date_itself_counts_as_eol(self) -> None:
        self.assertEqual(classify("python", "3.10", date(2026, 10, 31))["status"], "eol")
        self.assertEqual(classify("python", "3.10", date(2026, 10, 30))["status"], "near_eol")

    def test_warn_days_controls_near_eol(self) -> None:
        self.assertEqual(classify("go", "1.26", TODAY, warn_days=0)["status"], "supported")
        self.assertEqual(classify("python", "3.11", TODAY, warn_days=300)["status"], "supported")
        self.assertEqual(classify("python", "3.11", TODAY, warn_days=400)["status"], "near_eol")

    def test_cycle_granularity(self) -> None:
        self.assertEqual(classify("python", "3.8.18", TODAY)["cycle"], "3.8")
        self.assertEqual(classify("node", "18.17.0", TODAY)["cycle"], "18")
        self.assertEqual(classify("go", "1.20.5", TODAY)["cycle"], "1.20")
        self.assertEqual(classify("django", "4.2.11", TODAY)["cycle"], "4.2")

    def test_java_legacy_numbering(self) -> None:
        self.assertEqual(classify("java", "1.8", TODAY)["cycle"], "8")
        self.assertEqual(classify("java", "11.0.2", TODAY)["cycle"], "11")

    def test_untracked_old_cycle_is_unsupported(self) -> None:
        result = classify("python", "3.5", TODAY)
        self.assertEqual((result["status"], result["eol"]), ("unsupported", None))
        self.assertEqual(classify("node", "11", TODAY)["status"], "unsupported")
        self.assertEqual(classify("java", "6", TODAY)["status"], "unsupported")

    def test_newer_than_tracked_is_unknown(self) -> None:
        self.assertEqual(classify("python", "3.99", TODAY)["status"], "unknown")
        self.assertEqual(classify("node", "99", TODAY)["status"], "unknown")

    def test_no_announced_eol_is_supported(self) -> None:
        result = classify("vue", "^3.4.0", TODAY)
        self.assertEqual((result["status"], result["eol"]), ("supported", None))

    def test_unresolvable(self) -> None:
        self.assertIsNone(classify("python", "3.x", TODAY))
        self.assertIsNone(classify("go", "1", TODAY))
        self.assertIsNone(classify("node", "lts/*", TODAY))

    def test_eol_table_dates_are_iso(self) -> None:
        for cycles in EOL_DATES.values():
            for eol in cycles.values():
                if eol is not None:
                    date.fromisoformat(eol)


class DetectorTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def detect(self, **kwargs) -> dict:
        return detect_eol_runtimes(self.root, today=TODAY, **kwargs)


class TestEmptyRepo(DetectorTestCase):
    def test_nothing_to_report(self) -> None:
        result = self.detect()
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["warnings"], [])
        self.assertTrue(result["ok"])
        self.assertEqual(result["today"], "2026-12-19")
        self.assertEqual(set(result["summary"].values()), {0})


class TestPyproject(DetectorTestCase):
    def test_requires_python_and_frameworks(self) -> None:
        write(
            self.root,
            "pyproject.toml",
            '[project]\nname = "demo"\nrequires-python = ">=3.8"\n'
            'dependencies = ["Django[argon2]>=3.2,<4; python_version >= \'3.8\'", "requests>=2"]\n'
            '[project.optional-dependencies]\nweb = ["django==5.2.1"]\n',
        )
        self.assertEqual(
            by_source(self.detect()),
            {
                "pyproject.toml:project.requires-python": ("python", "3.8", "eol"),
                "pyproject.toml:project.dependencies": ("django", "3.2", "eol"),
                "pyproject.toml:project.optional-dependencies.web": (
                    "django",
                    "5.2",
                    "supported",
                ),
            },
        )

    def test_unpinned_framework_is_ignored(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "demo"\ndependencies = ["django"]\n')
        result = self.detect()
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["warnings"], [])

    def test_poetry_dependencies(self) -> None:
        write(
            self.root,
            "pyproject.toml",
            '[tool.poetry.dependencies]\npython = "^3.7"\n'
            'Django = {version = "~4.1", extras = ["bcrypt"]}\nflask = "^2.0"\n',
        )
        self.assertEqual(
            by_source(self.detect()),
            {
                "pyproject.toml:tool.poetry.dependencies.Django": ("django", "4.1", "eol"),
                "pyproject.toml:tool.poetry.dependencies.python": ("python", "3.7", "eol"),
            },
        )

    def test_invalid_toml_warns(self) -> None:
        write(self.root, "pyproject.toml", "[project\n")
        result = self.detect()
        self.assertEqual(result["warnings"], ["pyproject.toml could not be parsed"])
        self.assertTrue(result["ok"])


class TestPackageJson(DetectorTestCase):
    def test_engines_and_frameworks(self) -> None:
        manifest = {
            "engines": {"node": ">=14 <19"},
            "dependencies": {"vue": "^2.6.14", "lodash": "^4.17.21"},
            "devDependencies": {"@angular/core": "~21.0.0"},
        }
        write(self.root, "package.json", json.dumps(manifest))
        result = self.detect()
        self.assertEqual(
            by_source(result),
            {
                "package.json:engines.node": ("node", "14", "eol"),
                "package.json:dependencies.vue": ("vue", "2", "eol"),
                "package.json:devDependencies.@angular/core": ("angular", "21", "near_eol"),
            },
        )
        kinds = {f["source"]: f["kind"] for f in result["findings"]}
        self.assertEqual(kinds["package.json:engines.node"], "runtime")
        self.assertEqual(kinds["package.json:dependencies.vue"], "framework")
        self.assertFalse(result["ok"])

    def test_unresolvable_engine_warns(self) -> None:
        write(self.root, "package.json", json.dumps({"engines": {"node": "lts/*"}}))
        result = self.detect()
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["warnings"], ["package.json:engines.node: cannot resolve node version 'lts/*'"]
        )

    def test_malformed_package_json(self) -> None:
        write(self.root, "package.json", "{not json")
        self.assertEqual(self.detect()["warnings"], ["package.json could not be parsed"])
        write(self.root, "package.json", "[]")
        self.assertEqual(self.detect()["warnings"], ["package.json is not a JSON object"])


class TestGoMod(DetectorTestCase):
    def test_go_and_toolchain_directives(self) -> None:
        write(
            self.root,
            "go.mod",
            "module example.com/demo\n\ngo 1.19 // minimum\n\ntoolchain go1.25.3\n"
            "require golang.org/x/text v0.3.0\n",
        )
        self.assertEqual(
            by_source(self.detect()),
            {"go.mod:3": ("go", "1.19", "eol"), "go.mod:5": ("go", "1.25", "eol")},
        )


class TestDockerfiles(DetectorTestCase):
    def test_from_images(self) -> None:
        write(
            self.root,
            "Dockerfile",
            "ARG BASE=python:3.12\n"
            "FROM --platform=linux/amd64 golang:1.21-alpine AS build\n"
            "FROM docker.io/library/python:3.9-slim@sha256:abc123\n"
            "FROM build AS final\n"
            "FROM ${BASE}\n"
            "FROM node:lts-alpine\n"
            "FROM python:latest\n",
        )
        write(self.root, "Dockerfile.jvm", "FROM eclipse-temurin:11-jre\nFROM openjdk:8u342-jdk\n")
        write(self.root, "api.Dockerfile", "from localhost:5000/node:24.11-bookworm\n")
        write(self.root, "docs/Dockerfile", "FROM python:2.7\n")
        result = self.detect()
        self.assertEqual(
            by_source(result),
            {
                "Dockerfile:2": ("go", "1.21", "eol"),
                "Dockerfile:3": ("python", "3.9", "eol"),
                "Dockerfile.jvm:1": ("java", "11", "supported"),
                "Dockerfile.jvm:2": ("java", "8", "supported"),
                "api.Dockerfile:1": ("node", "24", "supported"),
            },
        )
        self.assertEqual(result["warnings"], [])


class TestCiConfigs(DetectorTestCase):
    WORKFLOW = """\
name: ci
on: push
jobs:
  test:
    runs-on: ubuntu-latest
    container: node:16  # legacy
    strategy:
      matrix:
        python-version: ["3.7", '3.12']
        node:
          - 20
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - uses: actions/setup-go@v5
        with:
          go-version: '>=1.24.0'
      - uses: actions/setup-java@v4
        with:
          java-version:
            - "1.8"
            - 21
      - uses: actions/setup-node@v4
        with:
          node-version: lts/*
"""

    def test_github_workflow(self) -> None:
        write(self.root, ".github/workflows/ci.yml", self.WORKFLOW)
        result = self.detect()
        rel = ".github/workflows/ci.yml"
        self.assertEqual(
            by_source(result),
            {
                f"{rel}:6": ("node", "16", "eol"),
                f"{rel}:9": ("python", "3.12", "supported"),
                f"{rel}:18": ("go", "1.24", "eol"),
                f"{rel}:22": ("java", "8", "supported"),
                f"{rel}:23": ("java", "21", "supported"),
            },
        )
        self.assertEqual([f["pinned"] for f in result["findings"][:3]], ["16", "3.7", "3.12"])
        self.assertEqual(
            result["warnings"], [f"{rel}:26: cannot resolve node version 'lts/*'"]
        )

    def test_flow_list_keeps_every_entry(self) -> None:
        write(self.root, ".github/workflows/ci.yaml", 'python-version: ["3.7", "3.12"]\n')
        statuses = [(f["cycle"], f["status"]) for f in self.detect()["findings"]]
        self.assertEqual(statuses, [("3.7", "eol"), ("3.12", "supported")])

    def test_gitlab_circleci_and_travis(self) -> None:
        write(self.root, ".gitlab-ci.yml", "image: python:3.6\ntest:\n  image: 'golang:1.26'\n")
        write(self.root, ".circleci/config.yml", "jobs:\n  build:\n    docker:\n      - image: cimg/node:18.20\n")
        write(
            self.root,
            ".travis.yml",
            "language: python\npython:\n  - \"3.5\"\n  - \"3.13\"\njdk: openjdk17\nnode_js: 12\n",
        )
        self.assertEqual(
            by_source(self.detect()),
            {
                ".gitlab-ci.yml:1": ("python", "3.6", "eol"),
                ".gitlab-ci.yml:3": ("go", "1.26", "near_eol"),
                ".circleci/config.yml:4": ("node", "18", "eol"),
                ".travis.yml:3": ("python", "3.5", "unsupported"),
                ".travis.yml:4": ("python", "3.13", "supported"),
                ".travis.yml:5": ("java", "17", "supported"),
                ".travis.yml:6": ("node", "12", "eol"),
            },
        )

    def test_travis_keys_are_not_read_from_workflows(self) -> None:
        write(self.root, ".github/workflows/ci.yml", "env:\n  python: 2.7\n")
        self.assertEqual(self.detect()["findings"], [])

    def test_comments_are_ignored(self) -> None:
        write(self.root, ".github/workflows/ci.yml", "# python-version: 2.7\nx: 1 # node-version: 10\n")
        self.assertEqual(self.detect()["findings"], [])


class TestReport(DetectorTestCase):
    def test_summary_ok_and_json_serializable(self) -> None:
        write(self.root, "go.mod", "module demo\n\ngo 1.26\n")
        write(self.root, "Dockerfile", "FROM python:3.13\n")
        result = self.detect()
        self.assertTrue(result["ok"])
        self.assertEqual(
            result["summary"],
            {"eol": 0, "unsupported": 0, "near_eol": 1, "supported": 1, "unknown": 0},
        )
        json.dumps(result)

    def test_unsupported_alone_fails(self) -> None:
        write(self.root, "Dockerfile", "FROM python:3.4\n")
        result = self.detect()
        self.assertEqual(result["summary"]["unsupported"], 1)
        self.assertFalse(result["ok"])

    def test_output_is_deterministic(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nrequires-python = ">=3.10"\n')
        write(self.root, "package.json", json.dumps({"engines": {"node": "^18"}}))
        write(self.root, "Dockerfile", "FROM node:20\n")
        self.assertEqual(self.detect(), self.detect())
        sources = [f["source"] for f in self.detect()["findings"]]
        self.assertEqual(
            sources,
            ["pyproject.toml:project.requires-python", "package.json:engines.node", "Dockerfile:1"],
        )

    def test_undecodable_files_warn(self) -> None:
        (self.root / "Dockerfile").write_bytes(b"FROM python:3.8\n\xff\n")
        (self.root / "go.mod").write_bytes(b"go 1.19\n\xff\n")
        result = self.detect()
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["warnings"], ["go.mod: could not be read", "Dockerfile: could not be read"]
        )

    def test_accepts_string_root(self) -> None:
        write(self.root, "go.mod", "go 1.22\n")
        result = detect_eol_runtimes(str(self.root), today=TODAY)
        self.assertEqual(by_source(result), {"go.mod:1": ("go", "1.22", "eol")})


if __name__ == "__main__":
    unittest.main()
